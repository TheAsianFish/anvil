/**
 * The student, as `anvil.runtime` and `anvil.students.frozen` run it in Python: tokenizer.json,
 * one int8 graph that ends at a unit vector, then a linear head per teacher.
 */
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import cascade, { wasmBytes } from "virtual:cascade";
import type { Bundle } from "./download.ts";

export type HeadName = "distilled" | "gold";
export const HEADS: readonly HeadName[] = ["distilled", "gold"];

/** `anvil.calibrate.THRESHOLD_TOLERANCE`. */
const THRESHOLD_TOLERANCE = 1e-6;
const WARMUP_RUNS = 20;

interface ArrayLayout {
  offset: number;
  shape: number[];
  dtype: "float32" | "int8";
}

interface DatasetFile {
  dataset: string;
  labels: string[];
  maxLength: number;
  layout: Record<string, ArrayLayout>;
  teacher: string;
  pool: { texts: string[]; teacher: number[]; gold: number[] };
}

interface Head {
  weight: Float32Array;
  bias: Float32Array;
  temperature: number;
  threshold: number;
}

export interface HeadAnswer {
  label: number;
  confidence: number;
  /** The cascade lets the student answer; otherwise the input goes to the teacher. */
  answers: boolean;
  probabilities: number[];
}

export interface Neighbour {
  index: number;
  similarity: number;
  text: string;
  teacher: number;
  gold: number;
}

export interface Answer {
  heads: Record<HeadName, HeadAnswer>;
  neighbour: Neighbour;
  /** Tokens the model read, [CLS] and [SEP] included, and how many the text has uncut. */
  tokens: number;
  tokensUncut: number;
  /** Tokenizer, graph and the distilled head; not the second head or the neighbour search. */
  milliseconds: number;
}

export function softmax(logits: ArrayLike<number>, temperature: number): number[] {
  const z = Array.from(logits, (x) => x / temperature);
  const top = z.reduce((a, b) => Math.max(a, b), -Infinity);
  const e = z.map((x) => Math.exp(x - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}

function view(blob: Uint8Array<ArrayBuffer>, at: ArrayLayout | undefined, name: string) {
  if (!at) throw new Error(`the weights file has no ${name}`);
  const length = at.shape.reduce((a, b) => a * b, 1);
  return at.dtype === "float32"
    ? new Float32Array(blob.buffer, blob.byteOffset + at.offset, length)
    : new Int8Array(blob.buffer, blob.byteOffset + at.offset, length);
}

/** One dataset's label set, heads and labelled pool. */
export class Task {
  private readonly heads: Record<HeadName, Head>;
  private readonly codes: Int8Array;
  private readonly scale: Float32Array;

  constructor(
    readonly file: DatasetFile,
    blob: Uint8Array<ArrayBuffer>,
  ) {
    const float = (name: string) => view(blob, file.layout[name], name) as Float32Array;
    const head = (name: HeadName): Head => {
      const served = cascade[file.dataset]?.[name];
      if (!served) throw new Error(`no threshold for ${file.dataset}`);
      return { weight: float(`${name}.weight`), bias: float(`${name}.bias`), ...served };
    };
    this.heads = { distilled: head("distilled"), gold: head("gold") };
    this.codes = view(blob, file.layout["pool.codes"], "pool.codes") as Int8Array;
    this.scale = float("pool.scale");
  }

  label(code: number): string {
    return this.file.labels[code] ?? "?";
  }

  threshold(name: HeadName): number {
    return this.heads[name].threshold;
  }

  answer(name: HeadName, embedding: Float32Array): HeadAnswer {
    const { weight, bias, temperature, threshold } = this.heads[name];
    const dim = embedding.length;
    const logits = new Float32Array(bias.length);
    for (let k = 0; k < bias.length; k++) {
      let sum = bias[k]!;
      for (let d = 0; d < dim; d++) sum += weight[k * dim + d]! * embedding[d]!;
      logits[k] = sum;
    }
    const probabilities = softmax(logits, temperature);
    let label = 0;
    for (let k = 1; k < logits.length; k++) if (logits[k]! > logits[label]!) label = k;
    const confidence = probabilities[label]!;
    return {
      label,
      confidence,
      answers: confidence >= threshold - THRESHOLD_TOLERANCE,
      probabilities,
    };
  }

  /** The labelled pool example with the largest dot product; both sides are unit vectors. */
  nearest(embedding: Float32Array): Neighbour {
    const dim = embedding.length;
    let index = 0;
    let similarity = -Infinity;
    for (let row = 0; row < this.scale.length; row++) {
      let sum = 0;
      for (let d = 0; d < dim; d++) sum += this.codes[row * dim + d]! * embedding[d]!;
      sum *= this.scale[row]!;
      if (sum > similarity) {
        similarity = sum;
        index = row;
      }
    }
    const { texts, teacher, gold } = this.file.pool;
    return {
      index,
      similarity,
      text: texts[index]!,
      teacher: teacher[index]!,
      gold: gold[index]!,
    };
  }
}

export class Student {
  /** From the last byte downloaded to a warm session. */
  startMilliseconds = 0;
  private queue: Promise<unknown> = Promise.resolve();

  private constructor(
    private readonly tokenizer: Tokenizer,
    private readonly session: ort.InferenceSession,
  ) {}

  static async load(bundle: Bundle): Promise<Student> {
    const [wasm, graph, tokenizerJson] = await Promise.all([
      bundle.downloads.bytes(wasmUrl, wasmBytes),
      bundle.get("encoder.int8.onnx"),
      bundle.get("tokenizer.json"),
    ]);
    const started = performance.now();
    // Threads need cross-origin isolation headers, which GitHub Pages cannot send.
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmBinary = wasm;
    ort.env.logLevel = "error";
    const session = await ort.InferenceSession.create(graph, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const config = JSON.parse(new TextDecoder().decode(tokenizerJson)) as object;
    const student = new Student(new Tokenizer(config, {}), session);
    for (let i = 0; i < WARMUP_RUNS; i++) {
      await student.embed("Warm up the graph before anything is timed.", 64);
    }
    student.startMilliseconds = performance.now() - started;
    return student;
  }

  encode(text: string, maxLength: number): number[] {
    return this.tokenizer.encode(text, { truncation: true, max_length: maxLength }).ids;
  }

  private async embed(text: string, maxLength: number) {
    const ids = this.encode(text, maxLength);
    const shape = [1, ids.length];
    const output = await this.session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
    });
    const tensor = output[this.session.outputNames[0]!]!;
    return { embedding: tensor.data as Float32Array, tokens: ids.length };
  }

  /** Answers one text at a time: a session cannot run two inputs at once. */
  answer(task: Task, text: string): Promise<Answer> {
    const next = this.queue.then(async (): Promise<Answer> => {
      const started = performance.now();
      const { embedding, tokens } = await this.embed(text, task.file.maxLength);
      const distilled = task.answer("distilled", embedding);
      const milliseconds = performance.now() - started;
      return {
        heads: { distilled, gold: task.answer("gold", embedding) },
        neighbour: task.nearest(embedding),
        tokens,
        tokensUncut: this.tokenizer.encode(text).ids.length,
        milliseconds,
      };
    });
    this.queue = next.catch(() => undefined);
    return next;
  }
}

export async function loadTask(bundle: Bundle, dataset: string): Promise<Task> {
  const [json, blob] = await Promise.all([
    bundle.get(`${dataset}.json`),
    bundle.get(`${dataset}.bin`),
  ]);
  return new Task(JSON.parse(new TextDecoder().decode(json)) as DatasetFile, blob);
}
