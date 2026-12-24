import cascade from "virtual:cascade";
import { type CheckReport, type Fixture, runCheck } from "./check.ts";
import { Bundle, Downloads } from "./download.ts";
import generated from "./generated/examples.json";
import { type HeadName, type Answer, HEADS, loadTask, Student, type Task } from "./student.ts";

declare global {
  interface Window {
    /** The last comparison's full report, read by the Playwright test and `make bench-web`. */
    anvilCheck?: CheckReport;
    anvilStart?: { milliseconds: number };
  }
}

type DatasetName = keyof typeof generated;
type Example = (typeof generated)[DatasetName]["examples"][number];
interface Recorded {
  label: number;
  confidence: number;
  answers: boolean;
}

const MODEL_URL = `${import.meta.env.BASE_URL}model/`;
const BARS = 4;
const TYPING_PAUSE_MS = 120;
const RUNNING = "The model is running in this tab.";
const TITLES: Record<DatasetName, string> = { ag_news: "News topics", banking77: "Banking requests" };

function byId<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`no #${id} on the page`);
  return found as T;
}

function part(card: string, name: string): HTMLElement {
  const found = byId(card).querySelector<HTMLElement>(`[data-part="${name}"]`);
  if (!found) throw new Error(`no ${name} in #${card}`);
  return found;
}

const textarea = byId<HTMLTextAreaElement>("text");
const statusLine = byId("status");
const progress = byId<HTMLProgressElement>("progress");
const lesson = byId("lesson");
const checkButton = byId<HTMLButtonElement>("run-check");
const checkResult = byId("check-result");

let dataset: DatasetName = "ag_news";
let example: Example | undefined;
let bundle: Bundle | undefined;
let student: Student | undefined;
let request = 0;
let checking = false;
let failed = false;
const tasks = new Map<DatasetName, Promise<Task>>();
/** Tasks whose files have arrived, so an answer for them can be live. */
const ready = new Set<DatasetName>();

const labelsOf = (name: DatasetName): string[] => generated[name].labels;
const percent = (x: number): string => `${(100 * x).toFixed(1)}%`;

function el(tag: string, className: string, text = ""): HTMLElement {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function bar(name: string, value: number, threshold: number | undefined): HTMLElement {
  const item = el("li", "");
  const row = el("div", "row");
  row.append(el("span", "", name), el("span", "value", percent(value)));
  const track = el("div", "track");
  const fill = el("div", "fill");
  fill.style.width = `${100 * value}%`;
  track.append(fill);
  if (threshold !== undefined) {
    const mark = el("div", "mark");
    mark.style.left = `${100 * threshold}%`;
    mark.title = `Answers from ${percent(threshold)}`;
    track.append(mark);
  }
  item.append(row, track);
  return item;
}

/** `probabilities` is missing for a recorded answer, which keeps only the top label's. */
function showHead(name: HeadName, got: Recorded, probabilities?: number[]): void {
  const labels = labelsOf(dataset);
  const threshold = cascade[dataset]?.[name].threshold ?? 1;
  part(name, "label").textContent = labels[got.label] ?? "?";
  part(name, "decision").textContent = got.answers
    ? `✓ Answers: ${percent(got.confidence)} sure, needs ${percent(threshold)}`
    : `↗ Would ask the teacher: ${percent(got.confidence)} sure, needs ${percent(threshold)}`;
  const top = probabilities
    ? probabilities
        .map((p, i) => [p, i] as const)
        .sort((a, b) => b[0] - a[0])
        .slice(0, BARS)
    : [[got.confidence, got.label] as const];
  part(name, "bars").replaceChildren(
    ...top.map(([p, i], rank) => bar(labels[i] ?? "?", p, rank === 0 ? threshold : undefined)),
  );
}

function showNeighbour(near: { text: string; teacher: number; gold: number }): void {
  const labels = labelsOf(dataset);
  part("neighbour", "text").textContent = near.text;
  part("neighbour", "teacher").textContent = labels[near.teacher] ?? "?";
  part("neighbour", "gold").textContent = labels[near.gold] ?? "?";
  part("neighbour", "verdict").textContent =
    near.teacher === near.gold
      ? "The student learned from a correct label here."
      : "The student learned from a wrong label here.";
}

/** What the clicked example was picked to show; nothing once the text is edited. */
function showLesson(): void {
  lesson.textContent = "";
  if (!example) return;
  const labels = labelsOf(dataset);
  const teacher = labels[example.teacher ?? -1];
  const gold = labels[example.goldLabel ?? -1];
  const text: Record<string, string> = {
    mistake:
      `Picked to show a flaw. The teacher labelled this very sentence ${teacher}; the human` +
      ` label is ${gold}. The student never saw it, yet makes its teacher's mistake with` +
      " confidence. The same model trained on human labels gets it right.",
    agree: `Picked to show the easy case. Teacher and human label both say ${teacher}.`,
    escalate:
      `Picked to show the safety net. The student would be wrong, but it is unsure, so the` +
      ` input goes to the teacher, who said ${teacher}. That is the human label too.`,
    "off-topic":
      "None of the labels fits. The student has no \"none of these\" option, so low confidence" +
      " is all that stops a wrong answer.",
  };
  lesson.textContent = text[example.kind] ?? "";
}

function showRecorded(shown: Example): void {
  for (const head of HEADS) showHead(head, shown.recorded[head]);
  showNeighbour(shown.neighbour);
  part("distilled", "latency").textContent =
    "Saved answer from Python. Yours appears once the model has loaded.";
  part("distilled", "tokens").textContent = "";
  byId("answer").dataset["source"] = "recorded";
}

function showAnswer(answer: Answer, maxLength: number): void {
  for (const head of HEADS) showHead(head, answer.heads[head], answer.heads[head].probabilities);
  showNeighbour(answer.neighbour);
  part("distilled", "latency").textContent =
    `${answer.milliseconds.toFixed(1)} ms on your machine, one thread`;
  part("distilled", "tokens").textContent =
    answer.tokensUncut > maxLength
      ? `Your text is ${answer.tokensUncut} tokens; the model read the first ${answer.tokens}.`
      : "";
  byId("answer").dataset["source"] = "live";
}

function clearAnswer(): void {
  for (const node of byId("answer").querySelectorAll("[data-part]")) node.replaceChildren();
  byId("answer").dataset["source"] = "empty";
}

function taskFor(name: DatasetName): Promise<Task> {
  const known = tasks.get(name);
  if (known) return known;
  if (!bundle) throw new Error("the manifest is not loaded yet");
  const loading = loadTask(bundle, name);
  loading.then(
    () => ready.add(name),
    () => tasks.delete(name), // a failed download can be tried again
  );
  tasks.set(name, loading);
  return loading;
}

function fail(error: unknown): void {
  failed = true; // other downloads may still report progress
  progress.hidden = true;
  const reason = error instanceof Error ? error.message : String(error);
  statusLine.textContent = `The model could not run here (${reason}). Reload to try again; the examples still show saved answers.`;
}

async function update(): Promise<void> {
  const mine = ++request;
  const text = textarea.value;
  if (!text.trim()) {
    clearAnswer();
    return;
  }
  if (!student || !ready.has(dataset)) {
    // Never leave the other task's answer up while this one's files download.
    if (example) showRecorded(example);
    else clearAnswer();
  }
  if (!student) return;
  try {
    const task = await taskFor(dataset);
    if (mine !== request) return; // a newer text or task replaced this one
    const answer = await student.answer(task, text);
    if (mine !== request) return;
    showAnswer(answer, task.file.maxLength);
    if (failed) {
      failed = false;
      statusLine.textContent = RUNNING;
    }
  } catch (error) {
    if (mine === request) fail(error);
  }
}

function markExample(): void {
  for (const button of byId("examples").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset["kind"] === example?.kind));
  }
  showLesson();
}

function pick(chosen: Example): void {
  example = chosen;
  textarea.value = chosen.text;
  markExample();
  void update();
}

function chooseDataset(name: DatasetName): void {
  dataset = name;
  for (const button of document.querySelectorAll<HTMLElement>("button[data-dataset]")) {
    button.setAttribute("aria-pressed", String(button.dataset["dataset"] === name));
  }
  for (const note of document.querySelectorAll<HTMLElement>("[data-for]")) {
    note.hidden = note.dataset["for"] !== name;
  }
  const examples: Example[] = generated[name].examples;
  byId("examples").replaceChildren(
    ...examples.map((e) => {
      const button = el("button", "", e.title) as HTMLButtonElement;
      button.type = "button";
      button.dataset["kind"] = e.kind;
      button.addEventListener("click", () => pick(e));
      return button;
    }),
  );
  if (!checking) checkResult.textContent = "";
  if (examples[0]) pick(examples[0]);
}

async function compare(): Promise<void> {
  if (!student || !bundle) return;
  checking = true;
  checkButton.disabled = true;
  delete window.anvilCheck;
  const name = dataset;
  try {
    checkResult.textContent = "Loading Python's answers…";
    const task = await taskFor(name);
    const raw = await bundle.get(`${name}.fixtures.json`);
    const fixtures = JSON.parse(new TextDecoder().decode(raw)) as Fixture[];
    const report = await runCheck(student, task, fixtures, (done) => {
      checkResult.textContent = `${done} of ${fixtures.length}…`;
    });
    const answers = HEADS.length * report.fixtures;
    const differ = report.labelMismatches.length;
    const same = answers - differ;
    const unsure = differ - report.labelMismatchesAnswered;
    const whichDiffer =
      unsure === differ ? `The ${differ} that differ are` : `${unsure} of the ${differ} that differ are`;
    checkResult.textContent =
      `${TITLES[name]}: ${same.toLocaleString("en-US")} of ${answers.toLocaleString("en-US")} labels match Python` +
      ` (${report.fixtures} inputs, two models).` +
      (differ > 0
        ? ` ${whichDiffer} too unsure to answer in both and would go to the teacher.`
        : "") +
      ` Median ${report.p50.toFixed(1)} ms per input, 95th percentile ${report.p95.toFixed(1)} ms.`;
    window.anvilCheck = report;
  } catch (error) {
    checkResult.textContent = `The comparison stopped: ${
      error instanceof Error ? error.message : String(error)
    }`;
  } finally {
    checking = false;
    checkButton.disabled = false;
  }
}

let typing: number | undefined;
textarea.addEventListener("input", () => {
  if (example && textarea.value !== example.text) {
    example = undefined;
    markExample();
  }
  window.clearTimeout(typing);
  typing = window.setTimeout(() => void update(), TYPING_PAUSE_MS);
});
for (const button of document.querySelectorAll<HTMLElement>("button[data-dataset]")) {
  button.addEventListener("click", () => {
    const name = button.dataset["dataset"] as DatasetName;
    if (name !== dataset) chooseDataset(name);
  });
}
checkButton.addEventListener("click", () => void compare());

async function start(): Promise<void> {
  const downloads = new Downloads((received, total) => {
    if (student || failed) return;
    progress.value = received / total;
    const mb = (bytes: number) => (bytes / 1e6).toFixed(0);
    statusLine.textContent = `Loading the model: ${mb(received)} of ${mb(total)} MB. Until then you see saved answers.`;
  });
  bundle = await Bundle.open(MODEL_URL, downloads);
  const [loaded] = await Promise.all([Student.load(bundle), taskFor(dataset)]);
  student = loaded;
  window.anvilStart = { milliseconds: loaded.startMilliseconds };
  progress.hidden = true;
  statusLine.textContent = RUNNING;
  checkButton.disabled = false;
  await update();
}

chooseDataset(dataset);
start().catch(fail);
