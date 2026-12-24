/** Runs every committed fixture in this browser and compares it with what Python answered. */
import { HEADS, type HeadName, type Student, type Task } from "./student.ts";

interface RecordedHead {
  label: number;
  confidence: number;
  answers: boolean;
}

export interface Fixture {
  id: string;
  kind: "heldout" | "edge" | "example";
  text: string;
  tokens: number[];
  neighbour: number;
  distilled: RecordedHead;
  gold: RecordedHead;
}

export interface Mismatch {
  id: string;
  kind: Fixture["kind"];
  head: HeadName;
  python: RecordedHead;
  browser: RecordedHead;
}

export interface CheckReport {
  dataset: string;
  fixtures: number;
  /** Inputs the page's tokenizer splits differently from Python's; the ids are exact integers. */
  tokenMismatches: string[];
  labelMismatches: Mismatch[];
  /** Those where Python or the browser would have answered instead of asking the teacher. */
  labelMismatchesAnswered: number;
  decisionMismatches: Mismatch[];
  neighbourMismatches: number;
  maxConfidenceGap: number;
  /** Over the held-out fixtures only: the edge cases are not typical inputs. */
  timed: number;
  p50: number;
  p95: number;
}

/** Linear interpolation between order statistics, as `numpy.percentile` does. */
export function percentile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  const at = ((sorted.length - 1) * q) / 100;
  const low = Math.floor(at);
  const high = Math.ceil(at);
  return sorted[low]! + (sorted[high]! - sorted[low]!) * (at - low);
}

export async function runCheck(
  student: Student,
  task: Task,
  fixtures: readonly Fixture[],
  onProgress: (done: number) => void,
): Promise<CheckReport> {
  const tokenMismatches: string[] = [];
  const labelMismatches: Mismatch[] = [];
  const decisionMismatches: Mismatch[] = [];
  const millis: number[] = [];
  let neighbourMismatches = 0;
  let maxConfidenceGap = 0;
  for (const [i, fixture] of fixtures.entries()) {
    const ids = student.encode(fixture.text, task.file.maxLength);
    if (ids.join() !== fixture.tokens.join()) tokenMismatches.push(fixture.id);
    const got = await student.answer(task, fixture.text);
    if (fixture.kind === "heldout") millis.push(got.milliseconds);
    if (got.neighbour.index !== fixture.neighbour) neighbourMismatches++;
    for (const head of HEADS) {
      const { label, confidence, answers } = got.heads[head];
      const python = fixture[head];
      const row: Mismatch = {
        id: fixture.id,
        kind: fixture.kind,
        head,
        python,
        browser: { label, confidence, answers },
      };
      if (label !== python.label) labelMismatches.push(row);
      if (answers !== python.answers) decisionMismatches.push(row);
      maxConfidenceGap = Math.max(maxConfidenceGap, Math.abs(confidence - python.confidence));
    }
    if (i % 10 === 9) {
      onProgress(i + 1);
      await new Promise((resolve) => setTimeout(resolve)); // let the page paint
    }
  }
  return {
    dataset: task.file.dataset,
    fixtures: fixtures.length,
    tokenMismatches,
    labelMismatches,
    labelMismatchesAnswered: labelMismatches.filter((m) => m.python.answers || m.browser.answers)
      .length,
    decisionMismatches,
    neighbourMismatches,
    maxConfidenceGap,
    timed: millis.length,
    p50: percentile(millis, 50),
    p95: percentile(millis, 95),
  };
}
