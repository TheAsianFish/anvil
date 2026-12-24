/**
 * The question of the page: does the browser answer what Python ONNX Runtime answered? With
 * BENCH_WEB=1 the same run writes `eval/results/bench-web/`.
 */
import { execFileSync } from "node:child_process";
import { appendFileSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { join } from "node:path";
import { expect, test } from "@playwright/test";
import type { CheckReport } from "../src/check.ts";
import { open } from "./open.ts";

const ROOT = join(import.meta.dirname, "..", "..");
const DIST = join(import.meta.dirname, "..", "dist");
const DATASETS = ["ag_news", "banking77"] as const;

const git = (...args: string[]) =>
  execFileSync("git", ["-C", ROOT, ...args], { encoding: "utf-8" }).trim();

function sizeOf(folder: string): number {
  return readdirSync(folder, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .reduce((sum, entry) => sum + statSync(join(entry.parentPath, entry.name)).size, 0);
}

function version(name: string): string {
  const file = join(import.meta.dirname, "..", "node_modules", name, "package.json");
  return (JSON.parse(readFileSync(file, "utf-8")) as { version: string }).version;
}

/**
 * Registered as "every fixture gets Python's label", which failed on near ties: dynamic int8
 * rounds again at each layer, so a last-bit difference between two builds of ONNX Runtime can
 * grow into another label. Python does it to itself when only its graph fusions change
 * (`python_without_graph_fusions` in web-export). So the test holds what is deterministic, the
 * token ids, exactly; the label wherever either side would answer, exactly; and near ties to a
 * low rate.
 */
const MAX_FLIP_RATE = 0.01;

test("the browser gives Python's answers", async ({ page, browser }) => {
  const bench = process.env["BENCH_WEB"] === "1";
  const provenance = { git_sha: git("rev-parse", "HEAD"), git_dirty: git("status", "--porcelain") !== "" };
  const began = Date.now();
  const problems = await open(page);
  const start = await page.evaluate(() => window.anvilStart?.milliseconds);
  const reports: Record<string, CheckReport> = {};
  for (const dataset of DATASETS) {
    await page.locator(`button[data-dataset="${dataset}"]`).click();
    await page.locator("#run-check").click();
    const result = page.locator("#check-result");
    await expect(result).toHaveText(/match Python|stopped/, { timeout: 90_000 });
    await expect(result).toContainText("match Python", { timeout: 1 });
    const report = await page.evaluate(() => window.anvilCheck);
    if (report?.dataset !== dataset) throw new Error("the page kept no report");
    reports[dataset] = report;
  }
  for (const report of Object.values(reports)) {
    const line =
      `${report.dataset}: ${report.labelMismatches.length} label and` +
      ` ${report.decisionMismatches.length} decision mismatches of ${2 * report.fixtures};` +
      ` p50 ${report.p50.toFixed(1)} ms, p95 ${report.p95.toFixed(1)} ms`;
    console.log(line);
    const summary = process.env["GITHUB_STEP_SUMMARY"];
    if (summary) appendFileSync(summary, `- ${line} (${cpus()[0]?.model})\n`);
  }
  if (bench) {
    const out = join(ROOT, "eval", "results", "bench-web");
    mkdirSync(out, { recursive: true });
    const report = {
      source: { teacher_model: "qwen2.5:3b" },
      browser: `Chromium ${browser.version()} (headless)`,
      threads: 1,
      start_ms: start,
      site_bytes: sizeOf(DIST),
      datasets: reports,
    };
    const meta = {
      command: "make bench-web",
      ...provenance,
      node: process.version,
      platform: `${process.platform} ${process.arch}`,
      cpus: cpus().length,
      cpu_model: cpus()[0]?.model,
      versions: {
        "onnxruntime-web": version("onnxruntime-web"),
        "@huggingface/tokenizers": version("@huggingface/tokenizers"),
        "@playwright/test": version("@playwright/test"),
      },
      wall_seconds: (Date.now() - began) / 1000,
      spent_usd: 0,
      finished_at: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
    };
    writeFileSync(join(out, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
    writeFileSync(join(out, "meta.json"), `${JSON.stringify(meta, null, 2)}\n`);
  }
  expect(problems).toEqual([]);
  for (const dataset of DATASETS) {
    expect(reports[dataset]!.fixtures).toBeGreaterThan(450);
    const report = reports[dataset]!;
    expect(report.tokenMismatches).toEqual([]);
    expect(report.labelMismatchesAnswered).toBe(0);
    expect(report.labelMismatches.length / (2 * report.fixtures)).toBeLessThan(MAX_FLIP_RATE);
    expect(report.decisionMismatches.length / (2 * report.fixtures)).toBeLessThan(MAX_FLIP_RATE);
  }
});
