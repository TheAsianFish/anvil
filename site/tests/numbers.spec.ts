/** The built page against the files it was built from. The formatting is written again here on
 * purpose: sharing it with the build would hide a mistake in it. */
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const SITE = join(import.meta.dirname, "..");
const RESULTS = join(SITE, "..", "eval", "results");
const MAX_BYTES = 45_000_000;

function value(source: string): number {
  const [file, path] = source.split("#") as [string, string];
  let at = JSON.parse(readFileSync(join(RESULTS, file), "utf-8"));
  for (const key of path.replaceAll("\\.", "\0").split(".")) at = at[key.replaceAll("\0", ".")];
  return at as number;
}

/** What a shown figure means as a number, and the half unit its last digit can hide. */
function shown(text: string, format: string): { number: number; slack: number } {
  const digits = /\.(\d+)/.exec(text)?.[1]?.length ?? 0;
  const read = Number(text.replace("−", "-").replaceAll(/[^\d.-]/g, ""));
  const scale = { pct: 100, complement: 100, points: 100, mb: 1e-6 }[format] ?? 1;
  const number = format === "complement" ? 1 - read / 100 : read / scale;
  return { number, slack: 0.5000001 / (10 ** digits * scale) };
}

test("every number on the page is the committed one", async ({ page }) => {
  await page.goto("./");
  const figures = await page.locator("[data-figure]").evaluateAll((nodes) =>
    nodes.map((n) => ({
      source: n.getAttribute("data-figure") ?? "",
      format: n.getAttribute("data-format") ?? "",
      text: n.textContent ?? "",
    })),
  );
  expect(figures.length).toBeGreaterThan(40);
  for (const { source, format, text } of figures) {
    const { number, slack } = shown(text, format);
    expect(Math.abs(number - value(source)), `${source} shows ${text}`).toBeLessThanOrEqual(slack);
  }
});

test("no measured-looking number is typed by hand", async ({ page }) => {
  await page.goto("./");
  const typed = await page.evaluate(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const found: string[] = [];
    while (walker.nextNode()) {
      const parent = walker.currentNode.parentElement;
      if (parent?.closest("[data-figure], [data-text], [data-live], #status, textarea, script, code")) continue;
      const text = (walker.currentNode.textContent ?? "").replace(/95% interval|, 2020\)|Apache-2\.0|CC BY 4\.0/g, "");
      if (/\d\.\d|\d%|\d{3}/.test(text)) found.push(text.trim());
    }
    return found;
  });
  expect(typed).toEqual([]);
});

test("the thresholds in the script are the committed ones", async ({ page }) => {
  await page.goto("./");
  for (const dataset of ["ag_news", "banking77"]) {
    await page.locator(`button[data-dataset="${dataset}"]`).click();
    for (const [head, run] of [["distilled", "qwen2.5-3b"], ["gold", "gold"]]) {
      const want = value(`probe-${dataset}-${run}/report.json#calibration.full.0\\.9.threshold`);
      await expect(page.locator(`#${head} [data-part="decision"]`)).toContainText(
        `needs ${(100 * want).toFixed(1)}%`,
      );
    }
  }
});

test("the site is under 45 MB and ships the manifest's files", () => {
  const dist = join(SITE, "dist");
  const files = readdirSync(dist, { recursive: true, withFileTypes: true }).filter((e) => e.isFile());
  const total = files.reduce((sum, e) => sum + statSync(join(e.parentPath, e.name)).size, 0);
  expect(total).toBeLessThan(MAX_BYTES);
  const manifest = JSON.parse(readFileSync(join(dist, "model", "manifest.json"), "utf-8")) as {
    files: Record<string, { sha256: string; bytes: number }>;
  };
  expect(Object.keys(manifest.files)).toContain("encoder.int8.onnx");
  for (const [name, entry] of Object.entries(manifest.files)) {
    const data = readFileSync(join(dist, "model", name));
    expect(data.length, name).toBe(entry.bytes);
    expect(createHash("sha256").update(data).digest("hex"), name).toBe(entry.sha256);
  }
});
