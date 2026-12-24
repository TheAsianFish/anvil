/**
 * Build-time numbers. An element in index.html names its source and the build writes the text:
 *
 *   <b data-figure="probe-banking77-gold/report.json#test.all.vs_gold.kappa" data-format="k3"></b>
 *
 * The attributes stay in the built page, so a test can read the same file again and compare.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export const RESULTS_DIR = join(import.meta.dirname, "..", "eval", "results");

/** The value at `<file>#<path>`, the path's keys separated by dots (a dot in a key is `\.`). */
export function lookup(source: string, read: (file: string) => Json): Json {
  const [file, path] = source.split("#");
  if (!file || !path) throw new Error(`figure source ${source} is not <file>#<path>`);
  let value: Json = read(file);
  for (const key of path.split(/(?<!\\)\./).map((k) => k.replaceAll("\\.", "."))) {
    const next: Json | undefined =
      value !== null && typeof value === "object"
        ? (value as { [key: string]: Json })[key]
        : undefined;
    if (next === undefined) throw new Error(`${source}: no key ${key}`);
    value = next;
  }
  return value;
}

const FORMATS: Record<string, (x: number) => string> = {
  k3: (x) => x.toFixed(3),
  signed3: (x) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(3),
  pct: (x) => `${(100 * x).toFixed(1)}%`,
  complement: (x) => `${(100 * (1 - x)).toFixed(1)}%`,
  points: (x) => (100 * x).toFixed(2),
  published: (x) => x.toFixed(2),
  int: (x) => x.toLocaleString("en-US"),
  ms: (x) => `${x.toFixed(1)} ms`,
  mb: (x) => `${(x / 1e6).toFixed(1)} MB`,
};

export function format(value: Json, name: string): string {
  if (name === "text" && typeof value === "string") return value;
  const apply = FORMATS[name];
  if (!apply || typeof value !== "number") {
    throw new Error(`cannot format ${JSON.stringify(value)} as ${name}`);
  }
  return apply(value);
}

export function readResults(file: string): Json {
  return JSON.parse(readFileSync(join(RESULTS_DIR, file), "utf-8")) as Json;
}

const FIGURE = /(<(\w+)[^>]*\sdata-figure="([^"]+)"[^>]*\sdata-format="([^"]+)"[^>]*>)(<\/\2>)/g;

export function fillFigures(html: string, read: (file: string) => Json = readResults): string {
  const filled = html.replace(
    FIGURE,
    (_, open: string, _tag: string, source: string, name: string, close: string) =>
      open + format(lookup(source, read), name) + close,
  );
  const written = filled.match(FIGURE);
  if (written) throw new Error(`figures left empty: ${written.join(", ")}`);
  const declared = html.match(/data-figure=/g)?.length ?? 0;
  const matched = html.match(FIGURE)?.length ?? 0;
  if (declared !== matched) {
    throw new Error(`${declared - matched} data-figure elements are not empty or lack data-format`);
  }
  return filled;
}
