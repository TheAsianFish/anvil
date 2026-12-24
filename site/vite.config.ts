import { statSync } from "node:fs";
import { join } from "node:path";
import { defineConfig, type Plugin } from "vite";
import { fillFigures, lookup, readResults } from "./figures.ts";

const VIRTUAL = "virtual:cascade";
const WASM = join(
  import.meta.dirname,
  "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
);

/** The numbers the code itself needs: each head's temperature and `exact` threshold at 0.9. */
function cascade(): Record<string, Record<string, { temperature: number; threshold: number }>> {
  const head = (run: string) => {
    const at = (key: string) =>
      Number(lookup(`${run}/report.json#calibration.full.0\\.9.${key}`, readResults));
    return { temperature: at("temperature"), threshold: at("threshold") };
  };
  return Object.fromEntries(
    ["ag_news", "banking77"].map((dataset) => [
      dataset,
      { distilled: head(`probe-${dataset}-qwen2.5-3b`), gold: head(`probe-${dataset}-gold`) },
    ]),
  );
}

function committedResults(): Plugin {
  return {
    name: "committed-results",
    transformIndexHtml: { order: "pre", handler: (html) => fillFigures(html) },
    resolveId: (id) => (id === VIRTUAL ? `\0${VIRTUAL}` : undefined),
    load: (id) =>
      id === `\0${VIRTUAL}`
        ? `export default ${JSON.stringify(cascade())};
           export const wasmBytes = ${statSync(WASM).size};`
        : undefined,
  };
}

export default defineConfig({
  base: "./", // the same build works at / and under /anvil/ on Pages
  plugins: [committedResults()],
  build: { target: "es2022", assetsInlineLimit: 0, chunkSizeWarningLimit: 1000 },
});
