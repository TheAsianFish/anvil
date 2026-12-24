declare module "virtual:cascade" {
  interface Served {
    temperature: number;
    threshold: number;
  }
  /** Dataset -> head -> the committed calibration the page applies. */
  const cascade: Record<string, { distilled: Served; gold: Served }>;
  export default cascade;
  /** Size of ONNX Runtime's wasm file, for the progress bar. */
  export const wasmBytes: number;
}
