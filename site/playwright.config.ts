import { defineConfig } from "@playwright/test";

/** Every test runs against the built site under the path Pages serves it from. */
export default defineConfig({
  testDir: "tests",
  workers: 1, // the parity run times single inputs
  forbidOnly: Boolean(process.env["CI"]),
  timeout: 120_000,
  reporter: [["list"]],
  use: { baseURL: "http://127.0.0.1:4173/anvil/", browserName: "chromium" },
  webServer: {
    command: "node tests/serve.ts",
    url: "http://127.0.0.1:4173/anvil/",
    reuseExistingServer: false,
  },
});
