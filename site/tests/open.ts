import { expect, type Page } from "@playwright/test";

/** Opens the page and waits for a warm model; collects anything that went wrong on the way. */
export async function open(page: Page): Promise<string[]> {
  const problems: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error" || m.type() === "warning") problems.push(m.text());
  });
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("request", (r) => {
    const url = new URL(r.url());
    if (url.host !== "127.0.0.1:4173" && url.protocol !== "data:" && url.protocol !== "blob:") {
      problems.push(`request to ${r.url()}`);
    }
  });
  await page.goto("./");
  const status = page.locator("#status");
  await expect(status).toHaveText(/running in this tab|could not run/, { timeout: 60_000 });
  await expect(status).toHaveText("The model is running in this tab.", { timeout: 1 });
  return problems;
}
