/** `npm run screenshot`: the README's picture, from the built site. */
import { join } from "node:path";
import { expect, test } from "@playwright/test";
import { open } from "./open.ts";

test("screenshot", async ({ page }) => {
  test.skip(process.env["SCREENSHOT"] !== "1", "only for `npm run screenshot`");
  await page.setViewportSize({ width: 1120, height: 860 });
  await open(page);
  await page.locator('button[data-dataset="banking77"]').click();
  await expect(page.locator('#answer[data-source="live"]')).toBeVisible();
  await page.screenshot({
    path: join(import.meta.dirname, "..", "..", "docs", "screenshots", "browser-demo.png"),
  });
});
