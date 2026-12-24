import { expect, type Page, test } from "@playwright/test";
import { open } from "./open.ts";

const part = (page: Page, card: string, name: string) =>
  page.locator(`#${card} [data-part="${name}"]`);
const live = (page: Page) => page.locator('#answer[data-source="live"]');

test("a typed sentence gets a label, a latency and a neighbour", async ({ page }) => {
  const problems = await open(page);
  await page.locator("#text").fill("The striker scored twice in the final match of the season");
  await expect(part(page, "distilled", "label")).toHaveText("sports");
  await expect(part(page, "gold", "label")).toHaveText("sports");
  await expect(part(page, "distilled", "latency")).toHaveText(/^\d+\.\d ms on your machine/);
  await expect(part(page, "distilled", "decision")).toHaveText(/^✓ Answers: \d+\.\d% sure/);
  await expect(part(page, "distilled", "bars").locator("li")).toHaveCount(4);
  await expect(part(page, "neighbour", "text")).not.toBeEmpty();
  await expect(part(page, "neighbour", "teacher")).toHaveText("sports");
  await expect(page.locator("#lesson")).toBeEmpty();
  expect(problems).toEqual([]);
});

test("examples show what they were picked for, on both tasks", async ({ page }) => {
  await open(page);
  const labels = { ag_news: ["business", "sci_tech"], banking77: ["get_physical_card", "getting_virtual_card"] };
  for (const [dataset, [wrong, right]] of Object.entries(labels)) {
    await page.locator(`button[data-dataset="${dataset}"]`).click();
    await expect(live(page)).toBeVisible();
    await expect(part(page, "distilled", "label")).toHaveText(wrong!);
    await expect(part(page, "distilled", "decision")).toHaveText(/^✓ Answers/);
    await expect(part(page, "gold", "label")).toHaveText(right!);
    await expect(page.locator("#lesson")).toContainText("Picked to show a flaw");
    for (const kind of ["escalate", "off-topic"]) {
      await page.locator(`#examples button[data-kind="${kind}"]`).click();
      await expect(part(page, "distilled", "decision")).toHaveText(/^↗ Would ask the teacher/);
    }
    await expect(page.locator(`[data-for="${dataset}"]`)).toBeVisible();
    await expect(page.locator("[data-for]:visible")).toHaveCount(1);
  }
});

test("a long text is cut and the page says so", async ({ page }) => {
  await open(page);
  await page.locator("#text").fill("shares fell sharply on friday ".repeat(60));
  await expect(part(page, "distilled", "tokens")).toHaveText(
    /^Your text is \d+ tokens; the model read the first 96\.$/,
  );
  await page.locator("#text").fill("   ");
  await expect(part(page, "distilled", "label")).toBeEmpty();
});

test("the last text wins when typing is faster than the model", async ({ page }) => {
  await open(page);
  await page.locator("#text").pressSequentially("profits rose as the bank raised its forecast. ");
  await page.locator("#text").fill("The coach praised the goalkeeper after the match");
  await page.locator('button[data-dataset="banking77"]').click();
  await page.locator('button[data-dataset="ag_news"]').click();
  await page.locator("#text").fill("The coach praised the goalkeeper after the match");
  await expect(part(page, "distilled", "label")).toHaveText("sports");
  await page.waitForTimeout(500);
  await expect(part(page, "distilled", "label")).toHaveText("sports");
});

test("saved answers show before the model, and if it never arrives", async ({ page }) => {
  let release = (): void => undefined;
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/encoder.int8.onnx*", async (route) => {
    await held;
    await route.fulfill({ status: 503 });
  });
  await page.goto("./");
  await expect(page.locator('#answer[data-source="recorded"]')).toBeVisible();
  await expect(part(page, "distilled", "label")).toHaveText("business");
  await expect(part(page, "distilled", "latency")).toContainText("Saved answer from Python");
  release();
  await expect(page.locator("#status")).toContainText("could not run here");
  await page.locator('#examples button[data-kind="escalate"]').click();
  await expect(part(page, "distilled", "latency")).toContainText("Saved answer from Python");
  await expect(page.locator("#run-check")).toBeDisabled();
});

test("another task's answer never stays up while its files load or fail", async ({ page }) => {
  await open(page);
  await expect(part(page, "distilled", "label")).toHaveText("business");
  let release = (): void => undefined;
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/banking77.bin*", async (route) => {
    await held;
    await route.fulfill({ status: 503 });
  });
  await page.locator('button[data-dataset="banking77"]').click();
  await expect(page.locator('#answer[data-source="recorded"]')).toBeVisible();
  await expect(part(page, "distilled", "label")).toHaveText("get_physical_card");
  release();
  await expect(page.locator("#status")).toContainText("could not run here");
  await expect(part(page, "distilled", "label")).toHaveText("get_physical_card");
  await page.unroute("**/banking77.bin*");
  await page.locator('#examples button[data-kind="agree"]').click();
  await expect(live(page)).toBeVisible();
  await expect(page.locator("#status")).toHaveText("The model is running in this tab.");
});

test("a model file that does not match the manifest is refused", async ({ page }) => {
  await page.route("**/encoder.int8.onnx*", (route) => route.fulfill({ body: "not the model" }));
  await page.goto("./");
  await expect(page.locator("#status")).toContainText("does not match the manifest's SHA-256");
});

test("the page fits a phone", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("./");
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBe(0);
});
