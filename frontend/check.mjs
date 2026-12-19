import { chromium } from "playwright-core";
import assert from "node:assert/strict";

const browser = await chromium.launch({ channel: "msedge" });
try {
  for (const width of [1280, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 850 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto("http://127.0.0.1:8000/#stories");
    await page.getByText("Local model").waitFor();
    await page.evaluate(() => document.fonts.ready);
    assert(await page.evaluate(() => document.querySelector("main").scrollWidth <= document.querySelector("main").clientWidth));
    await page.screenshot({path: "logs/check-" + width + ".png"});
    await page.getByText("A secret door").click();
    await page.getByRole("button", {name:/^[1-9]\d* tokens/}).click();
    await page.locator(".piece").first().waitFor();
    await page.keyboard.press("Escape");
    if (width === 390) await page.getByTitle("Open sidebar").click();
    await page.getByText("Training dashboard").click();
    await page.getByText("Epoch 1", {exact:true}).waitFor({timeout:60000});
    await page.locator(".stat").first().waitFor();
    await page.keyboard.press("Escape");
    if (width === 1280) await page.getByLabel("Model",{exact:true}).selectOption("tinystories-pilot");
    await page.getByTitle("Send opening").click();
    await page.getByTitle("Stop generation").waitFor();
    if (width === 1280) {
      await page.locator("article p").filter({hasNotText:"Writing…"}).waitFor({timeout:60000});
      await page.getByTitle("Stop generation").click();
    }
    await page.getByTitle("Send opening").waitFor({timeout:60000});
    console.log(width, await page.locator("article").innerText());
    await page.reload();
    if (width === 390) await page.getByTitle("Open sidebar").click();
    await page.locator(".row button").first().click();
    await page.locator("article").waitFor();
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
