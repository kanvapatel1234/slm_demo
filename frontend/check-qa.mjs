import {chromium} from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({channel:"msedge"});
try {
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:8000/");
  await page.getByText("Local SLM").waitFor();
  for (const question of ["What is Python?", "What is the capital of France?", "What is the capital of Mexico?"]) {
    await page.getByLabel("Question",{exact:true}).fill(question);
    await page.getByTitle("Send question").click();
    await page.getByTitle("Send question").waitFor({timeout:60000});
  }
  const answers = await page.locator(".answer").allTextContents();
  console.log(answers);
  assert.match(answers[0], /programming language/);
  assert.match(answers[1], /Paris/);
  assert.match(answers[2], /don't recognize/);
} finally {
  await browser.close();
}
