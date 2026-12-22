// Records walkthrough.webm: a scripted browser session on the published dashboard, with captions
// added while recording. Needs Google Chrome and Playwright:
//   npm install --no-save playwright-core@1.58.2 && npx playwright-core install ffmpeg
//   node docs/media/record.mjs [url]
import { copyFile, mkdtemp } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(path.join(process.cwd(), "x.js"))("playwright-core");
const url = process.argv[2] ?? "https://xuyji.github.io/metropulse/site/index.html";
const output = fileURLToPath(new URL("walkthrough.webm", import.meta.url));
const size = { width: 1280, height: 720 };
const dir = await mkdtemp(path.join(tmpdir(), "walkthrough-"));
const browser = await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({ viewport: size, recordVideo: { dir, size } });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("requestfailed", (r) => errors.push(r.url()));

async function show(selector, caption, seconds) {
  await page.evaluate(([selector, caption]) => {
    let box = document.getElementById("caption");
    if (!box) {
      box = document.createElement("div");
      box.id = "caption";
      box.style.cssText = "position:fixed;left:0;right:0;bottom:0;padding:16px 32px;background:#191919;" +
        "color:#fff;font:20px/1.4 system-ui,sans-serif;text-align:center;z-index:99";
      document.body.append(box);
    }
    box.textContent = caption;
    if (selector) {
      const top = document.querySelector(selector).getBoundingClientRect().top;
      window.scrollTo({ top: top + scrollY - 50, behavior: "smooth" });
    }
  }, [selector, caption]);
  await page.waitForTimeout(seconds * 1000);
}
const result = (row) => page.locator("#holdout table").first().locator("tbody tr").nth(row)
  .locator("td").nth(1).innerText();

await page.goto(url, { waitUntil: "load" });
await show(null, "MetroPulse forecasts ride-hail pickups in New York's 263 taxi zones. " +
  "This is the published page, recorded in a browser.", 6);
await show("#accuracy", "Accuracy on 2025, against simple baselines. Lower error is better.", 6);
await show("#comparisons", "Is the gain real? The intervals come from resampling whole days.", 6);
await show("#holdout", "The unseen test: January to October 2026, scored once, with everything frozen first.", 6);
await show("#holdout table", `Error against the baseline, 2026 relative to 2025: ${await result(0)}. ` +
  "No detectable change.", 6);
await show("#holdout table", `The 80% intervals covered ${await result(2)}. Monthly retraining did not help.`, 6);
await show("#holdout svg", "Raw error did rise, mostly in January and February 2026.", 6);
await show("#explorer", "Any zone, forecast against what happened, in two periods of 2025.", 6);
await page.selectOption("#zsel", { label: "JFK Airport" });
await show("#explorer", "At JFK the band is too narrow. The page warns about it.", 7);
await page.selectOption("#zsel", { label: "East Village" });
await show("#explorer", "East Village, the same two weeks.", 5);
await page.selectOption("#explorer select:not(#zsel)", { index: 1 });
await show("#explorer", "And the other period, when the usual patterns break.", 6);
await show("#fleet", "Fleet positioning is a simulation. There is no public data on vehicle supply.", 6);
await show("#method", "Every figure names the committed file it comes from. Code: github.com/Xuyji/metropulse", 6);
const video = page.video();
const file = await video.path();
await context.close();
await browser.close();
if (errors.length) throw new Error(errors.join("\n"));
await copyFile(file, output);
console.log(`recorded ${url} to ${output}`);
