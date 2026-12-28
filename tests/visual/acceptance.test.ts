import { mkdtempDisposable, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inflateSync } from "node:zlib";

import { chromium } from "playwright";
import type { Page } from "playwright";
import { build, preview } from "vite";
import { expect, test as base } from "vitest";

import { presets } from "../../src/scene/presets.ts";
import { encodeView, viewInput } from "../../src/scene/view-codec.ts";

const showcase = process.env.NULLRAY_4K === "1";
const viewport = showcase ? { width: 3840, height: 2160 } : { width: 960, height: 600 };
const output = showcase ? "test-results/4k" : "test-results/visual";
const timeout = showcase ? 360_000 : 120_000;

/** Share one production build and browser. Each observation starts in a fresh context. */
// oxlint-disable-next-line no-empty-pattern -- Vitest requires destructuring even without dependencies.
const test = base.extend("site", { scope: "file" }, async ({}, { onCleanup }) => {
  await using owned = new AsyncDisposableStack();
  const site = owned.use(await mkdtempDisposable(join(tmpdir(), "nullray-visual-")));
  const config = { logLevel: "error", build: { outDir: site.path } } as const;
  await build(config);
  const server = await preview({ ...config, preview: { host: "127.0.0.1", port: 0 } });
  owned.defer(() => server.close());
  const url = server.resolvedUrls?.local[0];
  if (!url) {
    throw new Error("Missing local preview address.");
  }
  const browser = owned.use(await chromium.launch({ channel: "chromium" }));
  const lifetime = owned.move();
  onCleanup(() => lifetime.disposeAsync());
  return { browser, url };
});

async function download(page: Page, id: string, format: "json" | "png") {
  const [file] = await Promise.all([
    page.waitForEvent("download"),
    page.locator(format === "png" ? "#export-photo" : "#export-record").click(),
  ]);
  const path = `${output}/${id}.${format}`;
  await file.saveAs(path);
  return { name: file.suggestedFilename(), path };
}

/** Decode the saved file in Chromium without embedding a multi-megabyte image in a script. */
async function checkImage(page: Page, path: string, id: "classic" | "blue") {
  const png = await readFile(path);
  expect(png.toString("ascii", 1, 4)).toBe("PNG");
  expect(png.readUInt32BE(16)).toBe(viewport.width);
  expect(png.readUInt32BE(20)).toBe(viewport.height);
  expect(png[24]).toBe(8);
  // Chromium embeds an ICC profile with a UTF-16BE description. An iCCP chunk alone
  // cannot distinguish Display P3 from sRGB.
  const chunk = png.indexOf("iCCP");
  expect(chunk).toBeGreaterThan(0);
  const start = png.indexOf(0, chunk + 4) + 2;
  const end = chunk + 4 + png.readUInt32BE(chunk - 4);
  const profile = inflateSync(png.subarray(start, end));
  expect(profile.includes(Buffer.from("Display P3", "utf16le").swap16())).toBe(true);

  await page.route("**/download.png", (route) => route.fulfill({ path }));
  const pixels = await page.evaluate<number[]>(`(async () => {
    const image = new Image();
    image.src = "/download.png";
    await image.decode();
    const height = Math.round(48 * image.height / image.width);
    const ctx = new OffscreenCanvas(48, height).getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image, 0, 0, 48, height);
    return Array.from(ctx.getImageData(0, 0, 48, height).data);
  })()`);
  const green = pixels.filter((_, i) => i % 4 === 1);
  expect(Math.max(...green) - Math.min(...green)).toBeGreaterThan(100);
  // Count warm and cool pixels at thumbnail scale. The blue threshold
  // in each half excludes isolated stars.
  const chroma = pixels.filter((_, i) => i % 4 === 0).map((r, i) => r - (pixels[4 * i + 2] ?? NaN));
  expect(chroma.filter((v) => v > 30).length).toBeGreaterThan(50);
  for (const half of [chroma.slice(0, chroma.length / 2), chroma.slice(chroma.length / 2)]) {
    const cool = half.filter((v) => v < -30).length;
    expect(cool > 8).toBe(id === "blue");
  }
}

test.for(["classic", "blue"] as const)(
  "%s exports a replayable fixed-epoch photograph",
  { timeout },
  async (id, { site }) => {
    await using page = await site.browser.newPage({ viewport, reducedMotion: "reduce" });
    await page.goto(site.url);
    const views = page.locator("#open-views");
    await views.click();
    await page.locator(`[data-preset="${id}"]`).click();
    await page.locator("#photograph").click();
    await page.locator("#export-photo:enabled").waitFor({ timeout });
    const json = await download(page, id, "json");
    const png = await download(page, id, "png");
    expect(png.name).toBe(json.name.replace(/\.json$/, ".png"));
    await checkImage(page, png.path, id);
    const record: unknown = JSON.parse(await readFile(json.path, "utf8"));
    const view = presets[id].view;
    expect(record).toMatchObject({
      format: "nullray-photograph",
      version: 1,
      view: JSON.parse(JSON.stringify(viewInput(view))),
      detector: {
        ...viewport,
        samples: 64,
        sequence: {
          name: "Halton",
          bases: [2, 3],
          first: 0,
          center: [63 / 128, expect.closeTo(155 / 324, 12)],
          shutter: { rule: "stratified midpoint", orderBase: 5 },
        },
        // Both reference photographs resolve the complete 64-ray sequence
        // and fit the unscaled sample range on the validation adapter.
        coverage: {
          samplesPerPixel: 64,
          pixels: viewport.width * viewport.height,
          unresolvedSamples: 0,
          unresolvedPixels: 0,
          extendedSamples: 0,
          extendedPixels: 0,
        },
      },
      output: { format: "PNG", colorSpace: "Display P3", range: "SDR", bitsPerChannel: 8 },
    });
    await page.screenshot({ path: `${output}/${id}-interface.png` });
    // Reopen through the actual file input from a different scene. The
    // recorded coverage describes the old image, never this new rendering.
    await views.click();
    await page.locator('[data-preset="shadow"]').click();
    await page.locator("#critical-curve").waitFor();
    await views.click();
    await page.locator("details:has(#load-photo) summary").click();
    await page.locator("#load-photo").setInputFiles(json.path);
    await page.waitForURL((candidate) => candidate.hash === encodeView(view));
    // The URL is pushed before the live view switches away from the capture mask.
    expect(await page.locator("#diagnostic").inputValue()).toBe(view.diagnostic);
    await page.locator('#observation-state[aria-busy="false"]').waitFor({ timeout });
    expect(await page.locator("#retry").isVisible()).toBe(false);
    expect(await page.locator("#photo-status").isVisible()).toBe(false);
    expect(await page.pageErrors()).toEqual([]);
  },
);
