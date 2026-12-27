import * as fc from "fast-check";
import { expect, test } from "vitest";

import { resolutionScale, nextPixelBudget } from "../../src/runtime/worker/resolution.ts";

const pixelBudget = fc.integer({ min: 160 * 90, max: 1920 * 1080 });

test("explicit resolution stays exact and only Auto playback uses the pixel budget", async () => {
  await fc.assert(
    fc.property(
      fc.integer({ min: 1, max: 16384 }),
      fc.integer({ min: 1, max: 16384 }),
      fc.double({ min: 0.25, max: 1, noNaN: true }),
      pixelBudget,
      (width, height, ceiling, budget) => {
        expect(resolutionScale(ceiling, true, width, height, budget)).toBe(ceiling);
        expect(resolutionScale(ceiling, false, width, height, budget)).toBe(ceiling);
        expect(resolutionScale("auto", false, width, height, budget)).toBe(1);
        const scale = resolutionScale("auto", true, width, height, budget);
        expect(scale).toBeGreaterThan(0);
        expect(scale).toBeLessThanOrEqual(1);
        const pixels = width * height;
        expect((pixels * scale ** 2) / Math.min(pixels, budget)).toBeCloseTo(1, 14);
      },
    ),
  );
});

test("Auto converges under pixel-proportional load and holds its budget in the dead band", async () => {
  await fc.assert(
    fc.property(pixelBudget, pixelBudget, (start, pixelsAt33ms) => {
      const time = (pixels: number) => (33 * pixels) / pixelsAt33ms;
      let budget = start;
      for (let i = 0; i < 30; i++) {
        budget = nextPixelBudget(budget, budget, time(budget));
      }
      expect(time(budget)).toBeGreaterThanOrEqual(24);
      expect(time(budget)).toBeLessThanOrEqual(42);
    }),
  );
  const budget = 640 * 360;
  for (const time of [24, 42, NaN, 0]) {
    expect(nextPixelBudget(budget, budget / 2, time)).toBe(budget);
  }
});
