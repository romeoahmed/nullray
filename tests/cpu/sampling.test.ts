import { expect, test } from "vitest";

import { sampleCounts, sampleOffset } from "../../src/gpu/imaging/sampling.ts";

test.for(["settle", "photograph"] as const)(
  "%s integrates affine light over a centered detector pixel",
  (mode) => {
    const samples = sampleCounts[mode];
    const points = Array.from({ length: samples }, (_, i) => sampleOffset(mode, i));
    expect(new Set(points.map(([x, y]) => `${x},${y}`)).size).toBe(samples);
    for (const axis of [0, 1] as const) {
      // The shader receives binary32 jitter. Measure the first moment after upload rounding.
      const coordinates = points.map((point) => Math.fround(point[axis]));
      expect(coordinates.every((value) => Math.abs(value) < 0.5)).toBe(true);
      expect(Math.abs(coordinates.reduce((a, b) => a + b, 0) / samples)).toBeLessThan(1e-8);
      const strata = mode === "settle" ? 4 : axis === 0 ? 64 : 27;
      const occupied = new Set(coordinates.map((x) => Math.floor((x + 0.5) * strata)));
      expect(occupied.size).toBe(strata);
    }
  },
);
