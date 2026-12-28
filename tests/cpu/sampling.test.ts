import { expect, test } from "vitest";

import { detectorFrame } from "../../src/gpu/imaging/plan.ts";
import { sampleBatch, sampleCounts, sampleOffset } from "../../src/gpu/imaging/sampling.ts";
import { presets } from "../../src/scene/presets.ts";

test("detector controls follow the observing band, reference view and shutter mode", () => {
  const analyzer = 0.37,
    whiteBalance = 6200,
    shutter = 2;
  for (const [view, diagnostic, sampling, expected] of [
    [presets.classic.view, "image", "settle", { analyzer, whiteBalance, shutter }],
    [presets.classic.view, "image", "live", { analyzer, whiteBalance, shutter: 0 }],
    [
      presets.refraction.view,
      "image",
      "photograph",
      { analyzer: null, whiteBalance: undefined, shutter },
    ],
    [presets.refraction.view, "vacuum", "photograph", { analyzer: null, whiteBalance, shutter: 0 }],
  ] as const) {
    const frame = detectorFrame(
      view.scene,
      {
        width: 32,
        height: 24,
        hdr: false,
        resolutionScale: 1,
        time: 0,
        sampling,
        appearance: view.appearance,
        presentation: { ...view, diagnostic, analyzer, whiteBalance, shutter },
      },
      8192,
    );
    expect(frame, `${diagnostic} ${sampling}`).toMatchObject(expected);
  }
});

test.for(["settle", "photograph"] as const)(
  "%s integrates affine light over a centered pixel and shutter interval",
  (mode) => {
    const samples = sampleCounts[mode];
    const times: number[] = [];
    for (let i = 0; i < samples;) {
      const batch = sampleBatch(mode, i, 16);
      times.push(...(batch.times ?? []));
      i += batch.side ** 2;
    }
    expect(times.toSorted((a, b) => a - b)).toEqual(
      Array.from({ length: samples }, (_, i) => 16 * ((i + 0.5) / samples - 0.5)),
    );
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
