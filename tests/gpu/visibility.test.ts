import { expect } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import type { SourceAppearance } from "../../src/scene/appearance.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { createScene } from "../../src/scene/scene.ts";
import type { SceneInput } from "../../src/scene/scene.ts";
import { readPixels, test } from "../support/gpu.ts";

type Pixel = readonly [x: number, y: number];
type Setup = SceneInput & Pick<SourceAppearance, "diskThickness" | "diskOpticalDepth">;

/** Replay the detector coordinates from 868ffac. Only the readback uses tile-local indices. */
async function observation(
  device: GPUDevice,
  rasterWidth: number,
  rasterHeight: number,
  pixels: readonly Pixel[],
  { diskThickness, diskOpticalDepth, ...input }: Setup,
) {
  const roll = -0.45;
  const scene = createScene({
    ...input,
    camera: { forward: [-1, 0, 0], up: [0, -Math.cos(roll), Math.sin(roll)] },
  });
  if (!scene.ok) {
    throw new Error(scene.error);
  }
  const xs = pixels.map(([x]) => x);
  const ys = pixels.map(([, y]) => y);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  const width = Math.max(...xs) - x + 1;
  const height = Math.max(...ys) - y + 1;
  // A dark sky isolates volume emission and needs no stellar halo.
  const tile = {
    rasterWidth,
    rasterHeight,
    x,
    y,
    width,
    height,
    originX: x,
    originY: y,
    traceWidth: width,
    traceHeight: height,
  };
  const optics = await createOptics(device, { catalogue: [] });
  return {
    [Symbol.dispose]: () => optics.dispose(),
    inspect: ([i, j]: Pixel) => optics.inspect([(i + 0.5) / rasterWidth, (j + 0.5) / rasterHeight]),
    async render(otherUniverses = 0) {
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, scene.value, rasterWidth, rasterHeight, {
        appearance: {
          ...initialAppearance,
          diskTemperature: 30000,
          skyBrightness: 0,
          diskThickness,
          diskOpticalDepth,
          otherUniverses,
        },
        time: 0,
        view: "image",
        tile,
      });
      device.queue.submit([encoder.finish()]);
      const data = await readPixels(device, image.stokes);
      return ([i, j]: Pixel) => {
        const offset = 4 * ((j - y) * width + i - x);
        expect(data[offset + 3], `sample at (${i}, ${j})`).toBe(1);
        return data.subarray(offset, offset + 3);
      };
    },
  };
}

test("an inner turn reaches the next exterior and only its disk can light the shadow", async ({
  device,
}) => {
  // Unprojected radial steps once put a turn between the horizons, reflecting
  // these rays into the original illuminated exterior.
  const throughDisk = [
    [638, 292],
    [618, 336],
  ] as const;
  const pixels = [...throughDisk, [620, 336], [650, 269], [640, 340]] as const;
  using view = await observation(device, 1280, 720, pixels, {
    space: { spin: 0.7, charge: 0 },
    observer: { radius: 55, inclination: 1.18, azimuth: 1.45, fieldOfView: 0.64 },
    disk: { inner: 4, outer: 18, accretionRate: null },
    diskThickness: 0.045,
    diskOpticalDepth: 0.75,
  });
  const dark = await view.render();
  for (const pixel of pixels) {
    expect([...dark(pixel)], String(pixel)).toEqual([0, 0, 0]);
    // One inspection buffer serves all rays.
    // oxlint-disable-next-line no-await-in-loop
    const path = await view.inspect(pixel);
    expect(path.kind).toBe("infinity");
    expect(path.points.some((point) => point.block === "interior")).toBe(true);
    expect(path.points.at(-1)).toMatchObject({ block: "exterior", universe: -1, side: 1 });
  }
  const lit = await view.render(1);
  for (const pixel of throughDisk) {
    expect(lit(pixel)[1], String(pixel)).toBeGreaterThan(0);
  }
});

test("material clipping retains foreground light before an empty asymptotic tail", async ({
  device,
}) => {
  // Marching the empty inverse-radius tail once stalled and lost the entire foreground.
  const pixels = [
    [100, 45],
    [78, 54],
    [85, 55],
  ] as const;
  using view = await observation(device, 192, 108, pixels, {
    space: { spin: 0.85, charge: 0 },
    observer: { radius: 85, inclination: 1.05, azimuth: 1.45, fieldOfView: 0.85 },
    disk: { inner: 3.3, outer: 36, accretionRate: null },
    diskThickness: 0.06,
    diskOpticalDepth: 1.2,
    jet: { ...initialJet, gammaMin: 1600, density: 2e6, openingAngle: 0.055 },
  });
  const light = await view.render();
  for (const pixel of pixels) {
    expect(light(pixel)[1], String(pixel)).toBeGreaterThan(0);
    // oxlint-disable-next-line no-await-in-loop
    const path = await view.inspect(pixel);
    expect(path.kind).toBe("infinity");
    expect(path.frequency?.source).toBe("disk");
    expect(path.transmission).toBeGreaterThan(0);
    expect(path.transmission).toBeLessThan(1);
  }
});
