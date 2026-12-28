import * as fc from "fast-check";
import { expect } from "vitest";

import { compileShader } from "../../src/gpu/device.ts";
import { createAccumulation } from "../../src/gpu/imaging/accumulation.ts";
import { createCoverageReader } from "../../src/gpu/imaging/coverage.ts";
import { createPolarimeter } from "../../src/gpu/imaging/polarimeter.ts";
import {
  centerSample,
  sampleBatch,
  sampleCounts,
  sampleOffset,
} from "../../src/gpu/imaging/sampling.ts";
import { detectorTiles, tileSide } from "../../src/gpu/imaging/tiles.ts";
import { createOptics } from "../../src/gpu/optics/engine.ts";
import { starsSource } from "../../src/gpu/optics/shaders.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialScene } from "../../src/scene/scene.ts";
import { test, readPixels } from "./compute.ts";

test("unpolarized sky preserves faint Q/U and invalidates all components on failure", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const image = owned.adopt(
    device.createTexture({
      size: [4, 1, 4],
      format: "rgba16float",
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    }),
    (v) => v.destroy(),
  );
  const module = await compileShader(
    device,
    {
      ...starsSource,
      "probe.wgsl": `
    @compute @workgroup_size(1) fn prepare(@builtin(global_invocation_id) id: vec3u) {
      let i = select(32768.0, 131072.0, id.x == 2u);
      store_stokes(vec2i(id.xy), vec4f(i,i/2,i/4,1), vec3f(-i/16), vec3f(i/32));
    }
    @compute @workgroup_size(1) fn finish(@builtin(global_invocation_id) id: vec3u) {
      let pixel = vec2i(id.xy);
      let base = textureLoad(foreground, pixel, 0);
      var sky = vec4f(98304,0,0,1);
      if (id.x == 1u) {sky = vec4f(0);}
      if (id.x == 2u) {sky = vec4f(131072,0,0,1);}
      if (id.x == 3u) {sky = vec4f(vec3f(exp2(65.0)), 1);}
      add_sky(pixel, base, sky);
    }`,
    },
    "extended and unsupported backgrounds",
  );
  const stages = await Promise.all(
    ["prepare", "finish"].map((entryPoint) =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } }),
    ),
  );
  const history = owned.adopt(await createAccumulation(device), (v) => v.dispose());
  const encoder = device.createCommandEncoder();
  for (const [index, pipeline] of stages.entries()) {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries:
          index === 0
            ? [{ binding: 1, resource: image.createView() }]
            : [
                { binding: 1, resource: image.createView({ arrayLayerCount: 3 }) },
                { binding: 8, resource: image.createView({ dimension: "2d", baseArrayLayer: 3 }) },
              ],
      }),
    );
    pass.dispatchWorkgroups(4);
    pass.end();
  }
  const average = history.encode(encoder, image, centerSample);
  device.queue.submit([encoder.finish()]);
  const [i, q, u] = await Promise.all([
    readPixels(device, image),
    readPixels(device, image, 0, 1),
    readPixels(device, image, 0, 2),
  ]);
  for (const channel of [i, q, u]) {
    expect(Array.from(channel.slice(4, 8))).toEqual([0, 0, 0, 0]);
    expect([channel[3], channel[11]]).toEqual(channel === i ? [4, 5] : [1, 4]);
  }
  // An orthogonal analyzer sum alone would not reveal a Q/U scaling error.
  for (const [offset, foregroundFraction] of [
    [0, 1 / 4],
    [8, 1 / 2],
  ] as const) {
    expect(i[offset]).toBe(16384);
    expect(i[offset + 1]).toBe((16384 * foregroundFraction) / 2);
    const foreground = offset === 0 ? 32768 : 16384;
    expect(q[offset]).toBe(-foreground / 16);
    expect(u[offset]).toBe(foreground / 32);
  }
  // At the sky exponent both polarized components would underflow in f16.
  const [measured, meanQ, meanU] = await Promise.all([
    readPixels(device, average),
    readPixels(device, average, 0, 1),
    readPixels(device, average, 0, 2),
  ]);
  expect([measured[12], meanQ[12], meanU[12]]).toEqual([2 ** 65, -2048, 1024]);
  expect([measured[0], measured[8]]).toEqual([131072, 262144]);
  const detector = owned.adopt(await createPolarimeter(device), (value) => value.dispose());
  // The analyzer measures (I + Q)/2 at 0° and (I + U)/2 at 45°.
  for (const [data, angle, expected] of [
    [image, 0, [64512, 0, 126976]],
    [average, Math.PI / 4, [66048, 0, 133120]],
  ] as const) {
    const command = device.createCommandEncoder();
    const output = detector.encode(command, data, angle, "image");
    device.queue.submit([command.finish()]);
    // The next iteration reuses the measured image.
    // oxlint-disable-next-line no-await-in-loop
    const pixels = await readPixels(device, output);
    expect([pixels[0], pixels[4], pixels[8]]).toEqual(expected);
  }
  expect([measured[3], measured[7], measured[11]]).toEqual([1, 0, 1]);
  expect(await history.coverage()).toEqual({
    pixels: 4,
    samplesPerPixel: 1,
    unresolvedPixels: 1,
    unresolvedSamples: 1,
    extendedPixels: 3,
    extendedSamples: 3,
  });
});

test("coverage counts overlapping missing and extended pixels in partial workgroups", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const coverage = await createCoverageReader(device);
  const width = 17,
    height = 19;
  const missing = new Float32Array(width * height * 4);
  const scaled = new Float32Array(missing.length);
  let unresolvedPixels = 0,
    unresolvedSamples = 0,
    extendedPixels = 0,
    extendedSamples = 0;
  for (let pixel = 0; pixel < width * height; pixel++) {
    const failed = pixel % 65;
    const bright = Math.min(pixel % 9, 64 - failed);
    missing[pixel * 4 + 3] = failed;
    scaled[pixel * 4 + 3] = bright;
    unresolvedPixels += Number(failed > 0);
    unresolvedSamples += failed;
    extendedPixels += Number(bright > 0);
    extendedSamples += bright;
  }
  const history = owned.adopt(
    device.createTexture({
      size: [width, height, 3],
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }),
    (v) => v.destroy(),
  );
  for (const [layer, data] of [scaled, missing].entries()) {
    device.queue.writeTexture(
      { texture: history, origin: [0, 0, layer + 1] },
      data,
      { bytesPerRow: width * 16 },
      [width, height],
    );
  }
  expect(await coverage(history, 64)).toEqual({
    pixels: width * height,
    samplesPerPixel: 64,
    unresolvedPixels,
    unresolvedSamples,
    extendedPixels,
    extendedSamples,
  });
});

test("signed histories restore each exponent before averaging and reset all counts together", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const accumulation = owned.adopt(await createAccumulation(device), (v) => v.dispose());
  const image = owned.adopt(
    device.createTexture({
      size: [4, 4, 3],
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }),
    (v) => v.destroy(),
  );
  // Alpha is zero for a missing ray, one for a regular sample or 1 + exponent.
  const sample = fc.tuple(fc.integer({ min: -256, max: 1024 }), fc.constantFrom(0, 1, 1, 1, 4, 8));
  await fc.assert(
    fc.property(fc.array(sample, { minLength: 64, maxLength: 64 }), async (samples) => {
      let sum = 0,
        absolute = 0,
        missing = 0,
        extended = 0;
      let output: GPUTexture | undefined;
      for (let index = 0; index < samples.length; index += 16) {
        const cells = samples.slice(index, index + 16).map(([mantissa, status]) => {
          // Exactly representable halves, extended peaks in [2¹⁴, 2¹⁵).
          const value = status > 1 ? 16384 + (Math.abs(mantissa) % 1024) * 16 : mantissa;
          const expected = status === 0 ? 0 : value * 2 ** (status - 1);
          sum += expected;
          absolute += Math.abs(expected);
          missing += Number(status === 0);
          extended += Number(status > 1);
          return { value, status };
        });
        for (const [layer, coefficient] of [1, -1 / 4, 1 / 2].entries()) {
          device.queue.writeTexture(
            { texture: image, origin: [0, 0, layer] },
            new Float16Array(
              cells.flatMap(({ value, status }) => [value * coefficient, 0, 0, status]),
            ),
            { bytesPerRow: 32 },
            [4, 4],
          );
        }
        const encoder = device.createCommandEncoder();
        output = accumulation.encode(encoder, image, { first: index, side: 4 });
        device.queue.submit([encoder.finish()]);
      }
      if (!output) {
        throw new Error("No history produced.");
      }
      const mean = sum / samples.length;
      const [i, q, u] = await Promise.all([
        readPixels(device, output),
        readPixels(device, output, 0, 1),
        readPixels(device, output, 0, 2),
      ]);
      for (const [data, expected] of [
        [i, mean],
        [q, -mean / 4],
        [u, mean / 2],
      ] as const) {
        expect(Math.abs((data[0] ?? NaN) - expected)).toBeLessThan(
          (2e-6 * absolute) / samples.length + 1e-4,
        );
      }
      expect(i[3]).toBeCloseTo(1 - missing / samples.length, 6);
      expect(await accumulation.coverage()).toMatchObject({
        unresolvedSamples: missing,
        extendedSamples: extended,
      });
    }),
    {
      numRuns: 8,
      examples: [
        [Array.from({ length: 64 }, (_, i) => [i * 16, i % 6])],
        [Array.from({ length: 64 }, () => [700, 0])],
      ],
    },
  );
});

test("one live submission preserves the analyzed image across four unequal tiles", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const analyzer = owned.adopt(await createPolarimeter(device), (value) => value.dispose());
  // Keep one stellar index so both passes visit stars in the same order.
  const size = tileSide + 1;
  const frame = { time: 14, view: "image", appearance: initialAppearance, preview: true } as const;
  function render(live: boolean) {
    const command = device.createCommandEncoder();
    const stokes = live
      ? optics.encodeLive(command, initialScene, size, size, frame)
      : optics.encode(command, initialScene, size, size, frame).stokes;
    const measured = analyzer.encode(command, stokes, 0.37, "image");
    device.queue.submit([command.finish()]);
    return readPixels(device, measured);
  }
  const direct = await render(false);
  const tiled = await render(true);
  // Allow two f16 rounding intervals in the analyzed channels. Coverage is exact.
  const mismatch = tiled.findIndex((sample, index) => {
    const expected = direct[index] ?? NaN;
    const tolerance = index % 4 === 3 ? 0 : Math.max(2 ** -23, Math.abs(expected) * 2 ** -9);
    return !(Math.abs(sample - expected) <= tolerance);
  });
  expect(mismatch).toBe(-1);
});

// Three reversed base-5 digits give a strict ordering for all 64 times.
const rank = (i: number) => 25 * (i % 5) + 5 * (Math.floor(i / 5) % 5) + Math.floor(i / 25);

test("a tiled shutter exposure matches individual Halton rays at their own epochs", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (v) => v.dispose());
  const accumulation = owned.adopt(await createAccumulation(device), (v) => v.dispose());
  const analyzer = owned.adopt(await createPolarimeter(device), (v) => v.dispose());
  const width = 47,
    height = 29;
  const shutter = 16;
  const order = Array.from({ length: 64 }, (_, i) => i).toSorted((a, b) => rank(a) - rank(b));
  const appearance = { ...initialAppearance, skyBrightness: 2 };
  const render = async (limit: number, interleaved: boolean) => {
    let result: GPUTexture | undefined;
    let index = 0;
    while (index < sampleCounts.photograph) {
      const batch = interleaved
        ? sampleBatch("photograph", index, shutter)
        : ({ first: index, side: 1, offsets: sampleOffset("photograph", index) } as const);
      for (const tile of detectorTiles(width, height, limit)) {
        const encoder = device.createCommandEncoder();
        const image = optics.encode(encoder, initialScene, width, height, {
          appearance,
          time: interleaved ? 14 : 14 + shutter * ((order.indexOf(index) + 0.5) / 64 - 0.5),
          view: "image",
          batch,
          tile,
        });
        result = accumulation.encode(encoder, image.stokes, batch, tile);
        device.queue.submit([encoder.finish()]);
      }
      index += batch.side ** 2;
    }
    if (!result) {
      throw new Error("No accumulated samples.");
    }
    const command = device.createCommandEncoder();
    const measured = analyzer.encode(command, result, 0.37, "image");
    if (!interleaved) {
      // Inspect the instantaneous midpoint separately from the temporal quadrature.
      optics.encode(command, initialScene, width, height, { appearance, time: 14, view: "image" });
    }
    device.queue.submit([command.finish()]);
    return {
      pixels: await readPixels(device, measured),
      coverage: await accumulation.coverage(),
      ray: await optics.inspect([0.27, 0.41]),
    };
  };
  const full = await render(64, false);
  const tiled = await render(17, true);
  expect(full.coverage).toMatchObject({ samplesPerPixel: 64, unresolvedSamples: 0 });
  expect(tiled.coverage).toEqual(full.coverage);
  expect(tiled.ray).toEqual(full.ray);
  expect(tiled.pixels).toEqual(full.pixels);
});
