import { server } from "vitest/browser";

import { deviceProfile } from "../src/gpu/device.ts";
import { createOptics } from "../src/gpu/optics/engine.ts";
import { isPolarimetric } from "../src/scene/presentation.ts";
import { presets } from "../src/scene/presets.ts";
import { viewInput } from "../src/scene/view-codec.ts";
import { readPixels, test } from "../tests/support/gpu.ts";
import { gpuContext } from "./context.ts";

const width = 320,
  height = 180;
const measurement = { iterations: 8, time: 0, warmupIterations: 1, warmupTime: 0 };

/** Decode a single sample after timing. The absolute RGB sum can reveal an empty frame. */
function imageCoverage(pixels: Float32Array) {
  let unresolved = 0,
    extended = 0,
    absoluteRGB = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    const [r = NaN, g = NaN, b = NaN, status = NaN] = pixels.subarray(i, i + 4);
    if (![r, g, b].every(Number.isFinite) || !Number.isInteger(status) || status < 0) {
      throw new Error(`Invalid optical sample at pixel ${i / 4}.`);
    }
    if (status === 0) {
      unresolved++;
      continue;
    }
    if (status > 1) {
      extended++;
    }
    absoluteRGB += (Math.abs(r) + Math.abs(g) + Math.abs(b)) * 2 ** (status - 1);
  }
  return { samples: pixels.length / 4, unresolved, extended, absoluteRGB };
}

const workloads = Object.entries(presets).map(([id, { view }]) => ({ id, view }));

test.for(workloads)("$id optical frame", async ({ id, view }, { device, bench, annotate }) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const settings = {
    appearance: view.appearance,
    time: view.time,
    view: isPolarimetric(view.diagnostic) ? "image" : view.diagnostic,
  } as const;
  let radiance: GPUTexture | undefined;
  await bench(
    `${id} / submitted frame wall-clock ms`,
    { writeResult: `test-results/bench/${id}.json` },
    async () => {
      const encoder = device.createCommandEncoder();
      radiance = optics.encode(encoder, view.scene, width, height, settings).stokes;
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    },
  ).run(measurement);
  if (!radiance) {
    throw new Error("No benchmark frame was rendered.");
  }
  const body = JSON.stringify(
    {
      ...(await gpuContext(deviceProfile(device), "GPUQueue.onSubmittedWorkDone")),
      measurement,
      id,
      view: viewInput(view),
      width,
      height,
      samplesPerPixel: 1,
      coverage: imageCoverage(await readPixels(device, radiance)),
      scope:
        "One instantaneous center ray per pixel on reused resources, without live filtering. Excludes initialization, readback, bloom, overlays and presentation.",
    },
    null,
    2,
  );
  await server.commands.writeFile(`test-results/bench/${id}-context.json`, body);
  await annotate("Frame context", {
    body,
    bodyEncoding: "utf-8",
    contentType: "application/json",
  });
});
