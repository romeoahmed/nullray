import { test } from "vitest";
import { page, server } from "vitest/browser";

import type { DeviceProfile } from "../src/gpu/device.ts";
import { photographSequence, sampleCounts } from "../src/gpu/imaging/sampling.ts";
import { createRenderClient } from "../src/runtime/client.ts";
import type { CompletedFrame } from "../src/runtime/protocol.ts";
import { presets } from "../src/scene/presets.ts";
import { initialSession, transition } from "../src/scene/session.ts";
import type { Session } from "../src/scene/session.ts";
import { viewInput } from "../src/scene/view-codec.ts";
import { gpuContext } from "./context.ts";

const width = 960,
  height = 600;
const turns = [0.02, 0.04, 0.06, 0.08, 0.06, 0.04, 0.02, 0];
const measurement = { iterations: 3, time: 0, warmupIterations: 0, warmupTime: 0 };

test.for(["classic", "blue"] as const)(
  "%s observation in a worker",
  { timeout: 240_000 },
  async (id, { bench, onTestFinished }) => {
    await page.viewport(width, height);
    const { view } = presets[id];
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "position:fixed;inset:0;width:100vw;height:100vh";
    document.body.append(canvas);
    const stopped = Promise.withResolvers<never>();
    let device: DeviceProfile | undefined;
    let ready = 0;
    let frame = Promise.withResolvers<CompletedFrame>();
    let png = Promise.withResolvers<Blob>();
    let ticks: { samples: number; time: number }[] = [];
    const created = performance.now();
    const client = createRenderClient(canvas, (event) => {
      if (event.type === "device") {
        ready = performance.now() - created;
        device = event.profile;
      } else if (event.type === "frame") {
        ticks.push({ samples: event.samples, time: performance.now() });
        if (event.samples === event.targetSamples) {
          frame.resolve(event);
        }
      } else if (event.type === "exported") {
        png.resolve(event.blob);
      } else if (event.type === "error" || event.type === "export-error") {
        stopped.reject(new Error(event.message));
      }
    });
    onTestFinished(() => {
      client.dispose();
      canvas.remove();
    });

    // Fix the epoch even during camera turns. Each update waits for the
    // final sample notification, including the real worker and rAF pacing.
    async function render(session: Session) {
      ticks = [];
      frame = Promise.withResolvers<CompletedFrame>();
      const start = performance.now();
      client.update(session, false, true, width, height, view.time);
      const result = await Promise.race([frame.promise, stopped.promise]);
      if (result.width !== width || result.height !== height || result.time !== view.time) {
        throw new Error("The renderer changed the benchmark raster or epoch.");
      }
      return {
        result,
        elapsed: ticks.map(({ time }) => time - start),
        samples: ticks.map(({ samples }) => samples),
      };
    }
    const live = { ...initialSession, view };
    const first = await render(live);
    if (!device) {
      throw new Error("Missing device profile.");
    }

    async function observe() {
      const interaction: number[] = [];
      for (const turn of turns) {
        const { scene } = view;
        const update = transition(live, {
          type: "scene",
          value: {
            ...scene,
            observer: { ...scene.observer, azimuth: scene.observer.azimuth + turn },
          },
        });
        if (!update.ok) {
          throw new Error(update.error);
        }
        // A new input starts only after the previous camera placement was displayed.
        // oxlint-disable-next-line no-await-in-loop
        const { elapsed } = await render(update.value);
        interaction.push(...elapsed);
      }
      const settle = await render({ ...live, motion: "paused" });
      const photograph = await render({ ...live, motion: "refining" });
      if (
        settle.result.samples !== sampleCounts.settle ||
        photograph.result.samples !== sampleCounts.photograph ||
        !photograph.result.coverage
      ) {
        throw new Error("Incomplete observation.");
      }
      png = Promise.withResolvers<Blob>();
      const start = performance.now();
      client.exportPhoto();
      const blob = await Promise.race([png.promise, stopped.promise]);
      return {
        interaction,
        settle: settle.elapsed,
        settleSamples: settle.samples,
        photograph: photograph.elapsed,
        photographSamples: photograph.samples,
        export: performance.now() - start,
        pngBytes: blob.size,
        coverage: photograph.result.coverage,
      };
    }
    const runs: Awaited<ReturnType<typeof observe>>[] = [];
    await bench(`${id} / complete observation`, async () => {
      runs.push(await observe());
    }).run(measurement);
    const report = {
      ...(await gpuContext(device, "Worker completion events on the main thread")),
      measurement,
      id,
      view: viewInput(view),
      width,
      height,
      turns,
      display: "SDR",
      photographSequence,
      start: { device: ready, firstFrame: first.elapsed[0] },
      runs,
      scope:
        "First frame warms the renderer. Interaction times are per turn in radians from the original azimuth. Settle and photograph times are cumulative from each request. Export ends on PNG receipt. Excludes browser launch, display scan-out and file writes.",
    };
    await server.commands.writeFile(
      `test-results/bench/${id}-observation.json`,
      JSON.stringify(report, null, 2),
    );
  },
);
