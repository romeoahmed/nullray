import type { RayPath } from "../physics/ray-path.ts";
import { isPolarimetric } from "../scene/presentation.ts";
import type { Scene } from "../scene/scene.ts";
import { deviceProfile, requestDevice, watchDevice } from "./device.ts";
import type { DeviceProfile } from "./device.ts";
import { createAccumulation } from "./imaging/accumulation.ts";
import { createBloom } from "./imaging/bloom.ts";
import type { Coverage } from "./imaging/coverage.ts";
import { detectorFrame, planFrame } from "./imaging/plan.ts";
import type { DetectorFrame, RenderSettings } from "./imaging/plan.ts";
import { createPolarimeter } from "./imaging/polarimeter.ts";
import { createPresentation } from "./imaging/presentation.ts";
import { sampleCounts, sampleBatch } from "./imaging/sampling.ts";
import type { SampleBatch } from "./imaging/sampling.ts";
import { detectorTiles, tileSide } from "./imaging/tiles.ts";
import type { DetectorTile } from "./imaging/tiles.ts";
import { createOptics } from "./optics/engine.ts";
import type { Optics } from "./optics/engine.ts";

/**
 * Device/canvas owner for serial optical, detector, and presentation work.
 *
 * @remarks
 * The worker schedules submissions and rejects stale replies. Returned promises
 * must settle before replacing resources used by inspection or readback.
 */
export interface Renderer {
  /** Await the requested specialization outside the timed submission. */
  readonly prepare: Optics["prepare"];
  /** Inspect the last optical frame while the worker holds its submission lock. */
  inspect(point?: readonly [number, number]): Promise<RayPath>;
  /** Serializable capabilities of the device executing this renderer. */
  readonly profile: DeviceProfile;
  /** Resolve after submitted GPU work completes, allowing bounded frame scheduling. */
  finished(): Promise<void>;
  /**
   * Read missing weights for the current non-live sample sequence.
   *
   * @remarks
   * Submit its history writes first. Throws if no accumulated image is available;
   * the result reports missing samples, not an image-error bound.
   */
  coverage(): Promise<Coverage>;
  /**
   * Snapshot the completed 64-sample photograph as an SDR Display P3 PNG.
   *
   * @remarks
   * Throws if the active renderer has no completed photograph. The asynchronous result
   * contains 8-bit display pixels, not HDR radiance or coverage metadata.
   */
  exportPNG(): Promise<Blob>;
  /** Submit one tile. Return the completed samples per pixel or the fraction of rays traced in an incomplete image. */
  render(scene: Scene, settings: RenderSettings): number | { readonly fraction: number };
  /** Release the device and canvas context; safe to call repeatedly. */
  dispose(): void;
}

/**
 * Acquire a device and own an OffscreenCanvas rendering context.
 *
 * @param canvas - Transferred canvas whose previous renderer has already been disposed.
 * @param signal - Cancels initialization and any unfinished catalogue download.
 * @param onFailure - Report device loss or uncaptured GPU errors, including during startup.
 * @returns The renderer owner; initialization failure rejects and releases acquired resources. Dispose the owner when the worker replaces it.
 */
export async function createRenderer(
  canvas: OffscreenCanvas,
  signal: AbortSignal,
  onFailure: (error: Error) => void,
): Promise<Renderer> {
  const device = await requestDevice();
  using owned = new DisposableStack();
  owned.defer(() => device.destroy());
  signal.throwIfAborted();
  const health = owned.use(watchDevice(device));
  void health.failure.then(onFailure);
  const profile = deviceProfile(device);
  const presentation = owned.adopt(await createPresentation(device, canvas), (value) =>
    value.dispose(),
  );
  const bloomFilter = owned.adopt(await createBloom(device), (value) => value.clear());
  const optics = owned.adopt(
    await createOptics(device, { compilation: "progressive", signal }),
    (value) => value.dispose(),
  );
  const accumulation = owned.adopt(await createAccumulation(device), (value) => value.dispose());
  const polarimeter = owned.adopt(await createPolarimeter(device), (value) => value.dispose());
  let previous: DetectorFrame | undefined;
  let scattered: GPUTexture | undefined;
  let samples = 0;
  let coverage: Promise<Coverage> | undefined;
  let displayed: GPUTexture | undefined;
  let stokes: GPUTexture | undefined;
  let tiles: readonly DetectorTile[] = [];
  let tileIndex = 0;
  let batch: SampleBatch;
  let traced = 0;
  const lifetime = owned.move();
  return {
    prepare: optics.prepare,
    inspect(point) {
      return optics.inspect(point);
    },
    finished() {
      return device.queue.onSubmittedWorkDone();
    },
    coverage() {
      if (!previous || previous.sampling === "live" || tileIndex > 0) {
        throw new Error("No refined image is available.");
      }
      coverage ??= accumulation.coverage();
      return coverage;
    },
    exportPNG() {
      if (
        !displayed ||
        previous?.sampling !== "photograph" ||
        samples !== sampleCounts.photograph
      ) {
        throw new Error("Refine a still image before exporting it.");
      }
      return presentation.exportPNG(displayed, scattered ?? displayed, previous);
    },
    profile,
    render(scene, settings) {
      const next = detectorFrame(scene, settings, device.limits.maxTextureDimension2D);
      const plan = planFrame(previous, next, samples);
      if (plan === "skip") {
        return samples;
      }
      if (!next.bloom && previous?.bloom) {
        bloomFilter.clear();
        scattered = undefined;
      }
      const { width, height, sampling, time, view, appearance, opticalView } = next;
      if (plan === "restart") {
        samples = 0;
        tileIndex = 0;
        if (sampling === "live" && previous?.sampling !== "live") {
          accumulation.clear();
        }
        traced = 0;
      }
      const encoder = device.createCommandEncoder();
      if (plan === "restart" || plan === "sample") {
        coverage = undefined;
        if (tileIndex === 0) {
          batch = sampleBatch(sampling, samples, next.shutter);
          tiles = sampling === "live" ? [] : detectorTiles(width, height, tileSide / batch.side);
        }
        const tile = tiles[tileIndex];
        const frame = { time, view: opticalView, appearance, preview: sampling === "live" };
        const count = batch.side ** 2;
        if (tile) {
          const { stokes: sample } = optics.encode(encoder, scene, width, height, {
            ...frame,
            tile,
            batch,
          });
          stokes = accumulation.encode(encoder, sample, batch, tile);
          traced += tile.width * tile.height * count;
          if (++tileIndex < tiles.length) {
            // Keep the last complete canvas visible until all cores are ready.
            device.queue.submit([encoder.finish()]);
            previous = next;
            return { fraction: traced / (width * height * sampleCounts[sampling]) };
          }
        } else {
          stokes = optics.encodeLive(encoder, scene, width, height, frame);
        }
        tileIndex = 0;
        samples += count;
      }
      if (stokes && plan !== "present") {
        displayed = polarimeter.encode(
          encoder,
          stokes,
          next.analyzer,
          isPolarimetric(view) ? view : "image",
        );
        scattered = undefined;
      }
      if (!displayed) {
        throw new Error("No radiance is available for presentation.");
      }
      if (next.bloom > 0) {
        scattered ??= bloomFilter.encode(encoder, displayed);
      }
      presentation.encode(encoder, displayed, scattered ?? displayed, next);
      device.queue.submit([encoder.finish()]);
      previous = next;
      return samples;
    },
    dispose() {
      lifetime.dispose();
    },
  };
}
