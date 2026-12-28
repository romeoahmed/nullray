import type { SourceAppearance } from "../../scene/appearance.ts";
import { isPhotographic, isPolarimetric } from "../../scene/presentation.ts";
import type { Presentation } from "../../scene/presentation.ts";
import type { Scene } from "../../scene/scene.ts";
import { sampleCounts } from "./sampling.ts";
import type { SamplingMode } from "./sampling.ts";

/** One requested frame. Width and height are positive native device-pixel counts. */
export interface RenderSettings {
  readonly width: number;
  readonly height: number;
  readonly appearance: SourceAppearance;
  readonly presentation: Presentation;
  /** Fixed or Auto scale per axis. Photography always requests native pixels. */
  readonly resolutionScale: number;
  readonly hdr: boolean;
  /** Detector epoch in M before adding the observer's clock offset. */
  readonly time: number;
  readonly sampling: SamplingMode;
}

/**
 * Resolve effective controls and bound the requested raster by the device limit.
 * Optical I, Q and U are common to intensity, polarization fraction and angle.
 */
export function detectorFrame(scene: Scene, settings: RenderSettings, maxDimension: number) {
  const { appearance, presentation, sampling, resolutionScale, width, height, hdr, time } =
    settings;
  const { exposureEV, whiteBalance, bloom, analyzer, diagnostic: view } = presentation;
  const photographic = isPhotographic(view);
  const scale = Math.min(
    sampling === "photograph" ? 1 : resolutionScale,
    maxDimension / Math.max(width, height),
  );
  const opticalView = isPolarimetric(view) ? "image" : view;
  return {
    scene,
    appearance,
    sampling,
    hdr,
    time,
    view,
    shutter: sampling !== "live" && view === "image" ? presentation.shutter : 0,
    opticalView,
    photographic,
    width: Math.max(1, Math.floor(width * scale)),
    height: Math.max(1, Math.floor(height * scale)),
    displayGain: photographic ? 2 ** exposureEV : 1,
    whiteBalance:
      view === "vacuum" || (view === "image" && !scene.plasma) ? whiteBalance : undefined,
    bloom: photographic ? bloom : 0,
    analyzer: view === "image" && !scene.plasma ? analyzer : null,
  } as const;
}

export type DetectorFrame = ReturnType<typeof detectorFrame>;

/**
 * Select the earliest affected pass. Source records retain identity between
 * worker updates. An unfinished sequence always completes its next tile first.
 */
export function planFrame(
  previous: DetectorFrame | undefined,
  next: DetectorFrame,
  samples: number,
) {
  if (
    !previous ||
    previous.width !== next.width ||
    previous.height !== next.height ||
    previous.scene !== next.scene ||
    previous.appearance !== next.appearance ||
    previous.time !== next.time ||
    previous.shutter !== next.shutter ||
    previous.sampling !== next.sampling ||
    previous.opticalView !== next.opticalView
  ) {
    return "restart";
  }
  if (samples < sampleCounts[next.sampling]) {
    return "sample";
  }
  if (previous.view !== next.view || previous.analyzer !== next.analyzer) {
    return "measure";
  }
  if (
    previous.displayGain !== next.displayGain ||
    previous.bloom !== next.bloom ||
    previous.whiteBalance !== next.whiteBalance ||
    previous.hdr !== next.hdr
  ) {
    return "present";
  }
  return "skip";
}
