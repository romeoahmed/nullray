import { sampleCounts } from "../../gpu/imaging/sampling.ts";
import { createRenderer } from "../../gpu/renderer.ts";
import type { Renderer } from "../../gpu/renderer.ts";
import type { RenderEvent, RenderRequest } from "../protocol.ts";
import { renderIntent } from "./intent.ts";
import type { RenderIntent } from "./intent.ts";
import { initialPixelBudget, resolutionScale, nextPixelBudget } from "./resolution.ts";

const port = self as DedicatedWorkerGlobalScope;
let phase: "idle" | "starting" | "ready" | "failed" | "disposed" = "idle";
let renderer: Renderer | undefined;
let canvas: OffscreenCanvas | undefined;
let intent: RenderIntent | undefined;
/** Each attempt owns the canvas until its renderer is released. */
let attempt: AbortController | undefined;
let initializing = Promise.resolve();
let completedRevision = -1;
let samples = 0;
let pixelBudget = initialPixelBudget;
let liveFrames = 0;
let liveMilliseconds = 0;
let time = 0;
let previousTick: number | undefined;
let pending: Promise<void> | undefined;
let exportRequested = false;
let requestedInspection: Extract<RenderRequest, { type: "inspect" }> | undefined;

const emit = (event: RenderEvent) => port.postMessage(event);
const message = (error: unknown) => (error instanceof Error ? error.message : "Rendering failed.");

function fail(error: unknown) {
  if (phase === "disposed") {
    return;
  }
  phase = "failed";
  attempt?.abort();
  const old = renderer;
  renderer = undefined;
  old?.dispose();
  requestedInspection = undefined;
  exportRequested = false;
  emit({ type: "error", message: message(error) });
}

/** Only one submission, inspection or export may hold borrowed GPU resources. */
function submit(task: Promise<void>) {
  pending = task.finally(() => {
    pending = undefined;
    schedule();
  });
}

/** Playback is paced by the client. Accumulation can advance after each
 * completed submission, including tiles that are not yet presentable. */
function schedule() {
  if (phase !== "ready" || pending || !renderer || !canvas || !intent?.visible) {
    return;
  }
  if (exportRequested) {
    exportRequested = false;
    submit(exportPhoto(renderer, intent.revision));
  } else if (
    intent.revision !== completedRevision ||
    requestedInspection ||
    samples < sampleCounts[intent.sampling]
  ) {
    submit(draw(renderer, canvas, intent));
  }
}

/** Snapshot the latest accepted intent. Controls arriving during a draw replace the next frame. */
async function draw(submitted: Renderer, surface: OffscreenCanvas, frame: RenderIntent) {
  const { scene, appearance, presentation, resolution, hdr, width, height, revision, sampling } =
    frame;
  const stale = () => renderer !== submitted || intent !== frame || phase !== "ready";
  try {
    await submitted.prepare(scene, presentation.diagnostic);
    if (stale()) {
      return;
    }
    const now = performance.now();
    if (frame.animated && previousTick !== undefined) {
      time += Math.min(0.25, (now - previousTick) / 1000) * 10;
    }
    previousTick = frame.animated ? now : undefined;
    const epoch = time;
    const count = submitted.render(scene, {
      width,
      height,
      appearance,
      presentation,
      resolutionScale: resolutionScale(resolution, frame.animated, width, height, pixelBudget),
      hdr,
      time: epoch,
      sampling,
    });
    await submitted.finished();
    // Continuous dragging can supersede every frame. Retain its GPU cost
    // only while Auto is playing on the same raster, never its stale output.
    if (
      renderer === submitted &&
      frame.animated &&
      resolution === "auto" &&
      intent?.animated &&
      intent.resolution === "auto" &&
      intent.visible &&
      intent.width === width &&
      intent.height === height
    ) {
      liveMilliseconds += performance.now() - now;
      liveFrames++;
      if (liveFrames === 8) {
        pixelBudget = nextPixelBudget(
          pixelBudget,
          surface.width * surface.height,
          liveMilliseconds / liveFrames,
        );
        liveFrames = 0;
        liveMilliseconds = 0;
      }
    }
    if (stale()) {
      return;
    }
    // An inspection needs only the current optical uniforms, even if the
    // image is still accumulating the first sample across multiple tiles.
    const inspect = requestedInspection;
    if (inspect) {
      requestedInspection = undefined;
      const { selection, point } = inspect;
      try {
        const path = await submitted.inspect(point);
        if (!stale()) {
          emit({ type: "ray-path", revision, selection, point, time: epoch, path });
        }
      } catch (error) {
        if (!stale()) {
          emit({ type: "inspect-error", revision, selection, message: message(error) });
        }
      }
    }
    if (stale()) {
      return;
    }
    if (typeof count !== "number") {
      if (sampling === "photograph") {
        emit({ type: "progress", revision, fraction: count.fraction });
      }
      return;
    }
    const coverage = count === sampleCounts.photograph ? await submitted.coverage() : undefined;
    if (stale()) {
      return;
    }
    samples = count;
    completedRevision = revision;
    emit({
      type: "frame",
      revision,
      time: epoch,
      samples,
      animated: frame.animated,
      targetSamples: sampleCounts[sampling],
      width: surface.width,
      height: surface.height,
      ...(coverage ? { coverage } : {}),
    });
  } catch (error) {
    if (!stale()) {
      fail(error);
    }
  }
}

function initialize(surface: OffscreenCanvas) {
  phase = "starting";
  attempt = new AbortController();
  const { signal } = attempt;
  const report = (error: unknown) => {
    if (!signal.aborted) {
      fail(error);
    }
  };
  emit({ type: "starting" });
  // WebGPU initialization cannot be interrupted. Finish releasing the previous
  // attempt before handing the same canvas to a retry.
  initializing = initializing.then(async () => {
    if (signal.aborted) {
      return;
    }
    try {
      const value = await createRenderer(surface, signal, report);
      if (signal.aborted) {
        value.dispose();
        return;
      }
      renderer = value;
      emit({ type: "device", profile: value.profile });
      phase = "ready";
      samples = 0;
      pixelBudget = initialPixelBudget;
      liveFrames = 0;
      liveMilliseconds = 0;
      completedRevision = -1;
      previousTick = undefined;
      schedule();
    } catch (error) {
      report(error);
    }
    return undefined;
  });
}

async function exportPhoto(submitted: Renderer, revision: number) {
  const current = () =>
    phase === "ready" && renderer === submitted && intent?.revision === revision;
  try {
    const blob = await submitted.exportPNG();
    if (current()) {
      emit({ type: "exported", revision, blob });
    }
  } catch (error) {
    if (current()) {
      emit({ type: "export-error", revision, message: message(error) });
    }
  }
}

async function dispose() {
  phase = "disposed";
  attempt?.abort();
  await Promise.all([initializing, pending]);
  renderer?.dispose();
  renderer = undefined;
  emit({ type: "disposed" });
  port.close();
}

port.addEventListener("message", ({ data }: MessageEvent<RenderRequest>) => {
  if (phase === "disposed") {
    return;
  }
  try {
    switch (data.type) {
      case "initialize":
        if (phase === "idle") {
          canvas = data.canvas;
          initialize(canvas);
        }
        break;
      case "update": {
        const next = renderIntent(intent, data);
        if (next.time !== undefined) {
          time = next.time;
          previousTick = undefined;
        }
        if (intent?.animated !== next.animated || intent.visible !== next.visible) {
          previousTick = undefined;
        }
        if (
          intent?.resolution !== next.resolution ||
          intent.animated !== next.animated ||
          intent.visible !== next.visible ||
          intent.width !== next.width ||
          intent.height !== next.height
        ) {
          liveFrames = 0;
          liveMilliseconds = 0;
        }
        // Compilation borrows no frame resources. A new view can start its
        // program while a superseded draw is still waiting for its own.
        if (pending && renderer && next.visible) {
          void Promise.allSettled([renderer.prepare(next.scene, next.presentation.diagnostic)]);
        }
        intent = next;
        requestedInspection = undefined;
        exportRequested = false;
        schedule();
        break;
      }
      case "tick":
        if (intent?.animated && intent.revision === data.revision) {
          completedRevision = -1;
          schedule();
        }
        break;
      case "retry":
        if (phase === "failed" && canvas) {
          // An in-flight frame may have advanced the clock before device loss.
          time = data.time;
          initialize(canvas);
        }
        break;
      case "export":
        if (
          renderer &&
          samples === sampleCounts.photograph &&
          data.revision === completedRevision &&
          intent?.revision === completedRevision
        ) {
          // A concurrent inspection still borrows the image. Serve this request
          // once it completes, unless an update supersedes the photograph.
          exportRequested = true;
          schedule();
        } else {
          emit({
            type: "export-error",
            revision: data.revision,
            message: "Wait for the current photograph to finish before saving it.",
          });
        }
        break;
      case "inspect":
        if (data.revision === intent?.revision) {
          requestedInspection = data;
          schedule();
        }
        break;
      case "dispose":
        void dispose();
        break;
    }
  } catch (error) {
    fail(error);
  }
});
