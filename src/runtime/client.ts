import { presentationOf } from "../scene/presentation.ts";
import type { Session } from "../scene/session.ts";
import type { RenderEvent, RenderRequest } from "./protocol.ts";

/**
 * Transfer a fresh canvas to a dedicated worker and coalesce accepted UI intent.
 *
 * @param canvas - Canvas that has never been transferred; transfer cannot be undone.
 * @param receive - Synchronous UI callback for current replies and lifecycle failures.
 * @returns A client owning the worker; dispose it before remounting with a fresh canvas.
 * Initialization/transfer failures throw. No GPU objects return through the protocol.
 */
export function createRenderClient(
  canvas: HTMLCanvasElement,
  receive: (event: RenderEvent) => void,
) {
  using owned = new DisposableStack();
  const worker = new Worker(new URL("./worker/main.ts", import.meta.url), {
    type: "module",
  });
  owned.defer(() => worker.terminate());
  const offscreen = canvas.transferControlToOffscreen();
  let phase: "active" | "failed" | "disposed" = "active";
  let revision = 0;
  let selection = 0;
  let scheduled: number | undefined;
  let previous: Session | undefined;
  let requested:
    | {
        readonly session: Session;
        readonly hdr: boolean;
        readonly visible: boolean;
        readonly width: number;
        readonly height: number;
        readonly time?: number;
      }
    | undefined;
  const send = (request: RenderRequest, transfer: Transferable[] = []) =>
    worker.postMessage(request, transfer);
  worker.addEventListener("message", ({ data }: MessageEvent<RenderEvent>) => {
    if (data.type === "disposed") {
      lifetime.dispose();
      return;
    }
    if (
      phase === "active" &&
      (!("revision" in data) || data.revision === revision) &&
      (!("selection" in data) || data.selection === selection)
    ) {
      if (data.type === "frame" && data.animated) {
        schedule();
      }
      receive(data);
    }
  });
  worker.addEventListener("error", (error) => {
    lifetime.dispose();
    if (phase !== "active") {
      return;
    }
    stop("failed");
    receive({ type: "error", message: error.message || "The render worker stopped." });
  });
  send({ type: "initialize", canvas: offscreen }, [offscreen]);
  const lifetime = owned.move();

  function cancelFrame() {
    if (scheduled !== undefined) {
      cancelAnimationFrame(scheduled);
      scheduled = undefined;
    }
  }

  function stop(next: "failed" | "disposed") {
    phase = next;
    cancelFrame();
    requested = undefined;
    previous = undefined;
  }

  // Input and playback share a frame. A queued edit always takes priority.
  function schedule() {
    scheduled ??= requestAnimationFrame(() => {
      scheduled = undefined;
      if (requested) {
        flush();
      } else {
        send({ type: "tick", revision });
      }
    });
  }

  function flush() {
    cancelFrame();
    if (!requested) {
      return;
    }
    const { session, hdr, visible, width, height, time } = requested;
    send({
      type: "update",
      revision,
      ...(previous?.view.scene !== session.view.scene ? { scene: session.view.scene } : {}),
      ...(previous?.view.appearance !== session.view.appearance
        ? { appearance: session.view.appearance }
        : {}),
      presentation: presentationOf(session.view),
      motion: session.motion,
      resolution: session.resolution,
      hdr,
      visible,
      width,
      height,
      ...(time === undefined ? {} : { time }),
    });
    previous = session;
    requested = undefined;
  }

  return {
    /** Flush pending intent, then inspect a normalized image point; the default is the center. */
    inspect(point: readonly [number, number] = [0.5, 0.5]) {
      if (phase === "active") {
        flush();
        send({ type: "inspect", revision, selection: ++selection, point });
      }
    },
    /** Discard late replies even when closing the inspector leaves the view unchanged. */
    cancelInspection() {
      selection++;
    },
    /**
     * Coalesce a session update while preserving a pending explicit epoch restore.
     *
     * @param width - Nonnegative integer content width in device pixels.
     * @param height - Nonnegative integer content height in device pixels.
     * @param time - Detector epoch in M. Omit to retain the worker clock.
     * @returns The new revision, or the unchanged revision after failure/disposal.
     */
    update(
      session: Session,
      hdr: boolean,
      visible: boolean,
      width: number,
      height: number,
      time?: number,
    ) {
      if (phase !== "active") {
        return revision;
      }
      revision++;
      const epoch = time ?? requested?.time;
      requested = {
        session,
        hdr,
        visible,
        width,
        height,
        ...(epoch === undefined ? {} : { time: epoch }),
      };
      if (!visible || width === 0 || height === 0) {
        flush();
      } else {
        schedule();
      }
      return revision;
    },
    /** Request a snapshot of the current completed revision; stale replies are ignored. */
    exportPhoto() {
      if (phase === "active") {
        send({ type: "export", revision });
      }
    },
    /**
     * Request device reinitialization while the worker is alive.
     *
     * @param time - Resume at the last epoch the UI received, in M.
     * @returns False after a worker crash, requiring a new canvas/client. True only
     * means the request was sent; it does not certify successful reinitialization.
     * A disposed client returns false and sends no request.
     */
    retry(time: number) {
      if (phase === "active") {
        send({ type: "retry", time });
      }
      return phase === "active";
    },
    /** Stop scheduling and let the worker release its resources before termination. */
    dispose() {
      if (phase === "disposed") {
        return;
      }
      const active = phase === "active";
      stop("disposed");
      if (active) {
        send({ type: "dispose" });
      } else {
        lifetime.dispose();
      }
    },
  };
}
