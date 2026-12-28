import { createRenderClient } from "../runtime/client.ts";
import type { CompletedFrame, RenderEvent } from "../runtime/protocol.ts";
import { isPhotographic, isReference } from "../scene/presentation.ts";
import { framePreset } from "../scene/presets.ts";
import { initialSession, transition } from "../scene/session.ts";
import type { Action, Session } from "../scene/session.ts";
import { encodeView } from "../scene/view-codec.ts";
import type { SavedView } from "../scene/view.ts";
import { bindAudio } from "./audio.ts";
import { watchClose } from "./close-request.ts";
import { bindComparison } from "./comparison.ts";
import { bindControls } from "./controls.ts";
import { bindCriticalCurve } from "./critical-curve.ts";
import { element } from "./elements.ts";
import { mountIcons } from "./icons.ts";
import { bindInspector } from "./inspector.ts";
import { bindLibrary } from "./library.ts";
import { bindNavigation } from "./navigation.ts";
import { bindPhotograph } from "./photograph.ts";
import { bindQuantity } from "./quantity.ts";
import { bindReadouts, geometryLabel, observationLabel } from "./readouts.ts";

/** Hide the interface while preserving one keyboard and pointer route back. */
function bindFocusView(root: HTMLElement, canvas: HTMLCanvasElement, signal: AbortSignal) {
  const button = element(root, "#focus-view", HTMLButtonElement);
  const closeRequests = watchClose(signal, () => {
    set(false);
    canvas.focus({ preventScroll: true });
  });
  function set(enabled: boolean) {
    closeRequests(enabled);
    for (const panel of root.querySelectorAll<HTMLElement>("[popover]:popover-open")) {
      panel.hidePopover();
    }
    root.classList.toggle("image-only", enabled);
    button.ariaLabel = enabled ? "Show controls" : "Hide controls";
    button.title = enabled ? "Show controls · H" : "Image only · H";
  }
  const toggle = () => {
    set(!root.classList.contains("image-only"));
    canvas.focus({ preventScroll: true });
  };
  button.addEventListener("click", toggle, { signal });
  signal.addEventListener("abort", () => set(false), { once: true });
  return button;
}

/**
 * Mount the observatory and a worker-backed canvas with one cleanup owner.
 *
 * @param restored - Accepted session for hot remount. Otherwise read the URL.
 * @returns Cleanup that stops input, disposes the worker and returns the session
 * with the last observed epoch. Canvas transfer is permanent across remounts.
 */
export function mountApp(root: HTMLElement, restored?: Session): () => Session {
  using owned = new DisposableStack();
  const subscriptions = new AbortController();
  const { signal } = subscriptions;
  owned.defer(() => subscriptions.abort());
  mountIcons(root);
  const button = (id: string) => element(root, `#${id}`, HTMLButtonElement);
  const text = (id: string) => element(root, `#${id}`, HTMLElement);
  const original = element(root, "canvas", HTMLCanvasElement);
  const canvas = original.cloneNode(false);
  if (!(canvas instanceof HTMLCanvasElement)) {
    throw new Error("Missing canvas.");
  }
  original.replaceWith(canvas);
  const status = text("status"),
    observation = text("observation-state");
  const feedback = text("feedback"),
    detail = text("render-detail"),
    raster = text("raster-size");
  const motion = button("toggle-motion"),
    motionLabel = text("motion-label");
  const photo = button("photograph"),
    retry = button("retry");
  const inspect = button("inspect-ray"),
    compare = button("compare");
  const highRange = matchMedia("(dynamic-range: high)");
  let session: Session = restored ?? {
    ...initialSession,
    view: framePreset(initialSession.view, canvas.clientWidth, canvas.clientHeight),
    motion: matchMedia("(prefers-reduced-motion: reduce)").matches ? "paused" : "playing",
  };
  const devicePixels = "devicePixelContentBoxSize" in ResizeObserverEntry.prototype;
  if (!devicePixels || !canvas.transferControlToOffscreen) {
    const notice = document.createElement("p");
    notice.role = "alert";
    notice.className = "unavailable";
    notice.textContent = !devicePixels
      ? "This browser cannot report the canvas size in device pixels. Open Nullray in a browser with device-pixel ResizeObserver support."
      : "This browser cannot transfer the canvas to the renderer. Open Nullray in a browser with OffscreenCanvas support.";
    root.hidden = true;
    root.after(notice);
    return () => {
      root.hidden = false;
      notice.remove();
      return session;
    };
  }

  let revision = 0;
  let completed: CompletedFrame | undefined;
  let phase: "starting" | "ready" | "failed" = "starting";
  let width = 0,
    height = 0;
  const hdr = () =>
    session.view.display === "hdr" || (session.view.display === "auto" && highRange.matches);
  const visibleEpoch = () => completed?.time ?? session.view.time;
  const snapshot = (): SavedView => ({ ...session.view, time: visibleEpoch() });
  const focusView = bindFocusView(root, canvas, signal);
  const clock = text("echo-clock");
  const epochInput = element(clock, 'input[type="number"]', HTMLInputElement);
  const setEpoch = bindQuantity(
    root,
    "epoch",
    (value) => {
      // Back can hide the clock before the old field loses focus.
      if (!clock.hidden) {
        dispatch({ type: "epoch", value });
      }
    },
    signal,
  );
  const syncReadouts = bindReadouts(root);
  const syncCurve = bindCriticalCurve(root);
  const syncControls = bindControls(root, () => session, dispatch, signal);
  owned.defer(bindAudio(root));
  const client = owned.adopt(createRenderClient(canvas, receive), (value) => value.dispose());
  const inspector = bindInspector(
    root,
    canvas,
    () => {
      if (session.motion === "playing") {
        dispatch({ type: "toggle-motion" });
      }
    },
    client,
    signal,
  );
  const comparison = bindComparison(
    root,
    snapshot,
    (value) => dispatch({ type: "restore", value }),
    signal,
  );
  const library = bindLibrary(
    root,
    snapshot,
    (value) => {
      comparison.close();
      dispatch({ type: "restore", value });
      text("views-panel").hidePopover();
      canvas.focus({ preventScroll: true });
    },
    signal,
  );
  const photograph = bindPhotograph(root, () => client.exportPhoto(), library.open, signal);
  const closePhoto = () => {
    dispatch({ type: "close-photo" });
    photo.focus({ preventScroll: true });
  };
  const photoRequests = watchClose(signal, closePhoto);
  owned.defer(() => {
    for (const dialog of root.querySelectorAll("dialog[open]")) {
      if (dialog instanceof HTMLDialogElement) {
        dialog.close();
      }
    }
    inspector.close();
  });

  // Only explicit time changes may replace a number that is still being edited.
  function syncEpoch(time?: number) {
    if (!clock.hidden && (time !== undefined || document.activeElement !== epochInput)) {
      setEpoch(time ?? visibleEpoch());
    }
  }

  function syncStatus(time?: number) {
    const frame = completed?.revision === revision ? completed : undefined;
    const { view } = session;
    const playing = session.motion === "playing";
    const done = frame !== undefined && frame.samples === frame.targetSamples;
    motionLabel.textContent = playing ? "Pause" : "Play";
    motion.classList.toggle("playing", playing);
    const failed = phase === "failed";
    inspect.disabled = compare.disabled = focusView.disabled = failed;
    photo.disabled = failed || !isPhotographic(view.diagnostic);
    const photographing = session.motion === "refining" && !failed;
    clock.hidden =
      view.scene.disk.model !== "flare" || isReference(view.diagnostic) || photographing || failed;
    syncEpoch(time);
    photo.ariaExpanded = String(photographing);
    photoRequests(photographing);
    observation.textContent = observationLabel(phase, session.motion, frame);
    observation.ariaBusy = String(!failed && !done);
    if (frame) {
      const summary = geometryLabel(view.scene.space);
      if (status.textContent !== summary) {
        status.textContent = summary;
      }
      const pixels = `${frame.width.toLocaleString("en")} × ${frame.height.toLocaleString("en")}`;
      detail.textContent = `${pixels} · ${hdr() ? "HDR" : "SDR"}`;
      raster.textContent = `Rendering ${pixels} pixels. Native ${width} × ${height}.`;
    }
    photograph.update(session, frame, width, height, failed);
    comparison.update(done);
    syncCurve(view, frame);
    syncReadouts(view, hdr());
  }

  function receive(event: RenderEvent) {
    switch (event.type) {
      case "progress":
        photograph.progress(event.fraction);
        return;
      case "ray-path":
      case "inspect-error":
        inspector.receive(event, session.view.scene);
        return;
      case "device": {
        const { adapter, maxDimension } = event.profile;
        const name =
          adapter.description ||
          [adapter.vendor, adapter.architecture].filter(Boolean).join(" ") ||
          "WebGPU";
        text("device-info").textContent = `${name} · Device limit ${maxDimension} pixels per edge.`;
        return;
      }
      case "starting":
        text("device-info").textContent = "";
        raster.textContent = "";
        phase = "starting";
        completed = undefined;
        retry.hidden = true;
        status.textContent = "Starting…";
        detail.textContent = "";
        break;
      case "frame":
        // A playback tick with an unchanged raster needs no status announcement.
        if (
          session.motion === "playing" &&
          completed?.revision === event.revision &&
          completed.width === event.width &&
          completed.height === event.height
        ) {
          completed = event;
          syncEpoch();
          return;
        }
        phase = "ready";
        completed = event;
        retry.hidden = true;
        break;
      case "error":
        phase = "failed";
        if (root.classList.contains("image-only")) {
          focusView.click();
        }
        comparison.close();
        // Keep the last visible epoch available to Share and worker recovery.
        session = { ...session, view: snapshot() };
        completed = undefined;
        inspector.close();
        retry.hidden = false;
        status.textContent = event.message;
        raster.textContent = "";
        detail.textContent = "";
        break;
      case "exported":
      case "export-error":
        photograph.receive(event);
        return;
      case "disposed":
        return;
    }
    syncStatus();
  }

  function update(time?: number) {
    revision = client.update(session, hdr(), !document.hidden, width, height, time);
    inspector.refresh();
    syncStatus(time);
  }

  function dispatch(action: Action) {
    const next = transition(session, action);
    feedback.textContent = next.ok ? "" : next.error;
    if (next.ok) {
      // Freeze the last image the UI actually received, even with a newer live
      // submission in flight. A restore explicitly supplies its own clock.
      const epoch =
        action.type === "restore" || action.type === "epoch"
          ? next.value.view.time
          : session.motion === "playing" && next.value.motion !== "playing"
            ? visibleEpoch()
            : undefined;
      session = next.value;
      if (epoch !== undefined) {
        session = { ...session, view: { ...session.view, time: epoch } };
        completed = undefined;
      }
      if (session.motion === "playing" || action.type === "restore") {
        inspector.close();
      }
      update(epoch);
    } else if (action.type === "epoch") {
      setEpoch(visibleEpoch());
    }
    syncControls();
  }

  bindNavigation(
    canvas,
    () => session.view.scene,
    (value) => dispatch({ type: "scene", value }),
    () => session.view.navigation,
    () => dispatch({ type: "reset-camera" }),
    signal,
  );
  for (const [id, type] of [
    ["toggle-motion", "toggle-motion"],
    ["reset-view", "reset-camera"],
  ] as const) {
    button(id).addEventListener("click", () => dispatch({ type }), { signal });
  }
  photo.addEventListener(
    "click",
    () => dispatch({ type: session.motion === "refining" ? "close-photo" : "refine" }),
    { signal },
  );
  button("close-photo").addEventListener("click", closePhoto, { signal });
  canvas.addEventListener(
    "keydown",
    (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) {
        return;
      }
      if (event.key.toLowerCase() === "h") {
        event.preventDefault();
        focusView.click();
      }
      if (event.code === "Space") {
        event.preventDefault();
        dispatch({ type: "toggle-motion" });
      }
    },
    { signal },
  );
  retry.addEventListener(
    "click",
    () => {
      if (!client.retry(session.view.time)) {
        history.replaceState(null, "", encodeView(session.view));
        location.reload();
      }
    },
    { signal },
  );
  const settings = text("controls");
  const settingsFeedback = text("settings-feedback"),
    home = text("feedback-home");
  for (const panel of root.querySelectorAll("[popover=auto],dialog")) {
    panel.addEventListener(
      "beforetoggle",
      (event) => {
        if (event instanceof ToggleEvent && event.newState === "open") {
          inspector.close();
        }
      },
      { signal },
    );
  }
  // Auto popovers stay open on Tab. Reveal the next control without
  // interfering with native light dismissal or clicks on the invoker.
  root.addEventListener(
    "focusin",
    (event) => {
      const target = event.target;
      if (target instanceof Element && target.matches(":focus-visible")) {
        const panel = root.querySelector<HTMLElement>("[popover=auto]:popover-open");
        if (panel && !panel.contains(target)) {
          panel.hidePopover();
        }
      }
    },
    { signal },
  );
  settings.addEventListener(
    "toggle",
    (event) => {
      (event.newState === "open" ? settingsFeedback : home).append(feedback);
    },
    { signal },
  );
  highRange.addEventListener("change", () => update(), { signal });
  document.addEventListener("visibilitychange", () => update(), { signal });
  const resize = new ResizeObserver(([entry]) => {
    const box = entry?.devicePixelContentBoxSize[0];
    if (box && (width !== box.inlineSize || height !== box.blockSize)) {
      width = box.inlineSize;
      height = box.blockSize;
      update();
    }
  });
  owned.defer(() => resize.disconnect());
  resize.observe(canvas, { box: "device-pixel-content-box" });
  syncControls();
  if (!restored && location.hash) {
    library.fromURL();
  }
  update(session.view.time);
  const lifetime = owned.move();
  return () => {
    comparison.close();
    const saved = { ...session, view: snapshot() };
    lifetime.dispose();
    return saved;
  };
}
