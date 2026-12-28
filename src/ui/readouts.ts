import { stationaryLimits } from "../physics/geometry.ts";
import type { Horizons, Spacetime } from "../physics/geometry.ts";
import type { CompletedFrame } from "../runtime/protocol.ts";
import { isPolarimetric } from "../scene/presentation.ts";
import type { Scene } from "../scene/scene.ts";
import type { Motion } from "../scene/session.ts";
import type { SavedView } from "../scene/view.ts";
import { element } from "./elements.ts";
import { decimal } from "./quantity.ts";

export function geometryLabel({ spin, charge }: Spacetime) {
  const metric =
    charge === 0
      ? spin === 0
        ? "Schwarzschild"
        : "Kerr"
      : spin === 0
        ? "Reissner–Nordström"
        : "Kerr–Newman";
  return `${metric} · a ${decimal(spin)} · q ${decimal(charge)}`;
}

/** Report only the current revision. A previous image can remain on screen during an edit. */
export function observationLabel(
  phase: "starting" | "ready" | "failed",
  motion: Motion,
  frame: CompletedFrame | undefined,
) {
  if (phase === "failed") {
    return "Stopped";
  }
  if (!frame) {
    return phase === "starting" ? "Starting" : "Updating…";
  }
  const { samples, targetSamples } = frame;
  switch (motion) {
    case "playing":
      return frame.animated ? "Live" : "Static view";
    case "refining":
      return frame.coverage ? "Photo ready" : "Photographing";
    case "paused":
      if (samples < targetSamples) {
        return `Settling · ${samples} / ${targetSamples}`;
      }
      return samples === 1 ? "Paused" : "Paused · settled";
  }
}

const diagnosticDescriptions = {
  shadow:
    "White reaches the sky. Black reaches the horizon. The cyan curve predicts the capture boundary.",
  vacuum: "Sky only. No disk, jet or plasma.",
  frequency: "Red below 1×, blue above 1×. Gray has no measured frequency.",
  order: "Gray marks source exclusion without a final count.",
  polarization: "Degree of linear polarization after averaging Stokes intensities.",
  angle: "From screen up toward the right, modulo 180°. Brightness tracks polarized fraction.",
  domain: "Brighter sky colors mark disk surfaces.",
  image: "",
} satisfies Record<SavedView["diagnostic"], string>;

const scales = {
  frequency: ["¼×", "1×", "4×"],
  order: ["0", "1", "2", "3", "4", "5+"],
  angle: ["0°", "60°", "120°", "180°"],
  polarization: ["0%", "50%", "100%"],
};

// The angle palette in polarimeter.wgsl follows twice the position angle.
// Over a phase interval h each linear channel has interpolation error ≤ h²/16.
// At 144 intervals this costs < 0.4 of an 8-bit code even on the sRGB toe.
const angleColors = Array.from({ length: 145 }, (_, i) => {
  const phase = (i * Math.PI) / 72;
  const channel = (offset: number) => (0.5 + 0.5 * Math.cos(phase + offset)).toFixed(6);
  const thirdTurn = (2 * Math.PI) / 3;
  return `color(srgb-linear ${channel(0)} ${channel(-thirdTurn)} ${channel(thirdTurn)})`;
}).join(", ");

function observationName({ scene, diagnostic }: SavedView): string {
  if (diagnostic === "shadow") {
    return "Capture boundary";
  }
  if (diagnostic === "vacuum") {
    return "Vacuum reference";
  }
  switch (scene.prepared.block.kind) {
    case "black-hole":
    case "interior":
      return "Black-hole interior";
    case "white-hole":
      return "White-hole region";
    case "naked":
      return "Horizonless geometry";
    case "exterior":
    case "disconnected":
      if (scene.plasma) {
        return "Refractive field";
      }
      if (scene.jet) {
        return "Disk & polar outflow";
      }
      switch (scene.disk.model) {
        case "steady":
          return "Steady thin disk";
        case "prescribed":
          return "Thermal disk";
        case "plunge":
          return "Plunging disk";
        case "flare":
          return "Light echo";
      }
  }
}

function describeHorizons(structure: Horizons): string {
  switch (structure.kind) {
    case "pair":
      return `Horizons r− = ${decimal(structure.inner, 8)} M, r+ = ${decimal(structure.outer, 8)} M`;
    case "extremal":
      return "Extremal horizon r = 1 M";
    case "single":
      return "Horizon r = 2 M";
    case "none":
      return "Naked singularity · no horizons";
  }
}

/** Describe the disk boundary without assigning matter to a horizon generator. */
export function diskLimitText({ prepared, space }: Scene): string {
  if (prepared.isco !== null) {
    return `ISCO at ${decimal(prepared.isco)} M.`;
  }
  return space.roots.kind === "extremal"
    ? "The ISCO limit is on the horizon. Fix the inner edge outside 1 M."
    : "Use a fixed inner edge in horizonless geometry.";
}

/**
 * Bind view descriptions independently of per-frame progress telemetry.
 *
 * @returns A synchronizer that compares view identity/HDR state and updates the
 * borrowed DOM. Per-frame progress does not rebuild diagnostic legends.
 */
export function bindReadouts(root: HTMLElement): (view: SavedView, hdr: boolean) => void {
  const text = (id: string) => element(root, `#${id}`, HTMLElement);
  const displayStatus = text("display-status");
  const navigationHint = text("navigation-hint");
  const diagnosticStatus = text("diagnostic-status");
  const legend = element(root, "#legend", HTMLDetailsElement);
  // Set only the initial state. Preserve the reader's choice across views.
  legend.open = matchMedia("(width >= 64rem) and (height >= 40rem)").matches;
  const scale = text("legend-scale");
  const hint = text("spacetime-hint");
  let previous: SavedView | undefined;
  let previousHDR: boolean | undefined;
  return (view, hdr) => {
    if (previous === view && previousHDR === hdr) {
      return;
    }
    previous = view;
    previousHDR = hdr;
    displayStatus.textContent = hdr ? "HDR · extended highlights" : "SDR · standard highlights";
    navigationHint.textContent =
      view.navigation === "free"
        ? "Drag to look · WASD to move · Q/E down/up · R to reset"
        : "Drag to orbit · Scroll or pinch to approach · Arrow keys to turn";
    const { space, prepared } = view.scene;
    text("observation-name").textContent = observationName(view);
    const { inclination } = prepared.geometry.point;
    const limits = stationaryLimits(space, inclination);
    const stationary = limits && [...new Set(limits.filter((r) => r !== 0))];
    const horizonText = describeHorizons(space.roots);
    const observer = `Observer θ = ${decimal((inclination * 180) / Math.PI, 6)}°`;
    const surfaces = !stationary
      ? "No stationary limit at this angle."
      : space.spin === 0
        ? "Stationary limits coincide with horizons."
        : `Stationary ${stationary.length === 1 ? "limit" : "limits"} at ${stationary.map((r) => decimal(r, 9)).join(", ")} M.`;
    text("topology-status").textContent = `${horizonText}. ${observer}. ${surfaces}`;
    hint.textContent = `${horizonText}. ${diskLimitText(view.scene)}`;
    const viewName = view.diagnostic;
    if (viewName === legend.dataset.view) {
      return;
    }
    scale.style.setProperty("--scale-colors", viewName === "angle" ? angleColors : "");
    legend.hidden = viewName === "image";
    legend.dataset.view = viewName;
    diagnosticStatus.textContent = diagnosticDescriptions[viewName];
    const ticks =
      viewName === "frequency" || isPolarimetric(viewName) || viewName === "order"
        ? scales[viewName]
        : [];
    scale.hidden = ticks.length === 0;
    scale.replaceChildren(
      ...ticks.map((label) => {
        const node = document.createElement("span");
        node.textContent = label;
        return node;
      }),
    );
  };
}
