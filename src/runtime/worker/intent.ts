import type { SamplingMode } from "../../gpu/imaging/sampling.ts";
import type { SourceAppearance } from "../../scene/appearance.ts";
import { hasDiskStructure } from "../../scene/disk.ts";
import { isPhotographic, isPolarimetric, isReference } from "../../scene/presentation.ts";
import type { Presentation } from "../../scene/presentation.ts";
import type { Scene } from "../../scene/scene.ts";
import type { Motion } from "../../scene/session.ts";
import type { RenderRequest } from "../protocol.ts";

type Update = Extract<RenderRequest, { type: "update" }>;

/** A complete snapshot. A worker borrows validated data until the client replaces it. */
export type RenderIntent = Update & {
  readonly scene: Scene;
  readonly appearance: SourceAppearance;
  readonly sampling: SamplingMode;
  readonly animated: boolean;
};

/** Categorical diagnostics use a center ray. Polarimetry integrates Stokes vectors before measurement. */
function samplingMode(motion: Motion, view: Presentation["diagnostic"]): SamplingMode {
  if (motion === "refining") {
    return "photograph";
  }
  const integrates = isPhotographic(view) || isPolarimetric(view);
  return motion === "paused" && integrates ? "settle" : "live";
}

/**
 * Merge a coalesced update. The first message supplies both prepared records.
 * A stationary sky or steady disk needs no animation callback between edits.
 */
export function renderIntent(previous: RenderIntent | undefined, update: Update): RenderIntent {
  const scene = update.scene ?? previous?.scene;
  const appearance = update.appearance ?? previous?.appearance;
  if (!scene || !appearance) {
    throw new Error("Missing initial render inputs.");
  }
  // A collapsed canvas suspends playback just like a hidden document.
  const visible = update.visible && update.width > 0 && update.height > 0;
  const view = update.presentation.diagnostic;
  // Scalar maps use surface kinematics only. Evolving volumes can still
  // change which contribution dominates or where the ray terminates.
  const { model } = scene.disk;
  const stokes = view === "image" || isPolarimetric(view);
  const volume = model === "prescribed" && appearance.diskThickness > 0;
  const evolvingDisk =
    model === "flare" || (hasDiskStructure(model) && appearance.diskStructure > 0);
  const animated =
    update.motion === "playing" &&
    !isReference(view) &&
    ((evolvingDisk && (stokes || volume)) ||
      (scene.jet !== null && (stokes || view === "frequency")) ||
      (scene.plasma?.heating ?? 0) > 0);
  return {
    ...update,
    visible,
    scene,
    appearance,
    animated,
    sampling: samplingMode(update.motion, view),
  };
}
