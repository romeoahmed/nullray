import { initialAppearance } from "./appearance.ts";
import type { SourceAppearance } from "./appearance.ts";
import { finite } from "./decode.ts";
import type { viewChoices } from "./presentation.ts";
import type { Presentation } from "./presentation.ts";
import { initialScene } from "./scene.ts";
import type { Scene } from "./scene.ts";

/** Restoring a schema-1 view pauses playback at the saved epoch. */
export interface SavedView extends Presentation {
  readonly scene: Scene;
  readonly appearance: SourceAppearance;
  readonly navigation: (typeof viewChoices.navigation)[number];
  readonly display: (typeof viewChoices.display)[number];
  /** Shutter midpoint in M before the observer time offset, nonnegative and finite in f32. */
  readonly time: number;
}

/** Observer clock accepted by both replay and manual time selection. */
export const validEpoch = (time: unknown): time is number =>
  finite(time) && time >= 0 && Number.isFinite(Math.fround(time));

/** Shared starting view for the session and curated presets. */
export const initialView: SavedView = {
  scene: initialScene,
  appearance: initialAppearance,
  exposureEV: 5.9,
  shutter: 0,
  whiteBalance: 9800,
  bloom: 0.15,
  navigation: "orbit",
  display: "auto",
  diagnostic: "image",
  analyzer: null,
  time: 258,
};
