import { initialAppearance } from "./appearance.ts";
import type { SourceAppearance } from "./appearance.ts";
import type { viewChoices } from "./presentation.ts";
import type { Presentation } from "./presentation.ts";
import { initialScene } from "./scene.ts";
import type { Scene } from "./scene.ts";

/** Accepted view inputs for schema-1 serialization; restoring them pauses the source epoch. */
export interface SavedView extends Presentation {
  readonly scene: Scene;
  readonly appearance: SourceAppearance;
  readonly navigation: (typeof viewChoices.navigation)[number];
  readonly display: (typeof viewChoices.display)[number];
  /** Observer coordinate epoch in geometric time units; nonnegative and finite in f32. */
  readonly time: number;
}

/** Shared starting view for the session and curated presets. */
export const initialView: SavedView = {
  scene: initialScene,
  appearance: initialAppearance,
  exposureEV: 6,
  whiteBalance: 5500,
  bloom: 0.16,
  navigation: "orbit",
  display: "auto",
  diagnostic: "image",
  analyzer: null,
  time: 0,
};
