import { createAppearance } from "./appearance.ts";
import { initialCamera } from "./camera.ts";
import { mapResult } from "./decode.ts";
import type { Result } from "./decode.ts";
import {
  diagnosticError,
  analyzerValue,
  displayControls,
  displayValue,
  isPhotographic,
} from "./presentation.ts";
import { createScene, initialScene } from "./scene.ts";
import type { SceneInput } from "./scene.ts";
import type { SavedView } from "./view.ts";
import { initialView, validEpoch } from "./view.ts";

/** Photographic refinement freezes the shutter midpoint. */
export type Motion = "playing" | "paused" | "refining";

/** Explicit linear raster scale in (0, 1], or adaptive playback with native paused detail. */
export type Resolution = number | "auto";

/** Readonly user intent; prepared scene buffers may be shared. Live epoch/progress belong to the worker. */
export interface Session {
  readonly view: SavedView;
  readonly motion: Motion;
  readonly resolution: Resolution;
}

export const initialSession: Session = {
  view: initialView,
  motion: "playing",
  resolution: 1,
};

/** Typed adapter intent. Restored views must already have passed decodeView or scene construction. */
export type Action =
  | { readonly type: "scene"; readonly value: SceneInput }
  | { readonly type: "analyzer"; readonly value: number | null }
  | { readonly type: "appearance"; readonly value: unknown }
  | { readonly type: keyof typeof displayControls; readonly value: number }
  | { readonly type: "resolution"; readonly value: Resolution }
  | { readonly type: "display"; readonly value: SavedView["display"] }
  | { readonly type: "diagnostic"; readonly value: SavedView["diagnostic"] }
  | { readonly type: "navigation"; readonly value: SavedView["navigation"] }
  | { readonly type: "epoch"; readonly value: number }
  | { readonly type: "restore"; readonly value: SavedView }
  | { readonly type: "toggle-motion" | "refine" | "reset-camera" | "close-photo" };

/**
 * Apply one typed action as an atomic session replacement.
 *
 * @remarks
 * Restored views and enum choices must already be decoded. Physical updates
 * use coupled scene validation. Detector edits preserve scene preparation. The input session is never mutated.
 *
 * @returns The accepted session, or a domain error with no partial state change.
 */
export function transition(state: Session, action: Action): Result<Session> {
  const { view } = state;
  const replaceView = (patch: Partial<SavedView>): Session => ({
    ...state,
    view: { ...view, ...patch },
  });
  function applyScene(
    result: Result<SavedView["scene"]>,
    navigation = view.navigation,
  ): Result<Session> {
    if (!result.ok) {
      return result;
    }
    const scene = result.value;
    const error = diagnosticError(scene, view.diagnostic);
    if (error) {
      return { ok: false, error };
    }
    return { ok: true, value: replaceView({ scene, navigation }) };
  }
  switch (action.type) {
    case "scene": {
      return applyScene(createScene(action.value, view.scene));
    }
    case "analyzer": {
      const { value } = action;
      if (!analyzerValue(value)) {
        return { ok: false, error: "Analyzer angle must lie between 0 and 180 degrees." };
      }
      return { ok: true, value: replaceView({ analyzer: value }) };
    }
    case "appearance": {
      return mapResult(createAppearance(action.value), (appearance) => replaceView({ appearance }));
    }
    case "resolution": {
      const { value } = action;
      if (value !== "auto" && (!Number.isFinite(value) || value <= 0 || value > 1)) {
        return {
          ok: false,
          error: "Resolution must be Auto or a scale greater than zero and at most one.",
        };
      }
      return { ok: true, value: { ...state, resolution: value } };
    }
    case "shutter":
    case "exposure":
    case "white-balance":
    case "bloom": {
      const { value } = action;
      if (!displayValue(action.type, value)) {
        return { ok: false, error: "This control value is outside its range." };
      }
      return { ok: true, value: replaceView({ [displayControls[action.type].field]: value }) };
    }
    case "display":
      return { ok: true, value: replaceView({ display: action.value }) };
    case "diagnostic": {
      const error = diagnosticError(view.scene, action.value);
      if (error) {
        return { ok: false, error };
      }
      return {
        ok: true,
        value: {
          ...state,
          motion: state.motion === "refining" ? "paused" : state.motion,
          view: { ...view, diagnostic: action.value },
        },
      };
    }
    case "navigation": {
      const scene =
        action.value === "orbit"
          ? createScene({ ...view.scene, camera: initialCamera }, view.scene)
          : { ok: true as const, value: view.scene };
      return applyScene(scene, action.value);
    }
    case "epoch":
      return validEpoch(action.value)
        ? { ok: true, value: { ...replaceView({ time: action.value }), motion: "paused" } }
        : { ok: false, error: "The observer epoch must be finite and nonnegative." };
    case "restore":
      return { ok: true, value: { ...state, view: action.value, motion: "paused" } };
    case "toggle-motion":
      return {
        ok: true,
        value: { ...state, motion: state.motion === "playing" ? "paused" : "playing" },
      };
    case "close-photo":
      return { ok: true, value: { ...state, motion: "paused" } };
    case "refine":
      return isPhotographic(view.diagnostic)
        ? { ok: true, value: { ...state, motion: "refining" } }
        : { ok: false, error: "Choose Image or Vacuum sky to take a photograph." };
    case "reset-camera": {
      const scene = createScene(
        { ...view.scene, observer: initialScene.observer, camera: initialCamera },
        view.scene,
      );
      return applyScene(scene, "orbit");
    }
  }
}
