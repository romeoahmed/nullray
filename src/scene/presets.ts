import { createAppearance } from "./appearance.ts";
import type { SourceAppearance } from "./appearance.ts";
import { initialCamera, turnCamera } from "./camera.ts";
import { initialJet } from "./jet.ts";
import { initialPlasma } from "./plasma.ts";
import { createScene, initialScene } from "./scene.ts";
import type { SceneInput } from "./scene.ts";
import type { SavedView } from "./view.ts";
import { initialView } from "./view.ts";

interface Preset {
  readonly name: string;
  readonly description: string;
  readonly view: SavedView;
}

/** Build curated views through the same coupled scene validation as interactive controls. */
function preset(
  name: string,
  description: string,
  input: SceneInput,
  appearance: Partial<SourceAppearance> = {},
  display: Partial<Pick<SavedView, "exposureEV" | "whiteBalance" | "bloom" | "diagnostic">> = {},
): Preset {
  const scene = createScene(input);
  if (!scene.ok) {
    throw new Error(`${name}: ${scene.error}`);
  }
  const light = createAppearance({ ...initialView.appearance, ...appearance });
  if (!light.ok) {
    throw new Error(`${name}: ${light.error}`);
  }
  return {
    name,
    description,
    view: { ...initialView, ...display, scene: scene.value, appearance: light.value },
  };
}

/** Stable keys identify observations independently of their display titles. */
export const presets = {
  classic: {
    name: "Classic disk",
    description: "Light from the far side arcs over the disk",
    view: initialView,
  },
  blue: preset(
    "Blue accretion flow",
    "A hotter disk with luminous polar jets",
    {
      ...initialScene,
      space: { spin: 0.7, charge: 0 },
      disk: { inner: 4, outer: 30, accretionRate: null },
      jet: { ...initialJet, outer: 70, gammaMin: 1600, density: 8e3, openingAngle: 0.1 },
      observer: { ...initialScene.observer, radius: 65, inclination: 1.08, fieldOfView: 0.85 },
      camera: { forward: [-1, 0, 0], up: [0, -Math.cos(-0.45), Math.sin(-0.45)] },
    },
    { diskTemperature: 10500, diskThickness: 0.035, diskOpticalDepth: 0.18, skyBrightness: 0.7 },
    { exposureEV: -0.4, whiteBalance: 3500, bloom: 0.12 },
  ),
  jets: preset(
    "Relativistic jets",
    "Compare the approaching and receding jets",
    {
      ...initialScene,
      jet: { ...initialJet, density: 1e4 },
      observer: { ...initialScene.observer, radius: 50, inclination: 0.89, fieldOfView: 0.96 },
    },
    { diskTemperature: 4000, skyBrightness: 0.08 },
    { exposureEV: 1.8, bloom: 0.11 },
  ),
  interior: preset(
    "Between horizons",
    "Two skies separated by a dark band",
    {
      ...initialScene,
      space: { spin: 0.7, charge: 0.2 },
      observer: {
        ...initialScene.observer,
        radius: 1,
        inclination: 1.22,
        fieldOfView: 1.86,
        motion: { kind: "regular" },
      },
      camera: turnCamera(initialCamera, -1.24, -0.22),
    },
    { otherUniverses: 0.4, diskTemperature: 3200, skyBrightness: 0.006 },
    { exposureEV: 2.5, bloom: 0.06 },
  ),
  naked: preset("Naked singularity", "A rotating spacetime without a horizon", {
    space: { spin: 1.2, charge: 0.3 },
    observer: { ...initialScene.observer, radius: 8, motion: { kind: "regular" } },
  }),
  refraction: preset(
    "Thermal refraction",
    "Radio waves bend in heated plasma",
    {
      ...initialScene,
      observer: { ...initialScene.observer, inclination: 1.3, fieldOfView: 0.37 },
      plasma: { ...initialPlasma, heating: 6, density: 3e12, frequencyGHz: 20 },
    },
    {},
    { exposureEV: 0.5, bloom: 0.05 },
  ),
  steady: preset(
    "Steady disk",
    "A smooth disk with its inner edge at the ISCO",
    {
      ...initialScene,
      space: { spin: 0.5, charge: 0.25 },
      observer: { ...initialScene.observer, inclination: 1.48, fieldOfView: 0.56 },
      massSolar: 1e10,
      disk: { inner: "isco", outer: 24, accretionRate: 1e22 },
    },
    { skyBrightness: 0.3 },
    { exposureEV: -0.8, whiteBalance: 5500, bloom: 0.06 },
  ),
  shadow: preset(
    "Capture boundary",
    "Compare the capture mask with the critical curve",
    {
      space: { spin: 0.87, charge: 0.4 },
      observer: {
        ...initialScene.observer,
        inclination: 1.24,
        fieldOfView: 0.28,
        motion: { kind: "static" },
      },
      camera: { forward: [-1, 0, 0], up: [0, -1, 0] },
    },
    {},
    { diagnostic: "shadow" },
  ),
} as const;

/**
 * Compose a newly chosen preset in narrow viewports. Widen only its vertical
 * field to keep the central 3:2 frame visible. Resize and replay never call this.
 */
export function framePreset(view: SavedView, width: number, height: number): SavedView {
  if (width === 0 || width >= 1.5 * height) {
    return view;
  }
  const { scene } = view;
  const fieldOfView =
    2 * Math.atan((Math.tan(scene.observer.fieldOfView / 2) * 1.5 * height) / width);
  const framed = createScene({ ...scene, observer: { ...scene.observer, fieldOfView } }, scene);
  if (!framed.ok) {
    throw new Error(framed.error);
  }
  return { ...view, scene: framed.value };
}
