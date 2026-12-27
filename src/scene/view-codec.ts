import { createAppearance } from "./appearance.ts";
import { finite, oneOf, record } from "./decode.ts";
import {
  diagnosticError,
  analyzerValue,
  displayValue,
  presentationOf,
  viewChoices,
} from "./presentation.ts";
import { createScene, sceneInput } from "./scene.ts";
import type { SavedView } from "./view.ts";

/** Canonical schema-1 data for links, local bookmarks, photographs and measurements. */
export function viewInput(view: SavedView) {
  return {
    version: 1,
    ...sceneInput(view.scene),
    appearance: view.appearance,
    navigation: view.navigation,
    display: view.display,
    time: view.time,
    ...presentationOf(view),
  } as const;
}

/** A complete view or a decoding error. Only a URL can omit the view altogether. */
type ViewResult =
  | { readonly kind: "invalid"; readonly error: string }
  | { readonly kind: "view"; readonly value: SavedView };

/**
 * Serialize an accepted view as a schema-1 URL fragment.
 *
 * @remarks
 * Includes physical inputs, camera, appearance, detector/display choices, and
 * epoch. Omits derived preparation, resolution, playback, and sample history.
 * This encoder trusts the accepted value; decoding performs the size/domain checks.
 */
export function encodeView(view: SavedView): string {
  return `#view=${encodeURIComponent(JSON.stringify(viewInput(view)))}`;
}

/** Domain failures never yield partial snapshots. */
const invalid = {
  kind: "invalid",
  error: "This view is invalid or uses an unsupported version.",
} as const;

/**
 * Decode a bounded URL fragment and validate the entire view before applying it.
 *
 * @returns `empty` for no fragment, `invalid` for malformed/unsupported data,
 * or a prepared view. Parse and domain failures never yield a partial snapshot.
 */
export function decodeView(fragment: string): ViewResult | { readonly kind: "empty" } {
  if (!fragment || fragment === "#") {
    return { kind: "empty" };
  }
  if (!fragment.startsWith("#view=") || fragment.length > 4096) {
    return invalid;
  }
  let data: unknown;
  try {
    data = JSON.parse(decodeURIComponent(fragment.slice(6)));
  } catch {
    return invalid;
  }
  return decodeViewInput(data);
}

/** Validate one external schema-1 record, including the coupled scene and detector mode. */
export function decodeViewInput(data: unknown): ViewResult {
  if (
    !record(data) ||
    data.version !== 1 ||
    !record(data.space) ||
    !record(data.observer) ||
    !record(data.disk)
  ) {
    return invalid;
  }
  const { spin, charge } = data.space;
  const { radius, inclination, azimuth, fieldOfView, chart, motion } = data.observer;
  const { inner, outer, accretionRate } = data.disk;
  const { camera, massSolar, jet, plasma } = data;
  const { exposureEV, whiteBalance, display, time, diagnostic, bloom, navigation, analyzer } = data;
  if (
    // Schema 1 stores every field; scene construction would otherwise default a missing one.
    [chart, motion, camera, jet, plasma].includes(undefined) ||
    !finite(spin) ||
    !finite(charge) ||
    !finite(radius) ||
    !finite(inclination) ||
    !finite(azimuth) ||
    !finite(fieldOfView) ||
    !finite(massSolar) ||
    (accretionRate !== null && !finite(accretionRate)) ||
    (inner !== "isco" && !finite(inner)) ||
    !finite(outer) ||
    !oneOf(navigation, viewChoices.navigation) ||
    !displayValue("bloom", bloom) ||
    !analyzerValue(analyzer) ||
    !displayValue("exposure", exposureEV) ||
    !displayValue("white-balance", whiteBalance) ||
    !finite(time) ||
    time < 0 ||
    !Number.isFinite(Math.fround(time)) ||
    !oneOf(display, viewChoices.display) ||
    !oneOf(diagnostic, viewChoices.diagnostic)
  ) {
    return invalid;
  }
  const appearance = createAppearance(data.appearance);
  if (!appearance.ok) {
    return invalid;
  }
  const scene = createScene({
    camera,
    space: { spin, charge },
    observer: { radius, inclination, azimuth, fieldOfView, chart, motion },
    massSolar,
    disk: { inner, outer, accretionRate },
    jet,
    plasma,
  });
  if (!scene.ok) {
    return { kind: "invalid", error: `Cannot open this view: ${scene.error}` };
  }
  const error = diagnosticError(scene.value, diagnostic);
  if (error) {
    return { kind: "invalid", error };
  }
  return {
    kind: "view",
    value: {
      scene: scene.value,
      appearance: appearance.value,
      exposureEV,
      whiteBalance,
      bloom,
      navigation,
      display,
      time,
      diagnostic,
      analyzer,
    },
  };
}

/** Read only the editable inputs. Imported measurement claims never establish a completed photograph. */
export function decodePhotograph(text: string): ViewResult {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return invalid;
  }
  return record(data) && data.format === "nullray-photograph" && data.version === 1
    ? decodeViewInput(data.view)
    : invalid;
}
