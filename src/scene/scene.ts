import { kerrMetric } from "../physics/geometry.ts";
import type { KerrChart, KerrMetric, Spacetime } from "../physics/geometry.ts";
import type { Jet } from "../physics/jet.ts";
import type { Plasma } from "../physics/plasma.ts";
import { jetSpectrum } from "../physics/synchrotron.ts";
import type { JetSpectrum } from "../physics/synchrotron.ts";
import { createCamera, initialCamera } from "./camera.ts";
import type { Camera } from "./camera.ts";
import { positiveNormalF32 } from "./decode.ts";
import type { Result } from "./decode.ts";
import { decodeJet } from "./jet.ts";
import { decodePlasma } from "./plasma.ts";
import type { PreparedPlasma } from "./plasma.ts";
import { decodePhysicalObserver, diskLimit, prepareScene } from "./preparation.ts";
import type { PhysicalObserver, PreparedScene } from "./preparation.ts";

/**
 * Placement or free-fall launch coordinates plus vertical camera field of view.
 *
 * @remarks
 * Radius is signed in M; inclination, null-chart azimuth, and field of view are
 * radians. `motion` alone supplies physical velocity. Omitted chart/motion
 * select ingoing coordinates and a circular ZAMO.
 */
interface ObserverInput {
  readonly radius: number;
  readonly inclination: number;
  readonly azimuth: number;
  readonly fieldOfView: number;
  readonly chart?: KerrChart;
  readonly motion?: PhysicalObserver;
}

/** Complete observer inputs in units M and radians. Free fall is evaluated at the requested proper time. */
export interface Observer extends ObserverInput {
  readonly chart: KerrChart;
  readonly motion: PhysicalObserver;
}

/** Positive-radius zero-torque annulus repeated in each exterior source domain, in units M. */
export interface Disk {
  /** A fixed radius, or follow the stable exterior circular-orbit branch. */
  readonly inner: number | "isco";
  readonly outer: number;
  /** Positive rest-mass rate in kg/s for a steady surface, or null for a prescribed appearance. */
  readonly accretionRate: number | null;
}

/** Pure physical inputs. Omitted source and observer choices receive documented starting defaults. */
export interface SceneInput {
  readonly space: Spacetime;
  readonly observer: ObserverInput;
  readonly camera?: Pick<Camera, "forward" | "up">;
  /** Shared conversion from geometric units to nominal solar masses. */
  readonly massSolar?: number;
  readonly disk?: Disk;
  readonly jet?: Jet | null;
  readonly plasma?: Plasma | null;
}

/**
 * {@link SceneInput} whose nested records are still undecoded.
 *
 * @remarks
 * Scalars must already be numbers. {@link createScene} decodes chart, motion,
 * camera, jet and plasma itself, so typed inputs and parsed links share one path.
 */
interface SceneSource extends Pick<SceneInput, "space" | "massSolar" | "disk"> {
  readonly observer: Omit<ObserverInput, "chart" | "motion"> & {
    readonly chart?: unknown;
    readonly motion?: unknown;
  };
  readonly camera?: unknown;
  readonly jet?: unknown;
  readonly plasma?: unknown;
}

const validated = Symbol("Scene");

/**
 * Validated physical inputs and their coupled preparation.
 *
 * @remarks
 * Construct through {@link createScene}; the brand is not runtime validation.
 * Prepared buffers may be shared with an earlier scene and must remain unmodified.
 */
export interface Scene extends SceneInput {
  readonly space: KerrMetric;
  readonly camera: Camera;
  readonly observer: Observer;
  readonly massSolar: number;
  readonly disk: Disk;
  readonly jet: Jet | null;
  readonly plasma: Plasma | null;
  readonly prepared: PreparedScene & {
    readonly spectrum: JetSpectrum | null;
    readonly medium: PreparedPlasma | null;
  };
  readonly [validated]: true;
}

/** Project accepted inputs for replay without the derived camera axis, brand or prepared buffers. */
export function sceneInput({
  space: { spin, charge },
  massSolar,
  observer,
  camera: { forward, up },
  disk,
  jet,
  plasma,
}: Scene) {
  return {
    space: { spin, charge },
    massSolar,
    observer,
    camera: { forward, up },
    disk,
    jet,
    plasma,
  };
}

/**
 * Validate coupled physical inputs and prepare an atomic scene replacement.
 *
 * @remarks
 * Supports naked/interior placement within the implemented optical domain.
 * Acceptance does not certify complete ray coverage for every detector pixel.
 *
 * @param input - Typed inputs, or parsed data whose scalars are known to be numbers.
 * @param previous - Optional accepted scene for reusing unchanged observer/profile work.
 * @returns A complete scene or a domain error; neither input nor previous buffers are mutated.
 */
export function createScene(input: SceneSource, previous?: Scene): Result<Scene> {
  const spin = Math.fround(input.space.spin);
  const charge = Math.fround(input.space.charge);
  // Defaults replace only omitted fields; an explicit null stays invalid.
  const { chart = "ingoing", motion: motionInput = { kind: "zamo" } } = input.observer;
  const { camera: cameraInput = initialCamera } = input;
  const motion = decodePhysicalObserver(motionInput);
  if (!motion || (chart !== "ingoing" && chart !== "outgoing")) {
    return { ok: false, error: "Invalid physical observer model or coordinate chart." };
  }
  const { radius, inclination, azimuth, fieldOfView } = input.observer;
  if (![spin, charge, radius, inclination, azimuth, fieldOfView].every(Number.isFinite)) {
    return { ok: false, error: "Scene parameters must be finite numbers." };
  }
  if (inclination < 0 || inclination > Math.PI) {
    return { ok: false, error: "Inclination must lie between the north and south poles." };
  }
  if (!(
    fieldOfView > 0 &&
    Math.fround(fieldOfView) < Math.PI &&
    positiveNormalF32(Math.tan(fieldOfView / 2))
  )) {
    return { ok: false, error: "Field of view must lie between 0 and 180 degrees." };
  }
  // Adding a turn to an already positive angle can round it again on replay
  // and invalidate an otherwise unchanged free-fall endpoint.
  const turn = 2 * Math.PI;
  const longitude = azimuth % turn;
  const observer: Observer = {
    radius: Math.fround(radius),
    inclination,
    fieldOfView,
    chart,
    motion,
    azimuth: longitude > 0 ? longitude : (longitude + turn) % turn,
  };
  const jet = decodeJet(input.jet ?? null);
  if (jet === undefined) {
    return { ok: false, error: "Invalid jet prescription." };
  }
  const { massSolar = 1e6 } = input;
  if (!(massSolar > 0 && Number.isFinite(massSolar))) {
    return { ok: false, error: "Mass must be positive and finite." };
  }
  const space =
    previous?.space.spin === spin && previous.space.charge === charge
      ? previous.space
      : kerrMetric({ spin, charge });
  const { roots } = space;
  if (
    (roots.kind === "none" && !positiveNormalF32(-roots.discriminant)) ||
    (roots.kind === "pair" &&
      (!positiveNormalF32(roots.inner) ||
        Math.fround(roots.inner) === 1 ||
        Math.fround(roots.outer) === 1))
  ) {
    return {
      ok: false,
      error: "The horizon structure cannot be resolved with f32 optical coordinates.",
    };
  }
  if (jet && roots.kind !== "none" && jet.inner <= roots.outer) {
    return { ok: false, error: "The jet launch surface must lie outside the outer horizon." };
  }
  const camera =
    previous && cameraInput === previous.camera ? previous.camera : createCamera(cameraInput);
  if (!camera) {
    return { ok: false, error: "Camera axes must be finite, nonzero, and independent." };
  }
  const edge = previous?.space === space ? previous.prepared.isco : diskLimit(space);
  const { inner, outer, accretionRate } = input.disk ?? {
    inner: edge === null ? 16 : "isco",
    outer: 32,
    accretionRate: null,
  };
  if (accretionRate !== null && !(accretionRate > 0 && Number.isFinite(accretionRate))) {
    return { ok: false, error: "Accretion rate must be positive and finite." };
  }
  const disk: Disk = {
    inner: inner === "isco" ? inner : Math.fround(inner),
    outer: Math.fround(outer),
    accretionRate,
  };
  const prepared = prepareScene(space, observer, disk, edge, massSolar, previous);
  if (!prepared.ok) {
    return prepared;
  }
  const medium = decodePlasma(input.plasma ?? null, prepared.value.geometry);
  if (!medium.ok) {
    return medium;
  }
  const plasma = medium.value?.input ?? null;
  const spectrum = jet && jetSpectrum(jet, massSolar, plasma?.frequencyGHz);
  if (spectrum && !(Number.isFinite(spectrum.logScale) && positiveNormalF32(spectrum.amplitude))) {
    return {
      ok: false,
      error: "The jet spectrum exceeds the supported intensity or frequency range.",
    };
  }
  return {
    ok: true,
    value: {
      [validated]: true,
      space,
      massSolar,
      observer,
      camera,
      disk,
      jet,
      plasma,
      prepared: { ...prepared.value, spectrum, medium: medium.value },
    },
  };
}

const initial = createScene({
  space: { spin: 0, charge: 0 },
  observer: { radius: 65, inclination: 1.51, azimuth: 1.45, fieldOfView: 0.34 },
  disk: { inner: 6, outer: 14, accretionRate: null },
  camera: { forward: [-1, 0, 0], up: [0, -Math.cos(0.16), Math.sin(0.16)] },
});
if (!initial.ok) {
  throw new Error(initial.error);
}
export const initialScene: Scene = initial.value;
