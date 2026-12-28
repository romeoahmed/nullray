import { initialBlock } from "../physics/atlas.ts";
import type { SpacetimeBlock } from "../physics/atlas.ts";
import { isco } from "../physics/circular-orbits.ts";
import { createDiskProfile, steadyTemperature } from "../physics/disk.ts";
import type { DiskProfile } from "../physics/disk.ts";
import { observerWorldline, orbitPoint, orbitTangent, regularOrbit } from "../physics/geodesic.ts";
import { kerrGeometry } from "../physics/geometry.ts";
import type { KerrGeometry, KerrMetric } from "../physics/geometry.ts";
import { advanceGeodesic } from "../physics/integration.ts";
import {
  boostFrame,
  comovingFrame,
  coordinateObserver,
  launchMatrix,
  principalFrame,
  staticObserver,
  zamoObserver,
} from "../physics/observer.ts";
import type { ObserverFrame } from "../physics/observer.ts";
import { stellarLens } from "../physics/stellar-lens.ts";
import type { StellarLens } from "../physics/stellar-lens.ts";
import { gyroscopeFrame } from "../physics/transport.ts";
import type { Vec3 } from "../physics/vector.ts";
import { finite, positiveNormalF32, record, vector3 } from "./decode.ts";
import type { Result } from "./decode.ts";
import type { Disk } from "./disk.ts";
import type { Observer, Scene } from "./scene.ts";

/**
 * Observer-motion inputs, independent of navigation and source playback.
 *
 * @remarks
 * Custom velocity means KS coordinate `d(X,Y,Z)/dT`. Free-fall velocity is
 * measured in the launch reference tetrad in units of c; its nonnegative
 * proper-time interval is in M. The two velocity conventions are not interchangeable.
 */
export type PhysicalObserver =
  | { readonly kind: "regular" | "static" | "zamo" }
  | { readonly kind: "custom"; readonly velocity: Vec3 }
  | {
      readonly kind: "freefall";
      readonly velocity: Vec3;
      readonly properTime: number;
      readonly orientation: "local" | "gyroscope";
    };

/** Finite endpoint of a physical observer, independent of the camera and emitting sources. */
interface PreparedObserver {
  readonly geometry: KerrGeometry;
  readonly frame: ObserverFrame;
  /** Four-velocity at the input position in the placement chart, before any free fall. */
  readonly initialVelocity: ObserverFrame["velocity"];
  readonly launch: Float32Array<ArrayBuffer>;
  /** The vacuum sky projects the catalogue directly at Schwarzschild radii ≥ 6 M. */
  readonly lens: StellarLens | null;
  readonly block: SpacetimeBlock;
  /** Change in null-chart time along the observer worldline, including coordinate transitions. */
  readonly timeOffset: number;
}

/**
 * Prepared observer endpoint and disk profile, with no GPU resources.
 *
 * @remarks
 * Unchanged data may be shared with a previous scene. Treat its typed arrays
 * as borrowed, read-only storage even though their elements are mutable in TypeScript.
 */
export interface PreparedScene extends PreparedObserver {
  readonly disk: DiskProfile;
  /** Inner boundary for ray events, including any noncircular extension. */
  readonly emittingEdge: number;
  /** Least representable exterior radius on the stable branch, if supported. */
  readonly isco: number | null;
  /** Effective temperature in kelvin. A prescribed appearance supplies its own scale. */
  readonly peakTemperature: number | null;
}

const fail = (error: string) => ({ ok: false, error }) as const;

/**
 * Decode and quantize observer-motion fields before metric validation.
 *
 * @returns A recognized input record, or `undefined` for invalid fields.
 * Timelikeness and free-fall reachability are checked during scene preparation.
 */
export function decodePhysicalObserver(input: unknown): PhysicalObserver | undefined {
  if (!record(input)) {
    return undefined;
  }
  const { kind, velocity, properTime, orientation } = input;
  if (kind === "regular" || kind === "static" || kind === "zamo") {
    return { kind };
  }
  if ((kind !== "custom" && kind !== "freefall") || !vector3(velocity)) {
    return undefined;
  }
  const [x, y, z] = velocity;
  if (!velocity.every((value) => Number.isFinite(Math.fround(value)))) {
    return undefined;
  }
  const vector: Vec3 = [Math.fround(x), Math.fround(y), Math.fround(z)];
  if (kind === "custom") {
    return { kind, velocity: vector };
  }
  if (
    !finite(properTime) ||
    properTime < 0 ||
    (orientation !== "local" && orientation !== "gyroscope")
  ) {
    return undefined;
  }
  return { kind, velocity: vector, properTime, orientation };
}

/** Select a local frame or advance a free-fall worldline without mutating its launch data. */
function observerEndpoint(geometry: KerrGeometry, placement: Observer) {
  const { space } = geometry;
  const observer = placement.motion;
  const local = (frame: ObserverFrame | undefined) => {
    if (!frame) {
      return fail(
        observer.kind === "static" || observer.kind === "zamo"
          ? "This stationary observer requires a timelike circular worldline."
          : "This coordinate velocity is outside the observer's light cone.",
      );
    }
    return {
      ok: true as const,
      value: {
        geometry,
        frame,
        initialVelocity: frame.velocity,
        block: initialBlock(space, placement.radius, placement.chart),
        timeOffset: 0,
      },
    };
  };
  switch (observer.kind) {
    case "regular":
      return local(principalFrame(geometry));
    case "static":
      return local(staticObserver(geometry));
    case "zamo":
      return local(zamoObserver(geometry));
    case "custom":
      return local(coordinateObserver(geometry, observer.velocity));
    case "freefall": {
      const initial = boostFrame(principalFrame(geometry), observer.velocity);
      if (!initial) {
        return fail("The launch velocity must have magnitude below the speed of light.");
      }
      const result = advanceGeodesic(
        observerWorldline(geometry, initial, observer.orientation),
        observer.properTime,
        { parameter: "proper" },
      );
      if (result.kind !== "complete") {
        return fail(
          result.kind === "singularity"
            ? "The free-falling observer reaches a curvature singularity before this proper time."
            : observer.orientation === "gyroscope"
              ? "The gyroscope could not be transported to this event. Try a shorter interval or local axes."
              : "The requested worldline is numerically unresolved.",
        );
      }
      const regular = regularOrbit(result.path);
      const point = regular && orbitPoint(regular);
      const tangent = regular && orbitTangent(regular);
      const end = point && kerrGeometry(space, point);
      if (!end || !tangent || !regular) {
        return fail("The worldline has no regular finite endpoint.");
      }
      const frame = regular.state.triad
        ? gyroscopeFrame(end, tangent, regular.state.triad)
        : comovingFrame(end, tangent);
      if (!frame) {
        return fail("No accurate orthonormal observer frame could be formed at this proper time.");
      }
      return {
        ok: true,
        value: {
          geometry: end,
          frame,
          initialVelocity: initial.velocity,
          block: result.path.block,
          timeOffset: regular.state.radial[2],
        },
      } as const;
    }
  }
}

/** Frame alignment in the spherical limit, independent of the camera look direction. */
function isRadialObserver(motion: PhysicalObserver) {
  switch (motion.kind) {
    case "static":
    case "regular":
    case "zamo":
      return true;
    case "custom":
      return motion.velocity.every((component) => component === 0);
    case "freefall":
      return motion.velocity[1] === 0 && motion.velocity[2] === 0;
  }
}

/** Prepare and validate one complete endpoint; camera controls cannot supply observer velocity. */
function prepareObserver(
  space: KerrMetric,
  placement: Observer,
  prior: StellarLens | null | undefined,
): Result<PreparedObserver> {
  const launch = kerrGeometry(space, placement);
  if (!launch || !positiveNormalF32(launch.sigma) || !Number.isFinite(Math.fround(launch.factor))) {
    return fail(
      "The observer lies on a curvature singularity or outside the representable geometry.",
    );
  }
  const endpoint = observerEndpoint(launch, placement);
  if (!endpoint.ok) {
    return endpoint;
  }
  const { geometry, frame, timeOffset } = endpoint.value;
  const matrix = launchMatrix(geometry, frame, isRadialObserver(placement.motion));
  if (
    ![frame.velocity, frame.radial, frame.polar, frame.azimuthal].every((axis) =>
      axis.every((value) => Number.isFinite(Math.fround(value))),
    ) ||
    !matrix.every(Number.isFinite) ||
    !Number.isFinite(Math.fround(timeOffset)) ||
    !positiveNormalF32(geometry.sigma) ||
    !Number.isFinite(Math.fround(geometry.factor))
  ) {
    return fail("The observer endpoint exceeds the representable geometry or clock.");
  }
  const radius = Math.fround(geometry.point.radius);
  let lens: StellarLens | null = null;
  if (space.roots.kind === "single" && radius >= 6) {
    lens = prior?.radius === radius ? prior : stellarLens(radius);
  }
  return { ok: true, value: { ...endpoint.value, launch: matrix, lens } };
}

/** Compare only inputs that change the worldline; camera axes and field of view are independent. */
function sameObserver(left: Observer, right: Observer): boolean {
  if (
    left.radius !== right.radius ||
    left.inclination !== right.inclination ||
    left.azimuth !== right.azimuth ||
    left.chart !== right.chart
  ) {
    return false;
  }
  const a = left.motion,
    b = right.motion;
  switch (a.kind) {
    case "regular":
    case "static":
    case "zamo":
      return a.kind === b.kind;
    case "custom":
      return b.kind === "custom" && a.velocity.every((value, axis) => value === b.velocity[axis]);
    case "freefall":
      return (
        b.kind === "freefall" &&
        a.properTime === b.properTime &&
        a.orientation === b.orientation &&
        a.velocity.every((value, axis) => value === b.velocity[axis])
      );
  }
}

/** Round the positive ISCO outward. Nearest-even can put a source below its stability boundary. */
export function diskLimit(space: KerrMetric): number | null {
  const value = isco(space, 1);
  if (value === null) {
    return null;
  }
  const rounded = Math.fround(value);
  if (rounded >= value) {
    return rounded;
  }
  const bytes = new DataView(new ArrayBuffer(4));
  bytes.setFloat32(0, rounded);
  bytes.setUint32(0, bytes.getUint32(0) + 1);
  return bytes.getFloat32(0);
}

/**
 * Prepare a coupled observer and disk, reusing unchanged data from a prior scene.
 *
 * @remarks
 * Requires structurally valid, quantized scene inputs. Reuse preserves an
 * unchanged free-fall endpoint independently of camera edits. Returned arrays
 * may alias the previous scene and must not be mutated by consumers.
 *
 * @param edge - Outward-rounded exterior ISCO for this metric, if available.
 * @returns A complete prepared value, or an error for unsupported observer/source data.
 */
export function prepareScene(
  space: KerrMetric,
  placement: Observer,
  source: Disk,
  edge: number | null,
  massSolar: number,
  previous?: Scene,
): Result<PreparedScene> {
  const reusable = previous?.space === space ? previous : undefined;
  const observer =
    reusable && sameObserver(placement, reusable.observer)
      ? { ok: true as const, value: reusable.prepared }
      : prepareObserver(space, placement, reusable?.prepared.lens);
  if (!observer.ok) {
    return observer;
  }
  const { geometry } = observer.value;
  const { roots } = space;
  const inner = source.inner === "isco" ? edge : source.inner;
  const { outer } = source;
  if (inner === null) {
    return fail(
      roots.kind === "extremal"
        ? "The ISCO limit coincides with the horizon. Fix the inner edge outside 1 M."
        : "Following the ISCO requires a black hole. Choose a fixed inner edge.",
    );
  }
  if (!(
    inner > 0 &&
    outer > inner &&
    positiveNormalF32(inner ** 2) &&
    positiveNormalF32(outer ** 2)
  )) {
    return fail("The emitting annulus requires finite ordered positive radii.");
  }
  if (edge !== null && inner < edge) {
    return fail(
      `The fixed inner edge falls below the ISCO. Follow the ISCO or set at least ${Number(edge.toPrecision(9))} M.`,
    );
  }
  if (roots.kind !== "none" && inner <= roots.outer) {
    return fail("The emitting annulus must lie in the positive-radius exterior.");
  }
  let emittingEdge = inner;
  const plunge = source.model === "plunge";
  if (plunge) {
    if (
      source.inner !== "isco" ||
      space.charge !== 0 ||
      roots.kind === "none" ||
      Math.abs(space.spin) > Math.fround(0.998)
    ) {
      return fail(
        "The plunging surface follows the Kerr ISCO and requires zero charge and |spin| ≤ 0.998.",
      );
    }
    // Truncate this prescribed photosphere outside the horizon. Keep a
    // finite gap in both charts even at the largest supported spin.
    emittingEdge = Math.fround(roots.outer + 0.05 * (inner - roots.outer));
  }
  const radius = Math.fround(geometry.point.radius);
  if (Math.fround(geometry.principal[3]) === 0 && radius >= emittingEdge && radius <= outer) {
    return fail("The observer cannot lie on the emitting disk surface.");
  }
  try {
    const old = reusable?.prepared.disk;
    const disk =
      old?.inner === inner &&
      old.outer === outer &&
      reusable?.prepared.emittingEdge === emittingEdge
        ? old
        : createDiskProfile(space, inner, outer, plunge ? { plungeEdge: emittingEdge } : {});
    const peakTemperature =
      source.model === "steady"
        ? Math.fround(steadyTemperature(disk, massSolar, source.accretionRate))
        : null;
    if (peakTemperature !== null && !positiveNormalF32(peakTemperature)) {
      return fail("The mass and accretion rate give an unrepresentable disk temperature.");
    }
    return {
      ok: true,
      value: { ...observer.value, disk, emittingEdge, isco: edge, peakTemperature },
    };
  } catch (error) {
    return fail(
      error instanceof Error
        ? error.message
        : "The emitting annulus is outside the circular-orbit domain.",
    );
  }
}
