import type { SpacetimeBlock } from "./atlas.ts";

/**
 * Accepted inspection state, not an exact horizon intersection.
 *
 * @remarks
 * Radius is signed in M and inclination is in radians. Time is selected
 * null-chart time, or a launch-relative logarithmic amplitude in a bifurcation patch.
 */
export interface RayPoint {
  readonly radius: number;
  readonly inclination: number;
  readonly time: number;
  /** Pointwise Killing data. Heating can exchange both energy and angular momentum. */
  readonly energy: number;
  readonly angularMomentum: number;
  /** Canonical p_θ and chart longitude in radians, absent on the symmetry axis. */
  readonly polarMomentum: number | null;
  readonly azimuth: number | null;
  readonly block: SpacetimeBlock["kind"];
  readonly universe: number;
  readonly side: number;
  readonly chart: "ingoing" | "outgoing" | "bifurcation-ingoing" | "bifurcation-outgoing";
}

/**
 * Selected GPU ray with accepted-step samples and its final geometric classification.
 *
 * @remarks
 * Opacity stops integration before a geometric endpoint. A source-free
 * certificate can also end a finite prefix. The inspector traces one unjittered ray.
 */
export interface RayPath {
  readonly kind:
    | "unresolved"
    | "infinity"
    | "surface"
    | "singularity"
    | "source-free"
    | "opacity"
    | "horizon";
  /** Detector/emitter frequency ratio. A volume reading identifies one contributing cell. */
  readonly frequency:
    | { readonly source: "sky"; readonly shift: number }
    | {
        readonly source: "surface" | "disk" | "jet";
        readonly shift: number;
        readonly radius: number;
      }
    | null;
  /** Remaining foreground transmission. An opacity endpoint means this rounded to zero. */
  readonly transmission: number;
  readonly points: readonly RayPoint[];
  /** Projected Schwarzschild continuation to the singular limit. Empty without a separate arc. */
  readonly captureArc: readonly Pick<RayPoint, "radius" | "inclination">[];
  /** Completed crossings. Source exclusion and unresolved work can yield only a prefix. */
  readonly equatorialCrossings: number;
}
