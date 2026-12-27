import type { KerrMetric } from "./geometry.ts";

/**
 * Neutral equatorial circular-orbit data with positive BL-time normalization.
 *
 * @remarks
 * `omega` is `dφ/dt` in radians per M, `ut` is `dt/dτ`, and the energy and
 * angular momentum are specific constants per unit rest mass. Stability is
 * reported separately from existence of a timelike orbit.
 */
interface CircularOrbit {
  readonly omega: number;
  readonly ut: number;
  readonly energy: number;
  readonly angularMomentum: number;
  /** Second radial-potential derivative at fixed constants; negative is stable. */
  readonly radialStability: number;
}

/** Δ − (u − s a)² is the circular-orbit denominator. Keep both small terms near r = 1. */
function branch(space: KerrMetric, r: number, direction: 1 | -1) {
  const { roots } = space;
  const q2 = space.charge ** 2;
  const u2 = r - q2;
  const u = Math.sqrt(u2);
  const spin = direction * space.spin;
  const delta = (r - 1) ** 2 - roots.discriminant;
  const gap = spin > 0 ? (r - 1 + roots.discriminant) / (u + spin) : u - spin;
  const gap2 = spin === 0 ? u2 : gap * gap;
  const denominator = delta - gap2;
  // The factored form retains the prograde throat. Near the Schwarzschild
  // root separate the r²(r−6) term, so even a tiny signed spin moves the
  // outward-rounded f32 boundary in the correct direction.
  const stability =
    r >= 4 && roots.kind !== "none"
      ? r * r * (r - 6) + q2 * (9 * r - 4 * q2) + spin * (8 * u * u2 + spin * (4 * q2 - 3 * r))
      : r * delta - 4 * u2 * gap2;
  return { u, gap, denominator, stability };
}

/**
 * Evaluate a neutral circular emitter at positive radius in M.
 *
 * @param direction - Orbital orientation; +1 is prograde only for positive spin.
 * @returns Orbit data, or `undefined` for a forbidden radius or a nontimelike orbit.
 * Existence alone does not imply stability or an exterior source boundary.
 */
export function circularOrbit(
  space: KerrMetric,
  r: number,
  direction: 1 | -1,
): CircularOrbit | undefined {
  const { spin: a, charge: q } = space;
  if (!(r > q * q) || !Number.isFinite(r + a + q)) {
    return undefined;
  }
  const { u, gap, denominator, stability } = branch(space, r, direction);
  if (!(denominator > 0)) {
    return undefined;
  }
  const root = Math.sqrt(denominator);
  const time = r * r + direction * a * u;
  const energy = (denominator + u * gap) / (r * root);
  return {
    omega: (direction * u) / time,
    ut: time / (r * root),
    energy,
    angularMomentum: a * energy + (direction * r * gap) / root,
    radialStability: (-2 * stability) / denominator,
  };
}

/**
 * Locate the timelike marginal orbit on the stable branch connected to large radius.
 *
 * @remarks
 * For a subextremal hole the root lies between the outer horizon and 16 M.
 * At extremality the horizon factor splits off and a cubic remains.
 *
 * @returns The marginal radius in M, or null for horizonless geometry or a
 * limiting orbit on the horizon. The scene rounds source edges outward.
 */
export function isco(space: KerrMetric, direction: 1 | -1): number | null {
  const { roots } = space;
  if (roots.kind === "none") {
    return null;
  }
  if (roots.kind === "extremal") {
    // z = √(r−q²) + b. The outer root of z³ − 3z + 2b = 0 has z > max(1,2b).
    const b = direction * space.spin;
    if (b >= Math.SQRT1_2) {
      return null;
    }
    const z = 2 * Math.cos(Math.acos(-b) / 3);
    return 1 + z * (z - 2 * b);
  }
  // For h = u − s a the stability numerator has derivative 3(Δ − 2h²).
  // Δ/h² increases from zero to infinity outside r+, so the negative
  // numerator at the horizon has exactly one exterior zero.
  let stable = 16;
  let unstable = roots.outer;
  for (;;) {
    const r = (stable + unstable) / 2;
    if (r === unstable || r === stable) {
      return stable;
    }
    if (branch(space, r, direction).stability >= 0) {
      stable = r;
    } else {
      unstable = r;
    }
  }
}
