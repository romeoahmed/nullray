import { circularOrbit } from "./circular-orbits.ts";
import type { KerrMetric } from "./geometry.ts";
import { plungeStreamlines } from "./plunge.ts";
import { solarGravitationalRadius, speedOfLight } from "./units.ts";

/** Shared by the GPU allocation and the radial quadrature. */
export const diskProfileSize = 512;

/**
 * Samples concentrated near the inner edge of the circular disk at unit accretion rate.
 *
 * @remarks
 * Radii are in M. The profile owns its flux and temperature arrays; readonly
 * properties do not make their elements immutable. Both arrays include the edges.
 */
export interface DiskProfile {
  readonly inner: number;
  readonly outer: number;
  /** Retarded offsets for a noncircular extension, absent for circular disks. */
  readonly streamlines: Float32Array<ArrayBuffer> | null;
  /** One coordinate orbital period at the inner edge in M, for renewal of the disk texture. */
  readonly cohortDuration: number;
  /** Multiplier giving the tapered inverse-square vertical column unit peak. */
  readonly columnNormalization: number;
  /** Peak one-face flux at zero torque, used when switching to a steady surface. */
  readonly steadyFlux: number;
  readonly flux: Float64Array<ArrayBuffer>;
  /** Temperature divided by the peak temperature, ready for GPU interpolation. */
  readonly temperature: Float32Array<ArrayBuffer>;
}

/**
 * Normalize the tapered inverse-square coordinate-height column to unit peak.
 *
 * @param inner - Positive finite inner radius in M.
 * @param outer - Finite outer radius in M, strictly larger than `inner`.
 */
export function diskColumnNormalization(inner: number, outer: number): number {
  const ratio = (outer - inner) / inner;
  // x(1-x)^2 / (1 + ratio*x)^2 has a single interior maximum.
  const x = 2 / (3 + ratio + Math.hypot(3 + ratio, 2 * Math.sqrt(ratio)));
  return (1 + ratio * x) ** 2 / (6.75 * x * (1 - x) ** 2);
}

/** Analytic charged-orbit derivatives entering the Page–Thorne radial conservation law. */
function orbitGradient(space: KerrMetric, r: number) {
  const orbit = circularOrbit(space, r, 1);
  if (!orbit) {
    throw new RangeError("Disk flux requires timelike circular emitters.");
  }
  const { spin: a, charge: q } = space;
  const root = Math.sqrt(r - q * q);
  const denominator = r * r + a * root;
  const omegaDerivative = ((r * r) / (2 * root) - 2 * r * root) / denominator ** 2;
  // (E − ΩL)L′ = −R″/(4r√(r−q²)). The stability zero is the ISCO
  // boundary condition, without subtracting two large derivatives there.
  return {
    omega: orbit.omega,
    boundary: orbit.angularMomentum / orbit.ut,
    integrand: -orbit.radialStability / (4 * r * root),
    prefactor: (-omegaDerivative * orbit.ut ** 2) / (4 * Math.PI * r),
  };
}

/**
 * Convert the peak flux from one disk face to effective temperature in kelvin.
 * The mass is in nominal solar masses and the rest-mass accretion rate in kg/s.
 */
export function steadyTemperature(
  profile: DiskProfile,
  massSolar: number,
  accretionRate: number,
): number {
  const sigma = 5.670374419e-8;
  // Root the dimensional factors separately. Large M and Ṁ can give
  // a finite temperature even when squaring a length first loses it.
  const scale =
    (profile.steadyFlux / sigma) ** 0.25 * Math.sqrt(speedOfLight / solarGravitationalRadius);
  return (scale * accretionRate ** 0.25) / Math.sqrt(massSolar);
}

/** Initialize a steady surface at the prescribed peak temperature, in kg/s. */
export function matchingAccretionRate(
  profile: DiskProfile,
  massSolar: number,
  kelvin: number,
): number {
  return (kelvin / steadyTemperature(profile, massSolar, 1)) ** 4;
}

/**
 * Integrate the Page–Thorne flux shape for neutral, orientation +1 emitters.
 *
 * @remarks
 * Uses four-point Gauss–Lobatto cells with log(r/inner) proportional to squared grid position.
 * The extra inner resolution captures the steep onset at a zero-torque edge.
 * Checks sampled emitter existence and finite nonnegative flux; it does not
 * prove orbital stability throughout the continuous annulus.
 *
 * @param inner - Inner source edge in M, on the intended stable orbit branch.
 * @param outer - Finite outer source edge in M, strictly beyond the inner edge.
 * @param options - Table size (at least two) and optional photosphere edge inside the Kerr ISCO.
 * @returns Fresh caller-owned flux and peak-normalized temperature arrays.
 * @throws RangeError - If emitter evaluation or flux normalization fails inside the annulus.
 */
export function createDiskProfile(
  space: KerrMetric,
  inner: number,
  outer: number,
  options: { readonly size?: number; readonly plungeEdge?: number } = {},
): DiskProfile {
  const { size = diskProfileSize, plungeEdge } = options;
  // A plunging disk returns three percent of the ISCO angular momentum to the disk.
  const stress = plungeEdge === undefined ? 0 : 0.03;
  const flux = new Float64Array(size);
  const temperature = new Float32Array(size);
  const logRange = Math.log(outer / inner);
  let previousRadius = inner;
  let previous = orbitGradient(space, inner);
  const cohortDuration = (2 * Math.PI) / previous.omega;
  // F ∝ −Ω′ (E − ΩL)⁻² [∫ (E − ΩL) L′ dr + (Eᵢ − ΩᵢLᵢ) ΔLᵢ].
  const boundary = stress * previous.boundary;
  let integral = 0;
  let steadyFlux = 0;
  let maximum = previous.prefactor * boundary;
  flux[0] = maximum;
  for (let index = 1; index < size; index++) {
    const r = index === size - 1 ? outer : inner * Math.exp(logRange * (index / (size - 1)) ** 2);
    const current = orbitGradient(space, r);
    const midpoint = (r + previousRadius) / 2;
    const width = r - previousRadius;
    // Reuse both adjacent endpoints. The interior nodes are ±1/√5
    // on [−1, 1], giving exact cell integrals for polynomials up to degree 5.
    const offset = width / (2 * Math.sqrt(5));
    const left = orbitGradient(space, midpoint - offset);
    const right = orbitGradient(space, midpoint + offset);
    integral +=
      (width / 12) *
      (previous.integrand + 5 * (left.integrand + right.integrand) + current.integrand);
    const value = current.prefactor * (integral + boundary);
    if (!(value >= 0) || !Number.isFinite(value)) {
      throw new RangeError("Disk flux left the stable circular-emitter domain.");
    }
    flux[index] = value;
    steadyFlux = Math.max(steadyFlux, current.prefactor * integral);
    maximum = Math.max(maximum, value);
    previous = current;
    previousRadius = r;
  }
  if (!(maximum > 0)) {
    throw new RangeError("Disk flux has no positive normalization.");
  }
  for (let index = 0; index < size; index++) {
    temperature[index] = ((flux[index] ?? 0) / maximum) ** 0.25;
  }
  return {
    inner,
    outer,
    streamlines:
      plungeEdge === undefined ? null : plungeStreamlines(space, inner, plungeEdge, size),
    cohortDuration,
    flux,
    steadyFlux,
    temperature,
    columnNormalization: diskColumnNormalization(inner, outer),
  };
}
