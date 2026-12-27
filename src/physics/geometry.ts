import type { Vec3 } from "./vector.ts";

/**
 * Signed Kerr–Newman spin and charge in units `G = c = M = 1`.
 *
 * @remarks
 * `spin = Jc/(GM²)` and `charge = Q/(sqrt(4πε₀G) M)` in terms of SI inputs.
 * This value type does not validate the parameters or require a horizon.
 */
export interface Spacetime {
  readonly spin: number;
  readonly charge: number;
}

/**
 * Four components ordered as Cartesian Kerr–Schild `(T, X, Y, Z)`.
 *
 * @remarks
 * The operation determines whether these are tangent or covector components;
 * the tuple type does not encode index position. Coordinate lengths use `M = 1`.
 */
export type FourVector = readonly [number, number, number, number];

/** Ingoing and outgoing charts cover different horizon components of the extension. */
export type KerrChart = "ingoing" | "outgoing";

/** Coordinate sign: +1 ingoing, −1 outgoing. It is independent of a block's time orientation. */
export const chartSign = (chart: KerrChart): 1 | -1 => (chart === "ingoing" ? 1 : -1);

/** Sine and cosine of a polar angle, exact on both axes and on the equator. */
export function polarTrig(theta: number): readonly [sine: number, cosine: number] {
  return [
    theta === 0 || theta === Math.PI ? 0 : Math.sin(theta),
    theta === Math.PI / 2 ? 0 : Math.cos(theta),
  ];
}

/**
 * Oblate coordinates at one event in the selected regular chart.
 *
 * @remarks
 * `radius` is signed and measured in M. `inclination` lies in [0, π];
 * `azimuth` is the null chart's rotating longitude, not BL longitude.
 * Both angles are in radians.
 */
export interface KerrPoint {
  readonly radius: number;
  readonly inclination: number;
  readonly azimuth: number;
  readonly chart: KerrChart;
}

/** Host classification and signed residual of Δ. The singular zero root is excluded. */
export type Horizons = { readonly discriminant: number } & (
  | { readonly kind: "none" }
  | { readonly kind: "single"; readonly outer: 2 }
  | { readonly kind: "extremal"; readonly outer: 1 }
  | { readonly kind: "pair"; readonly outer: number; readonly inner: number }
);

/** Subtract the larger square first. Both f32 squares are exact in binary64.
 * Near extremality subtracting a square in [1/2, 2] from 1 is also exact.
 * Summing first would lose a small nonzero charge at |a| = 1. */
function residual(x: number, y: number): number {
  return 1 - Math.max(x, y) - Math.min(x, y);
}

/** Classify a finite geometry and retain the small root by the product of the roots. */
export function horizons({ spin: a, charge: q }: Spacetime): Horizons {
  const x = a * a;
  const y = q * q;
  const discriminant = residual(x, y);
  if (discriminant < 0) {
    return { kind: "none", discriminant };
  }
  if (discriminant === 0) {
    return { kind: "extremal", discriminant, outer: 1 };
  }
  if (x + y === 0) {
    return { kind: "single", discriminant, outer: 2 };
  }
  const outer = 1 + Math.sqrt(discriminant);
  return { kind: "pair", discriminant, outer, inner: (x + y) / outer };
}

/** Fixed Kerr–Newman parameters and their shared horizon classification. */
export interface KerrMetric extends Spacetime {
  readonly roots: Horizons;
}

/** Resolve finite parameters once. The scene boundary owns optical quantization. */
export function kerrMetric({ spin, charge }: Spacetime): KerrMetric {
  return { spin, charge, roots: horizons({ spin, charge }) };
}

/** Δ at signed radius r, or x²Δ(1/x) in the reciprocal chart including x = 0. */
export function radialDelta(roots: Horizons, x: number, inverse = false): number {
  if (roots.kind === "none") {
    return inverse ? (1 - x) ** 2 - roots.discriminant * x * x : (x - 1) ** 2 - roots.discriminant;
  }
  const small = roots.kind === "pair" ? roots.inner : roots.kind === "extremal" ? 1 : 0;
  return inverse ? (1 - roots.outer * x) * (1 - small * x) : (x - roots.outer) * (x - small);
}

/** Regular horizon radii in M, ordered outward. */
export function horizonRadii(roots: Horizons): readonly number[] {
  switch (roots.kind) {
    case "none":
      return [];
    case "single":
    case "extremal":
      return [roots.outer];
    case "pair":
      return [roots.inner, roots.outer];
  }
}

/**
 * Find the algebraic stationary-limit roots at a polar angle in radians.
 *
 * @returns Inner/outer radii in M, or `undefined` for nonfinite data or no real roots.
 * The caller must exclude singular points; these roots do not classify event horizons.
 */
export function stationaryLimits(
  { spin: a, charge: q }: Spacetime,
  inclination: number,
): readonly [inner: number, outer: number] | undefined {
  const x = (a * polarTrig(inclination)[1]) ** 2;
  const y = q * q;
  const discriminant = residual(x, y);
  if (!(discriminant >= 0)) {
    return undefined;
  }
  const outer = 1 + Math.sqrt(discriminant);
  return [(x + y) / outer, outer];
}

/**
 * Kerr–Schild metric data for `g = η + factor k ⊗ k`, with signature −+++.
 *
 * @remarks
 * `principal` stores the null covector k; `polar` and `azimuthal` are spatial
 * tangents. `position` is Cartesian and measured in M. `sigma` and `delta`
 * are the oblate metric functions in M². The input point is borrowed.
 */
export interface KerrGeometry {
  readonly space: KerrMetric;
  readonly point: KerrPoint;
  readonly position: Vec3;
  readonly principal: FourVector;
  readonly polar: FourVector;
  readonly azimuthal: FourVector;
  readonly factor: number;
  readonly sigma: number;
  readonly delta: number;
}

/**
 * Construct metric data at a finite event, including regular axes and signed radius.
 *
 * @returns Geometry borrowing `space` and `point`, or `undefined` for invalid coordinates,
 * Σ = 0, or nonrepresentable intermediate metric data.
 */
export function kerrGeometry(space: KerrMetric, point: KerrPoint): KerrGeometry | undefined {
  const { spin: a, charge: q } = space;
  const { radius: r, inclination: theta, azimuth: phi } = point;
  if (![a, q, r, theta, phi].every(Number.isFinite) || theta < 0 || theta > Math.PI) {
    return undefined;
  }
  const [sine, cosine] = polarTrig(theta);
  const cp = Math.cos(phi);
  const sp = Math.sin(phi);
  const sign = chartSign(point.chart);
  const sigma = r * r + (a * cosine) ** 2;
  const delta = radialDelta(space.roots, r);
  if (!(sigma > 0) || !Number.isFinite(sigma + delta)) {
    return undefined;
  }
  const factor = (2 * r - q * q) / sigma;
  if (!Number.isFinite(factor)) {
    return undefined;
  }
  return {
    space,
    point,
    position: [(r * cp - sign * a * sp) * sine, (r * sp + sign * a * cp) * sine, r * cosine],
    principal: [1, sign * sine * cp, sign * sine * sp, sign * cosine],
    polar: [0, cosine * cp, cosine * sp, -sine],
    azimuthal: [0, -sp, cp, 0],
    factor,
    sigma,
    delta,
  };
}

/** Pair a covector with a tangent, without a metric operation. */
export function contract(covector: FourVector, tangent: FourVector): number {
  return (
    covector[0] * tangent[0] +
    covector[1] * tangent[1] +
    covector[2] * tangent[2] +
    covector[3] * tangent[3]
  );
}

/** Metric-lower a Cartesian tangent. The returned covector belongs to the same chart. */
export function lower(geometry: KerrGeometry, tangent: FourVector): FourVector {
  const k = geometry.principal;
  const weight = geometry.factor * contract(k, tangent);
  return [
    -tangent[0] + weight * k[0],
    tangent[1] + weight * k[1],
    tangent[2] + weight * k[2],
    tangent[3] + weight * k[3],
  ];
}

/** Raise a covector with the algebraic Kerr–Schild inverse in the same chart. */
export function raise(geometry: KerrGeometry, covector: FourVector): FourVector {
  const k = geometry.principal;
  const weight =
    geometry.factor *
    (-k[0] * covector[0] + k[1] * covector[1] + k[2] * covector[2] + k[3] * covector[3]);
  return [
    -covector[0] + weight * k[0],
    covector[1] - weight * k[1],
    covector[2] - weight * k[2],
    covector[3] - weight * k[3],
  ];
}

/** Scalar product of two tangents; valid across horizons and on the regular zero-radius disk. */
export function inner(geometry: KerrGeometry, left: FourVector, right: FourVector): number {
  return contract(lower(geometry, left), right);
}

/** Rescale a vector or covector without changing charts or index position. */
export function scaleFour(v: FourVector, scale: number): FourVector {
  return [v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale];
}

/** Linear combination used for tetrads and physical four-momenta. */
export function combine(left: FourVector, a: number, right: FourVector, b: number): FourVector {
  return [
    a * left[0] + b * right[0],
    a * left[1] + b * right[1],
    a * left[2] + b * right[2],
    a * left[3] + b * right[3],
  ];
}

/**
 * Push an oblate `(T, r, θ, ψ)` tangent into Cartesian Kerr–Schild components.
 *
 * @remarks
 * The time component is KS time T. Both representations use the same path parameter.
 */
export function toCartesian(geometry: KerrGeometry, tangent: FourVector): FourVector {
  const [sine] = polarTrig(geometry.point.inclination);
  return pushOblateRates(geometry, [tangent[0], tangent[1], tangent[2], sine * tangent[3]]);
}

/** Push (T′, r′, θ′, sinθ ψ′) without a longitude division on the axis. */
export function pushOblateRates(geometry: KerrGeometry, tangent: FourVector): FourVector {
  const { radius: r, inclination: theta } = geometry.point;
  const sign = chartSign(geometry.point.chart);
  const [sine, cosine] = polarTrig(theta);
  const radial = tangent[1] - sign * geometry.space.spin * sine * tangent[3];
  const polar = r * tangent[2] - sign * geometry.space.spin * cosine * tangent[3];
  const azimuthal = sign * geometry.space.spin * cosine * tangent[2] + r * tangent[3];
  const n = geometry.principal;
  const t = geometry.polar;
  const p = geometry.azimuthal;
  return [
    tangent[0],
    sign * radial * n[1] + polar * t[1] + azimuthal * p[1],
    sign * radial * n[2] + polar * t[2] + azimuthal * p[2],
    sign * radial * n[3] + polar * t[3] + azimuthal * p[3],
  ];
}

/**
 * Pull a Cartesian tangent into oblate `(T, r, θ, ψ)` components.
 *
 * @returns A fresh tuple, or `undefined` on either axis where longitude is undefined.
 */
export function fromCartesian(geometry: KerrGeometry, tangent: FourVector): FourVector | undefined {
  const theta = geometry.point.inclination;
  if (theta === 0 || theta === Math.PI) {
    return undefined;
  }
  const [t, r, polar, scaled] = oblateRates(geometry, tangent);
  return [t, r, polar, scaled / Math.sin(theta)];
}

/** Resolve a KS tangent into (T′, r′, θ′, sinθ ψ′) in the chosen axial basis. */
export function oblateRates(geometry: KerrGeometry, tangent: FourVector): FourVector {
  const { radius: r, inclination: theta } = geometry.point;
  const sign = chartSign(geometry.point.chart);
  const [sine, cosine] = polarTrig(theta);
  const radial = sign * (contract(geometry.principal, tangent) - tangent[0]);
  const polar = contract(geometry.polar, tangent);
  const azimuthal = contract(geometry.azimuthal, tangent);
  const thetaVelocity =
    (r * polar + sign * geometry.space.spin * cosine * azimuthal) / geometry.sigma;
  const scaledPhiVelocity =
    (-sign * geometry.space.spin * cosine * polar + r * azimuthal) / geometry.sigma;
  return [
    tangent[0],
    radial + sign * geometry.space.spin * sine * scaledPhiVelocity,
    thetaVelocity,
    scaledPhiVelocity,
  ];
}
