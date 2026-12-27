import { chartSign, contract, lower, polarTrig, radialDelta } from "./geometry.ts";
import type { FourVector, KerrGeometry, KerrMetric } from "./geometry.ts";
import type { Vec3 } from "./vector.ts";

/**
 * Unreduced neutral-geodesic constants in units `G = c = M = 1`.
 *
 * @remarks
 * `energy = -p_t`, `angularMomentum = p_φ`, and `carter` is C, so
 * `K = (L - aE)² + C`. Energy and C may be zero or negative.
 * `massSquared` is zero for vacuum light and one for unit timelike velocity.
 */
export interface MotionConstants {
  readonly energy: number;
  readonly angularMomentum: number;
  readonly carter: number;
  readonly massSquared: number;
}

/**
 * Separated launch data with future Mino derivatives, `dλ = Σ dγ`.
 *
 * @remarks
 * `angular` is the pole-free canonical vector J, not conserved Euclidean
 * angular momentum. `polarVelocity` is the oriented `p_θ` at the launch event.
 */
interface MotionInitial {
  readonly constants: MotionConstants;
  readonly radialVelocity: number;
  readonly polarVelocity: number;
  readonly angular: Vec3;
}

/**
 * Linear part of the tangent-to-orbit map in a regular KS chart. The last
 * component is the regular continuation of L/sin θ, including at the poles.
 */
export function motionComponents(
  geometry: KerrGeometry,
  tangent: FourVector,
): readonly [energy: number, radial: number, polar: number, scaledL: number] {
  const momentum = lower(geometry, tangent);
  const { radius: r, inclination: theta } = geometry.point;
  const [sine, cosine] = polarTrig(theta);
  const sign = chartSign(geometry.point.chart);
  const energy = -momentum[0];
  const nMomentum = sign * (contract(geometry.principal, momentum) - momentum[0]);
  const thetaMomentum = contract(geometry.polar, momentum);
  const phiMomentum = contract(geometry.azimuthal, momentum);
  const pTheta = r * thetaMomentum + sign * geometry.space.spin * cosine * phiMomentum;
  const scaledL =
    r * phiMomentum - sign * geometry.space.spin * (sine * nMomentum + cosine * thetaMomentum);
  const nVelocity = sign * (contract(geometry.principal, tangent) - tangent[0]);
  const thetaVelocity = contract(geometry.polar, tangent);
  const phiVelocity = contract(geometry.azimuthal, tangent);
  const radial =
    geometry.sigma * nVelocity +
    sign *
      geometry.space.spin *
      sine *
      (-sign * geometry.space.spin * cosine * thetaVelocity + r * phiVelocity);
  return [energy, radial, pTheta, scaledL];
}

/**
 * Extract unreduced Carter data from a tangent in the geometry's KS chart.
 *
 * @remarks
 * Includes the regular axis limit. The caller supplies a tangent normalized
 * consistently with `massSquared`.
 */
export function motionFromTangent(
  geometry: KerrGeometry,
  tangent: FourVector,
  massSquared: 0 | 1,
): MotionInitial {
  const [energy, radialVelocity, pTheta, scaledL] = motionComponents(geometry, tangent);
  const [sine, cosine] = polarTrig(geometry.point.inclination);
  return {
    constants: {
      energy,
      angularMomentum: sine * scaledL,
      carter:
        pTheta * pTheta +
        cosine *
          cosine *
          (geometry.space.spin ** 2 * (massSquared - energy * energy) + scaledL * scaledL),
      massSquared,
    },
    radialVelocity,
    polarVelocity: pTheta,
    angular: [
      pTheta * geometry.azimuthal[1] - scaledL * geometry.polar[1],
      pTheta * geometry.azimuthal[2] - scaledL * geometry.polar[2],
      pTheta * geometry.azimuthal[3] - scaledL * geometry.polar[3],
    ],
  };
}

/** Squared radial Mino velocity, valid at signed radius and in every regular block. */
export function motionRadialPotential(
  space: KerrMetric,
  constants: MotionConstants,
  radius: number,
): number {
  const { spin: a } = space;
  const { energy: e, angularMomentum: l, carter: c, massSquared: m } = constants;
  const p = e * (radius * radius + a * a) - a * l;
  return p * p - radialDelta(space.roots, radius) * ((l - a * e) ** 2 + c + m * radius * radius);
}
