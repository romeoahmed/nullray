import { chartSign, contract, polarTrig } from "./geometry.ts";
import type { FourVector, KerrGeometry } from "./geometry.ts";
import type { ObserverFrame } from "./observer.ts";
import type { Vec3 } from "./vector.ts";

/** One critical orbit radius in M (including horizon limits) and its apparent direction on the local sky. */
interface CriticalRay {
  readonly radius: number;
  readonly direction: Vec3;
}

/**
 * Construct the exterior vacuum critical curve at a finite observer.
 *
 * @remarks
 * The returned function takes the polar phase in radians. Only this reference
 * uses E = 1. It never steps a ray or queries traced pixels. The caller supplies
 * a future tetrad in the same positive-time exterior as the geometry.
 *
 * @returns A periodic parameterization, or undefined outside a black hole’s exterior.
 */
export function criticalCurve(
  geometry: KerrGeometry,
  frame: ObserverFrame,
): ((phase: number) => CriticalRay) | undefined {
  const { point, sigma, delta, principal, polar, azimuthal } = geometry;
  const { spin, roots } = geometry.space;
  const { radius: r } = point;
  if (roots.kind === "none" || r <= roots.outer) {
    return undefined;
  }
  const sign = chartSign(point.chart);
  const [sine, cosine] = polarTrig(point.inclination);
  const ax = spin * sine;
  const az = spin * cosine;
  const { discriminant: d, outer } = roots;
  const b2 = az * az;
  // Eliminate √K using R = R′ = 0. For d > 0 the reduced function
  // decreases from +∞ to below −1 before s = 5, even on the axis.
  function orbit(projection: number) {
    if (d === 0) {
      // At s = 1 the residual ends at (1 + b²)/2. The missing arc
      // satisfies P(1) = 0, K ≤ 4, joining the outer branch at a triple root.
      if (2 * projection >= 1 + b2) {
        const rootK = (1 + b2) / projection;
        return { s: 1, rootK, factor: (1 - rootK / 2) * (1 + rootK / 2) };
      }
      const w = 1 - projection;
      const s = w + Math.hypot(w, az);
      return { s, rootK: 2 * s, factor: 0 };
    }
    let low = outer;
    let high = 5;
    for (;;) {
      const s = (low + high) / 2;
      if (s === low || s === high) {
        break;
      }
      const ds = (s - 1) ** 2 - d;
      if ((s * s + b2) * (s - 1) > 2 * s * (ds + projection * Math.sqrt(ds))) {
        low = s;
      } else {
        high = s;
      }
    }
    const factor = d / (high - 1) ** 2;
    return { s: high, rootK: 2 * high * Math.sqrt(1 - factor), factor };
  }
  return (phase) => {
    const x = Math.cos(phase);
    const { s, rootK, factor } = orbit(ax * x);
    const scaledL = ax + rootK * x;
    const pTheta = rootK * Math.sin(phase);

    // Factor the double radial zero. The future ray travels from s to r,
    // reversing its radial sign for observers inside the photon region.
    const velocity = (r - s) * Math.sqrt((r - s) ** 2 + 4 * s * (r - 1 + factor));
    // P(r) = r² − s² + 2s(s − 1)(1 − factor), regular even as s → 1.
    const p = (r - 1) * (r + 1) + (s - 1) * (s - 1 - 2 * s * factor);
    const radial =
      sign *
      ((sign * velocity < 0
        ? (rootK * rootK) / (p - sign * velocity)
        : (p + sign * velocity) / delta) -
        1);
    const longitude = scaledL + sign * ax * radial;
    const m = (r * pTheta - sign * az * longitude) / sigma;
    const e = (sign * az * pTheta + r * longitude) / sigma;
    const component = (i: 1 | 2 | 3) =>
      sign * radial * principal[i] + m * polar[i] + e * azimuthal[i];
    const momentum: FourVector = [-1, component(1), component(2), component(3)];
    const time = contract(momentum, frame.velocity);
    return {
      radius: s,
      direction: [
        contract(momentum, frame.radial) / time,
        contract(momentum, frame.polar) / time,
        contract(momentum, frame.azimuthal) / time,
      ],
    };
  };
}
