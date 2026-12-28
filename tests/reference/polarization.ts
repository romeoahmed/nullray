import { contract } from "../../src/physics/geometry.ts";
import type { FourVector, KerrGeometry, Spacetime } from "../../src/physics/geometry.ts";

/**
 * Contract the principal tensor and its Hodge dual with a vacuum null tangent.
 *
 * @remarks
 * In KS coordinates, `h = dT ∧ (X dX + Y dY + Z dZ) + a dX ∧ dY`, including
 * nonzero charge. Orientation is ε(T,X,Y,Z) = +1 with signature −+++.
 * This endpoint reference shares production metric helpers; independent
 * connection-based transport is implemented in hamiltonian.ts.
 *
 * @returns Walker–Penrose constants for a parallel-transported unit polarization.
 */
export function walkerPenrose(
  space: Spacetime,
  geometry: KerrGeometry,
  photon: FourVector,
  polarization: FourVector,
) {
  const [x, y, z] = geometry.position;
  const a = space.spin;
  const [t, px, py, pz] = photon;
  const electric: FourVector = [x * px + y * py + z * pz, -x * t + a * py, -y * t - a * px, -z * t];
  // h maps the KS null direction to a multiple of itself: the rank-one metric
  // correction cancels when raising both indices. Its dual has the flat-space form.
  const magnetic: FourVector = [
    a * pz,
    -z * py + y * pz,
    z * px - x * pz,
    -a * t - y * px + x * py,
  ];
  return { real: contract(electric, polarization), imaginary: contract(magnetic, polarization) };
}
