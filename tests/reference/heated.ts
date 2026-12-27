import type { Spacetime } from "../../src/physics/geometry.ts";
import type { HeatingProfile, PlasmaProfile } from "../../src/physics/plasma.ts";
import type { RayPoint } from "../../src/physics/ray-path.ts";

/**
 * First exit of a subextremal exterior ray from the heated annulus.
 *
 * Integrate in Boyer–Lindquist time, which remains monotone through
 * radial turns in these fixtures. Differentiate the scalar Hamiltonian
 * independently of the reduced equations. Reintegrate the last fractional step.
 *
 * @param entry - Recorded event entering from either edge, away from the axis.
 * @param steps - Fixed steps per coordinate time equal to one annulus width.
 */
export function heatedTransit(
  { spin: a, charge: q }: Spacetime,
  profile: PlasmaProfile,
  heat: HeatingProfile,
  entry: RayPoint,
  steps: number,
) {
  if (entry.polarMomentum === null || entry.azimuth === null) {
    throw new Error("Heated-leg reference requires an off-axis event.");
  }
  const sign = entry.chart === "ingoing" ? 1 : -1;
  const root = Math.sqrt(1 - a * a - q * q);
  const delta = (r: number) => r * r - 2 * r + a * a + q * q;
  const sigma = (r: number, theta: number) => r * r + (a * Math.cos(theta)) ** 2;
  const primitive = (r: number) => Math.log((r - 1 - root) / (r - 1 + root)) / (2 * root);
  const tortoise = (r: number) => r + Math.log(delta(r)) + (2 - q * q) * primitive(r);
  // y = (r, θ, φ, t, p_r, p_θ, E, L). Use the BL inverse metric in its square form.
  type State = [number, number, number, number, number, number, number, number];
  const hamiltonian = ([r, theta, phi, time, pr, ptheta, e, l]: State) => {
    const sin = Math.sin(theta);
    const s = (r - heat.inner) / (heat.outer - heat.inner);
    const phase =
      6 * (phi + a * primitive(r)) - heat.frequency * (time + tortoise(r)) + 2 * Math.PI * s;
    const window = s > 0 && s < 1 ? (4 * s * (1 - s)) ** 3 : 0;
    const temperature = 1 + 0.5 * heat.contrast * window * (1 + sin ** 6 * Math.cos(phase));
    const plasma = (profile.amplitude * r * r) / (r * r + profile.scaleSquared) / temperature;
    return (
      (delta(r) * pr * pr +
        ptheta * ptheta +
        (l / sin - a * e * sin) ** 2 -
        ((r * r + a * a) * e - a * l) ** 2 / delta(r) +
        plasma) /
      (2 * sigma(r, theta))
    );
  };
  const r0 = entry.radius;
  const y: State = [
    r0,
    entry.inclination,
    entry.azimuth - sign * a * primitive(r0),
    entry.time - sign * tortoise(r0),
    0,
    entry.polarMomentum,
    entry.energy,
    entry.angularMomentum,
  ];
  const inward = r0 > 0.5 * (heat.outer + heat.inner);
  y[4] = (inward ? 1 : -1) * Math.sqrt((-2 * sigma(r0, y[1]) * hamiltonian(y)) / delta(r0));
  const derivative = (state: State): State => {
    const partial = (index: 0 | 1 | 2 | 3 | 6 | 7) => {
      const offset = 2e-6 * Math.max(1, Math.abs(state[index]));
      const plus: State = [...state],
        minus: State = [...state];
      plus[index] += offset;
      minus[index] -= offset;
      return (hamiltonian(plus) - hamiltonian(minus)) / (2 * offset);
    };
    const [r, theta, , , pr, ptheta] = state;
    const clock = -partial(6);
    if (!(clock > 0)) {
      throw new Error("Reference transit requires forward Boyer–Lindquist time.");
    }
    const divisor = sigma(r, theta) * clock;
    return [
      (delta(r) * pr) / divisor,
      ptheta / divisor,
      partial(7) / clock,
      1,
      -partial(0) / clock,
      -partial(1) / clock,
      partial(3) / clock,
      -partial(2) / clock,
    ];
  };
  const advance = (state: State, rate: State, h: number): State => {
    const next: State = [...state];
    for (const [i, component] of rate.entries()) {
      next[i] = (state[i] ?? NaN) + h * component;
    }
    return next;
  };
  const step = (state: State, dt: number): State => {
    const k1 = derivative(state);
    const k2 = derivative(advance(state, k1, dt / 2));
    const k3 = derivative(advance(state, k2, dt / 2));
    const k4 = derivative(advance(state, k3, dt));
    return advance(
      advance(advance(advance(state, k1, dt / 6), k2, dt / 3), k3, dt / 3),
      k4,
      dt / 6,
    );
  };
  const inside = (radius: number) => radius > heat.inner && radius < heat.outer;
  let state = y;
  const h = -(heat.outer - heat.inner) / steps;
  for (let i = 0; i < 64 * steps; i++) {
    const next = step(state, h);
    if (inside(next[0])) {
      state = next;
      continue;
    }
    let left = 0,
      right = 1;
    for (let j = 0; j < 30; j++) {
      const mid = (left + right) / 2;
      const radius = step(state, mid * h)[0];
      if (inside(radius)) {
        left = mid;
      } else {
        right = mid;
      }
    }
    state = step(state, right * h);
    const exitRadius = state[0];
    return {
      radius: exitRadius,
      inclination: state[1],
      azimuth: state[2] + sign * a * primitive(exitRadius),
      time: state[3] + sign * tortoise(exitRadius),
      polarMomentum: state[5],
      energy: state[6],
      angularMomentum: state[7],
      residual: Math.abs(hamiltonian(state)),
    };
  }
  throw new Error("Heated orbit did not leave the reference interval.");
}
