import { createAtmosphereTable } from "../../src/physics/atmosphere.ts";
import { blackbodyXYZ, xyzToLinearRGB } from "../../src/physics/radiation.ts";
import { boltzmannConstant, planckConstant } from "../../src/physics/units.ts";
import type { equatorialCloud } from "./structure.ts";

/** Page–Thorne (1974), equation 15n: independent closed Kerr expression. */
export function kerrFlux(a: number, inner: number, r: number): number {
  const x = Math.sqrt(r);
  const x0 = Math.sqrt(inner);
  if (a === 0) {
    // Take the Schwarzschild limit analytically to avoid the zero root.
    const t = Math.sqrt(3);
    const integral = x - x0 - (t / 2) * Math.log(((x - t) * (x0 + t)) / ((x + t) * (x0 - t)));
    return (3 * integral) / (8 * Math.PI * x ** 5 * (x * x - 3));
  }
  const roots = [
    2 * Math.cos(Math.acos(a) / 3 - Math.PI / 3),
    2 * Math.cos(Math.acos(a) / 3 + Math.PI / 3),
    -2 * Math.cos(Math.acos(a) / 3),
  ];
  let integral = x - x0 - 1.5 * a * Math.log(x / x0);
  for (const root of roots) {
    const others = roots.filter((value) => value !== root);
    const product = others.reduce((value, other) => value * (root - other), 1);
    integral -= ((3 * (root - a) ** 2) / (root * product)) * Math.log((x - root) / (x0 - root));
  }
  return (3 * integral) / (8 * Math.PI * x ** 4 * (x ** 3 - 3 * x + 2 * a));
}

/**
 * Direct Boyer–Lindquist contraction for an equatorial Kerr inflow.
 * Take A = L − aE from the circular branch, then normalize the velocity
 * with the prescribed inward drift. The test transforms it to each chart.
 */
export function* inflowRays(a: number, edge: number, r: number, drift: number) {
  const orbit = Math.max(r, edge);
  const angular = (Math.sqrt(orbit) - a) / Math.sqrt(1 - 3 / orbit + (2 * a) / orbit ** 1.5);
  const delta = r * (r - 2) + a * a;
  const x = edge / r;
  const radial =
    -Math.sqrt(2 / (3 * edge)) * (x > 1 ? (x - 1) ** 1.5 + drift : drift * Math.sqrt(x));
  const clock = Math.sqrt((r ** 2 + angular ** 2 + (r ** 2 * radial) ** 2 / delta) / delta);
  const phi = (angular + a * clock) / r ** 2;
  const time = clock + a * phi;
  for (const [e, l] of [
    [1, 1],
    [1, -1],
    [0, -2],
    [-0.01, -2],
  ] as const) {
    const b = l - a * e;
    const p = r * r * e - a * b;
    const potential = p * p - delta * (b * b + 0.25);
    if (p > 0 && potential > 0) {
      for (const speed of [-Math.sqrt(potential), Math.sqrt(potential)]) {
        const frequency = e * time - l * phi - (speed * radial) / delta;
        yield { time, radial, phi, delta, e, l, speed, frequency };
      }
    }
  }
}

/** Schwarzschild annulus at 6–14 M with H/r = 0.04 at its widest point. */
function smoothColumn(cells: number, depth: number) {
  // Locate both independent spatial normalizations on a uniform radial grid.
  let peak = 0,
    maximum = 0;
  for (let i = 0; i <= cells; i++) {
    const x = i / cells;
    const r = 6 + 8 * x;
    peak = Math.max(peak, kerrFlux(0, 6, r));
    maximum = Math.max(maximum, 6.75 * x * (1 - x) ** 2 * (6 / r) ** 2);
  }
  function opacity(r: number) {
    const x = (r - 6) / 8;
    return (
      (depth * Math.sqrt(6.75 * x) * (1 - x) * (6 / r) ** 2) /
      (Math.sqrt(2 * Math.PI) * 0.04 * r * maximum)
    );
  }
  return { peak, opacity };
}

/**
 * Direct equatorial column from a static Schwarzschild detector at 5 M.
 * A radial photon has |dr/dλ| = E and εₑ = E / √(1−3/r), so the optical
 * path can be integrated in r without the production geodesic solver.
 * Fixed annulus 6–14 M, peak H/r = 0.04 and a 7000 K unperturbed peak.
 * The optional field supplies pointwise opacity and temperature factors.
 */
export function radialColumn(
  depth: number,
  cells: number,
  cloud?: ReturnType<typeof equatorialCloud>,
) {
  const angular = createAtmosphereTable()[0] ?? NaN;
  const normalization = blackbodyXYZ(6500)[1];
  const energy = Math.sqrt(1 - 2 / 5);
  const { peak, opacity } = smoothColumn(cells, depth);
  let transmission = 1;
  let brightest = 0;
  let radius = 0;
  const rgb = [0, 0, 0];
  for (let i = 0; i < cells; i++) {
    // x = s² removes the square-root singularity in the inner slope.
    const s = (i + 0.5) / cells;
    const x = s * s;
    const r = 6 + 8 * x;
    const f = Math.sqrt(1 - 3 / r);
    const material = cloud?.(r);
    const opticalDepth = (opacity(r) * 16 * s * (material?.opacity ?? 1)) / (cells * f);
    const temperature =
      7000 * (material?.temperature ?? 1) * (f / energy) * (kerrFlux(0, 6, r) / peak) ** 0.25;
    const weight = (-Math.expm1(-opticalDepth) * angular * transmission) / normalization;
    const xyz = blackbodyXYZ(temperature);
    // dr/dλ has constant magnitude. Divide the depth by dr ∝ s for
    // the local rate and omit constants common to every cell.
    const rate = (transmission * Math.exp(-opticalDepth / 2) * xyz[1] * opticalDepth) / s;
    if (rate > brightest) {
      brightest = rate;
      radius = r;
    }
    for (const [channel, value] of xyzToLinearRGB(xyz).entries()) {
      rgb[channel] = (rgb[channel] ?? NaN) + weight * value;
    }
    transmission *= Math.exp(-opticalDepth);
  }
  return { transmission, rgb, radius };
}

/**
 * A 10 GHz ray comoving with the disk at its radial turn. Solve for the
 * turn using the uploaded amplitude, then integrate both legs in radius
 * using the scalar Schwarzschild dispersion relation in binary64.
 */
export function comovingColumn(amplitude: number, cells: number) {
  const energy = Math.sqrt(1 - 2 / 65);
  const cutoff = (r: number) => amplitude / (r * r + 100);
  // Comoving means p = ε u. Hence E and L are the specific Killing
  // constants of the circular orbit multiplied by √χ at the turn.
  let low = 8,
    high = 9;
  for (let i = 0; i < 48; i++) {
    const r = (low + high) / 2;
    if (cutoff(r) * (1 - 2 / r) ** 2 > energy ** 2 * (1 - 3 / r)) {
      low = r;
    } else {
      high = r;
    }
  }
  const turn = (low + high) / 2;
  const angular = (energy * Math.sqrt(turn)) / (1 - 2 / turn);
  const sine = angular / (65 * Math.sqrt(1 - cutoff(65)));
  const { peak, opacity } = smoothColumn(cells, 0.1);
  const quantum = (planckConstant * 1e10) / boltzmannConstant;
  const dr = (14 - turn) / cells;
  let tau = 0,
    brightness = 0;
  for (let i = -cells; i < cells; i++) {
    const r = turn + Math.abs(i + 0.5) * dr;
    const epsilon = (energy - angular / r ** 1.5) / Math.sqrt(1 - 3 / r);
    const speed = Math.sqrt(energy ** 2 - (1 - 2 / r) * (angular ** 2 / r ** 2 + cutoff(r)));
    const path = (Math.sqrt(epsilon ** 2 - cutoff(r)) * dr) / speed;
    const depth = opacity(r) * path;
    const temperature = (7000 * (kerrFlux(0, 6, r) / peak) ** 0.25) / epsilon;
    const source = quantum / Math.expm1(quantum / temperature) / 6500;
    brightness += Math.exp(-tau) * -Math.expm1(-depth) * source;
    tau += depth;
  }
  return { sine, turn, transmission: Math.exp(-tau), brightness: brightness * (1 - cutoff(65)) };
}
