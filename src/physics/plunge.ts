import type { KerrMetric } from "./geometry.ts";

/** Inward ISCO drift as a fraction of √(2 / (3 r_ISCO)). */
export const inflowFraction = 0.02;

/**
 * Integrate the ingoing time and longitude travelled from the Kerr ISCO.
 *
 * @remarks
 * The annulus is in vacuum, uncharged and strictly outside the outer horizon.
 * Each entry holds (Δw, Δψ) on the positive side followed by the same pair
 * on the negative side. Positive inward distance is uniform in the table.
 * The two sides share the inward radial drift and reverse the Killing data.
 */
export function plungeStreamlines(space: KerrMetric, edge: number, inner: number, size: number) {
  const a = space.spin;
  const angular = edge / Math.sqrt(3);
  const speed = Math.sqrt(2 / (3 * edge));
  const step = (edge - inner) / (size - 1);
  function rates(index: number) {
    const r = edge - step * index;
    const delta = (r - 1) ** 2 - space.roots.discriminant;
    const inward = speed * (inflowFraction + ((edge - r) / r) ** 1.5);
    const x = r * r * inward;
    const mass = r * r + angular * angular;
    const sum = Math.sqrt(x * x + delta * mass) + x;
    // Rationalize the difference of the two radial terms on side +1.
    const forward = mass / sum;
    const reverse = sum / delta;
    return [
      (a * angular + (r * r + a * a) * forward) / x,
      (angular + a * forward) / x,
      -(a * angular + (r * r + a * a) * reverse) / x,
      -(angular + a * reverse) / x,
    ];
  }
  const table = new Float32Array(size * 4);
  const total = new Float64Array(4);
  let left = rates(0);
  for (let i = 1; i < size; i++) {
    const midpoint = rates(i - 0.5);
    const right = rates(i);
    for (const [k, value] of total.entries()) {
      total[k] =
        value + (step / 6) * ((left[k] ?? NaN) + 4 * (midpoint[k] ?? NaN) + (right[k] ?? NaN));
    }
    table.set(total, i * 4);
    left = right;
  }
  return table;
}
