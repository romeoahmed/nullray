import type { Jet } from "../physics/jet.ts";
import { finite, positiveNormalF32, record } from "./decode.ts";

export const initialJet: Jet = {
  inner: 3,
  outer: 100,
  openingAngle: Math.PI / 18,
  speed: 0.9,
  density: 1e6,
  field: 1000,
  gammaMin: 600,
};

/**
 * Decode jet source fields and quantize geometric controls for GPU use.
 *
 * @returns A source, null for an explicitly disabled jet, or `undefined` for
 * invalid data. Scene construction checks launch placement and spectral scaling.
 */
export function decodeJet(input: unknown): Jet | null | undefined {
  if (input === null) {
    return null;
  }
  if (!record(input)) {
    return undefined;
  }
  const { inner, outer, openingAngle, speed, density, field, gammaMin } = input;
  if (
    !finite(inner) ||
    !finite(outer) ||
    !finite(openingAngle) ||
    !finite(speed) ||
    !finite(density) ||
    !finite(field) ||
    !finite(gammaMin)
  ) {
    return undefined;
  }
  const base = Math.fround(inner);
  const end = Math.fround(outer);
  if (!(
    base > 0 &&
    end > base &&
    positiveNormalF32(base ** 2) &&
    positiveNormalF32(end ** 2) &&
    openingAngle > 0 &&
    openingAngle < Math.PI / 2 &&
    positiveNormalF32((1.5 * end * Math.tan(openingAngle)) ** 2) &&
    positiveNormalF32(speed) &&
    Math.fround(speed) < 1 &&
    density > 0 &&
    field > 0 &&
    gammaMin >= 1 &&
    gammaMin <= 1e6
  )) {
    return undefined;
  }
  return {
    inner: base,
    outer: end,
    openingAngle,
    speed: Math.fround(speed),
    density,
    field,
    gammaMin,
  };
}
