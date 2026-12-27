import type { KerrGeometry } from "../physics/geometry.ts";
import { detectorPlasma, heatingProfile, plasmaProfile } from "../physics/plasma.ts";
import type { DetectorPlasma, HeatingProfile, Plasma, PlasmaProfile } from "../physics/plasma.ts";
import { boltzmannConstant, planckConstant } from "../physics/units.ts";
import type { Result } from "./decode.ts";
import { between, finite, positiveNormalF32, record } from "./decode.ts";

export const initialPlasma: Plasma = { density: 1e12, radius: 10, frequencyGHz: 10, heating: 0 };

/** Quantized propagation, heating and detector coefficients shared by validation and rendering. */
export interface PreparedPlasma {
  readonly input: Plasma;
  readonly profile: PlasmaProfile;
  readonly heat: HeatingProfile | null;
  readonly detector: DetectorPlasma;
  /** hν_o / k_B in kelvin. */
  readonly quantumTemperature: number;
}

/** Prepare the medium and check propagation throughout playback at the observer endpoint. */
export function decodePlasma(
  input: unknown,
  geometry: KerrGeometry,
): Result<PreparedPlasma | null> {
  if (input === null) {
    return { ok: true, value: null };
  }
  const invalid = {
    ok: false,
    error: "Invalid plasma density, radius, heating or observing frequency.",
  } as const;
  if (!record(input)) {
    return invalid;
  }
  const { density, radius, frequencyGHz, heating } = input;
  if (
    !finite(density) ||
    !finite(radius) ||
    !finite(frequencyGHz) ||
    !between(heating, 0, 9) ||
    density <= 0 ||
    radius <= 0 ||
    frequencyGHz <= 0
  ) {
    return invalid;
  }
  const plasma = { density, radius, frequencyGHz, heating: Math.fround(heating) };
  const profile = plasmaProfile(plasma);
  const heat = heatingProfile(plasma);
  const quantumTemperature = Math.fround(
    frequencyGHz * ((1e9 * planckConstant) / boltzmannConstant),
  );
  if (
    !positiveNormalF32(profile.amplitude) ||
    !positiveNormalF32(profile.scaleSquared) ||
    !positiveNormalF32(quantumTemperature) ||
    (heating > 0 && !positiveNormalF32(plasma.heating))
  ) {
    return { ok: false, error: "The plasma coefficients exceed the optical precision range." };
  }
  if (heat) {
    const omega = heat.frequency / 6;
    const a = Math.abs(geometry.space.spin);
    // Lower bound on −g(∂t + Ω∂φ, ∂t + Ω∂φ) over the full annulus.
    const timelikeBound =
      1 -
      2 / heat.inner -
      (4 * a * omega) / heat.inner -
      (heat.outer ** 2 + a * a + (2 * a * a) / heat.inner) * omega * omega;
    if (!(
      heat.inner > 2 &&
      heat.outer > heat.inner &&
      timelikeBound > 0 &&
      positiveNormalF32(heat.outer ** 2 + profile.scaleSquared)
    )) {
      return {
        ok: false,
        error: "The heated annulus must be representable, outside the ergoregion and subluminal.",
      };
    }
  }
  const detector = detectorPlasma(geometry, profile, heat);
  if (!detector || !(Math.fround(detector.background / detector.minimum) < 1)) {
    return {
      ok: false,
      error: "The observing frequency must exceed the local plasma cutoff throughout playback.",
    };
  }
  return { ok: true, value: { input: plasma, profile, heat, detector, quantumTemperature } };
}
