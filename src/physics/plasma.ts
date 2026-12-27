import { chartPrimitives } from "./atlas.ts";
import type { KerrGeometry } from "./geometry.ts";

/**
 * Cold, nonmagnetized test-plasma inputs for a single observing frequency.
 */
export interface Plasma {
  /** Density scale n₀ in cm⁻³; the equatorial density at r₀ is n₀/2. */
  readonly density: number;
  /** Radial scale r₀ in M. */
  readonly radius: number;
  /** Detector frequency in GHz, not angular frequency. */
  readonly frequencyGHz: number;
  /** Peak fractional temperature increase above 100,000 K; zero selects the stationary radial profile. */
  readonly heating: number;
}

/** Separable radial term f_r = amplitude r²/(r² + scaleSquared), normalized by detector frequency². */
export interface PlasmaProfile {
  readonly amplitude: number;
  readonly scaleSquared: number;
}

/** Electron plasma frequency squared per cm⁻³, in Hz²; SI constants from CODATA 2022. */
export const plasmaFrequencySquared =
  (1e6 * 1.602176634e-19 ** 2) / (4 * Math.PI ** 2 * 8.8541878188e-12 * 9.1093837139e-31);

/**
 * Quantize the separable radial coefficients for shared host/GPU propagation.
 *
 * @remarks
 * Requires validated plasma inputs. The amplitude is detector-frequency
 * normalized; quantization alone does not check propagation at the observer.
 */
export function plasmaProfile(plasma: Plasma): PlasmaProfile {
  const scaleSquared = Math.fround(plasma.radius ** 2);
  return {
    amplitude: Math.fround(
      (plasmaFrequencySquared * plasma.density * scaleSquared) / (plasma.frequencyGHz * 1e9) ** 2,
    ),
    scaleSquared,
  };
}

/** Local plasma frequency² / detector frequency² at a regular event. */
export function plasmaCutoff(profile: PlasmaProfile, geometry: KerrGeometry): number {
  const r2 = geometry.point.radius ** 2;
  return (profile.amplitude * r2) / ((r2 + profile.scaleSquared) * geometry.sigma);
}

/** Compact heated annulus and rotating six-fold pattern; frequency is the phase rate in rad/M. */
export interface HeatingProfile {
  readonly inner: number;
  readonly outer: number;
  readonly contrast: number;
  readonly frequency: number;
}

/**
 * Prepare the compact heated annulus, or return `null` when heating is zero.
 *
 * @remarks
 * Requires validated inputs. The sixfold phase rate is `1.5/r₀^(3/2)`;
 * its angular pattern speed is one sixth of that rate. Scene construction
 * checks the annulus location and its conservative timelike bound.
 */
export function heatingProfile(plasma: Plasma): HeatingProfile | null {
  if (plasma.heating === 0) {
    return null;
  }
  return {
    inner: Math.fround(plasma.radius),
    outer: Math.fround(3 * plasma.radius),
    contrast: Math.fround(plasma.heating),
    frequency: Math.fround(1.5 / plasma.radius ** 1.5),
  };
}

/** Local unheated cutoff and the coefficients of T/T₀ at a single observer event. */
export interface DetectorPlasma {
  readonly background: number;
  readonly minimum: number;
  readonly modulation: number;
  /** Sixfold phase in the ingoing chart at zero time in the observer chart. */
  readonly phase: number;
}

/**
 * Prepare the all-phase density bound and the heated launch phase together.
 *
 * @remarks
 * Requires the validated heated annulus outside the ergoregion. A moving
 * observer needs a new result at its next endpoint. The chart shift includes
 * both longitude and null time. The epoch itself is reduced at frame time.
 *
 * @returns Local coefficients or `undefined` for a singular chart conversion.
 */
export function detectorPlasma(
  geometry: KerrGeometry,
  profile: PlasmaProfile,
  heat: HeatingProfile | null,
): DetectorPlasma | undefined {
  const background = plasmaCutoff(profile, geometry);
  const { radius, inclination, azimuth, chart } = geometry.point;
  if (!heat || radius <= heat.inner || radius >= heat.outer) {
    return { background, minimum: 1, modulation: 0, phase: 0 };
  }
  const s = (radius - heat.inner) / (heat.outer - heat.inner);
  const strength = 64 * heat.contrast * (s * (1 - s)) ** 3;
  const harmonic = Math.sin(inclination) ** 6;
  let phase = 6 * azimuth + 2 * Math.PI * s;
  if (chart === "outgoing") {
    const shift = chartPrimitives(geometry.space, radius);
    if (!shift) {
      return undefined;
    }
    phase += 2 * (6 * shift[0] - heat.frequency * shift[1]);
  }
  return {
    background,
    minimum: 1 + 0.5 * strength * (1 - harmonic),
    modulation: strength * harmonic,
    phase,
  };
}

/**
 * Squared refractive index and effective radial amplitude at launch.
 * Evaluate above the validated temperature minimum to retain positive,
 * nearly cut-off momenta before rounding the two outputs to f32.
 */
export function detectorDispersion(
  detector: DetectorPlasma,
  profile: PlasmaProfile,
  heatingPhase: number,
): readonly [indexSquared: number, amplitude: number] {
  const { minimum, modulation, phase, background } = detector;
  const ratio = minimum + modulation * Math.cos(0.5 * (phase - heatingPhase)) ** 2;
  return [(ratio - background) / ratio, profile.amplitude / ratio];
}
