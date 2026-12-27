import { cie1931 } from "../data/cie1931.ts";
import { circularOrbit } from "./circular-orbits.ts";
import type { KerrMetric } from "./geometry.ts";
import type { MotionConstants } from "./motion.ts";
import { boltzmannConstant, planckConstant, speedOfLight } from "./units.ts";
import type { Vec3 } from "./vector.ts";

/**
 * Compute diagonal linear-P3 gains that neutralize a reference blackbody.
 *
 * @remarks
 * Preserves that reference's Y luminance, not every input color's luminance.
 * This camera calibration does not change source temperature or physical redshift.
 *
 * @param temperature - Reference temperature in kelvin, from 2500 through 12000.
 */
export function blackbodyWhiteBalance(temperature: number): Vec3 {
  const xyz = blackbodyXYZ(temperature);
  const [r, g, b] = xyzToLinearRGB(xyz);
  return [
    xyz[1] / (0.82246197 * r + 0.17753803 * g),
    xyz[1] / (0.0331942 * r + 0.9668058 * g),
    xyz[1] / (0.01708263 * r + 0.07239744 * g + 0.91051993 * b),
  ];
}

/**
 * Evaluate Planck spectral radiance per wavelength, in W sr⁻¹ m⁻³.
 *
 * @remarks
 * This is Bλ, not Bν. Extreme otherwise-admissible inputs can still overflow
 * intermediate arithmetic; callers choose the supported spectral range.
 *
 * @param wavelength - Positive finite wavelength in metres.
 * @param temperature - Nonnegative finite temperature in kelvin; zero emits no radiation.
 */
export function planck(wavelength: number, temperature: number): number {
  if (temperature === 0) {
    return 0;
  }
  const h = planckConstant;
  const c = speedOfLight;
  const k = boltzmannConstant;
  return (2 * h * c * c) / (wavelength ** 5 * Math.expm1((h * c) / (wavelength * k * temperature)));
}

// Factor the wavelength-only part of Planck's law out of repeated
// catalogue quadratures. Use hc/(λk) in kelvin. Each XYZ
// coefficient includes 2hc²/λ⁵ and one trapezoidal wavelength weight.
const visibleBand = cie1931.map(([x, y, z], i) => {
  const wavelength = (360 + i) * 1e-9;
  const width = i === 0 || i === cie1931.length - 1 ? 0.5e-9 : 1e-9;
  const scale = (2 * planckConstant * speedOfLight ** 2 * width) / wavelength ** 5;
  const quantumTemperature = (planckConstant * speedOfLight) / (wavelength * boltzmannConstant);
  return { quantumTemperature, x: scale * x, y: scale * y, z: scale * z };
});

/** Integrate a photon occupation against the weighted CIE matching functions. */
function integrateVisible(occupation: (quantumTemperature: number) => number): Vec3 {
  let x = 0;
  let y = 0;
  let z = 0;
  for (const row of visibleBand) {
    const count = occupation(row.quantumTemperature);
    x += count * row.x;
    y += count * row.y;
    z += count * row.z;
  }
  return [x, y, z];
}

/**
 * Integrate a blackbody against the 360–830 nm CIE samples by trapezoidal quadrature.
 *
 * @param temperature - Nonnegative finite temperature in kelvin.
 * @returns Unnormalized XYZ radiance, including the nanometre-to-metre integration factor.
 */
export function blackbodyXYZ(temperature: number): Vec3 {
  if (temperature === 0) {
    return [0, 0, 0];
  }
  return integrateVisible((quantumTemperature) => 1 / Math.expm1(quantumTemperature / temperature));
}

/** Linear sRGB primaries/D65 matrix; the emitted spectrum is not white-balanced. */
export function xyzToLinearRGB([x, y, z]: Vec3): Vec3 {
  return [
    3.2409699419 * x - 1.5373831776 * y - 0.4986107603 * z,
    -0.9692436363 * x + 1.8759675015 * y + 0.0415550574 * z,
    0.0556300797 * x - 0.2039769589 * y + 1.0569715142 * z,
  ];
}

/**
 * Compute observed/emitted frequency for a positive-BL-time circular source.
 *
 * @param photon - Killing constants of a photon normalized to unit detector frequency.
 * @param radius - Positive emitting radius in M.
 * @returns The positive ratio, or `undefined` for an unsupported emitter or emitted energy.
 * Zero and negative Killing energy remain admissible; source-block orientation is not handled here.
 */
export function diskFrequencyRatio(
  space: KerrMetric,
  photon: Pick<MotionConstants, "energy" | "angularMomentum">,
  radius: number,
  direction: 1 | -1,
): number | undefined {
  const emitter = circularOrbit(space, radius, direction);
  if (!emitter) {
    return undefined;
  }
  const energy = emitter.ut * (photon.energy - emitter.omega * photon.angularMomentum);
  return energy > 0 && Number.isFinite(energy) ? 1 / energy : undefined;
}

/**
 * Tabulate CIE-integrated radiance divided by T exp(−Θ/T), normalized to
 * Y(6500 K) = 1 after restoring the factor. Rows are signed linear RGB plus
 * padding. The caller owns the returned storage.
 *
 * @remarks
 * Sample uniformly in log(1 + Θ/T) down to 100 K. The first row is the
 * analytic Rayleigh–Jeans slope at 1/T = 0. Θ = 21,000 K reduces interpolation
 * curvature in the visible band. It is a numerical scale, independent of the
 * light source and the detector white point.
 */
export function createBlackbodyTable(): Float32Array<ArrayBuffer> {
  const size = 512;
  const theta = 21_000;
  const step = Math.log1p(theta / 100) / (size - 1);
  const normalization = blackbodyXYZ(6500)[1];
  const data = new Float32Array(size * 4);
  // In the Rayleigh–Jeans limit the occupation per kelvin tends to λk/(hc).
  const slope = integrateVisible((quantumTemperature) => 1 / quantumTemperature);
  for (let i = 0; i < size; i++) {
    const u = Math.expm1(step * i);
    const temperature = i === 0 ? 0 : theta / u;
    const rgb = xyzToLinearRGB(i === 0 ? slope : blackbodyXYZ(temperature));
    const scale = i === 0 ? normalization : normalization * temperature * Math.exp(-u);
    data.set([rgb[0] / scale, rgb[1] / scale, rgb[2] / scale], i * 4);
  }
  return data;
}
