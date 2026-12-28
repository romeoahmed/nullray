import { cie1931 } from "../data/cie1931.ts";
import type { Jet } from "./jet.ts";
import { blackbodyXYZ, xyzToLinearRGB } from "./radiation.ts";
import { boltzmannConstant, solarGravitationalRadius, speedOfLight } from "./units.ts";

const pitchSteps = 2048;
const electronSteps = 128;
// The largest dimensionless argument is 5³. The omitted Bessel tail starts at e⁻¹²⁵.
const extent = 5;
const pitchScale = pitchSteps / extent ** 2;

/** Simpson weight on a grid with an even number of intervals. */
function weight(i: number, count: number): number {
  return i === 0 || i === count ? 1 : i % 2 === 0 ? 2 : 4;
}

/**
 * Isotropic pitch average at frequency t^(3/2), divided by √t and normalized
 * to unit area in frequency before division. The low-frequency limit is finite.
 *
 * @remarks
 * Crusius & Schlickeiser's product of K_{1/3} and K_{4/3} avoids a nested
 * pitch integral. Evaluate both K functions by the same cosh quadrature.
 */
function pitchKernel(t: number): number {
  if (t === 0) {
    // 3/(2 ∫F) times 2^(2/3) Γ(2/3) ∫₀^(π/2) sin^(5/3)(α) dα.
    return 1.682493373184857;
  }
  const z = (t * Math.sqrt(t)) / 2;
  const intervals = 64;
  const step = Math.acosh(1 + 56 / z) / intervals;
  let k1 = 0,
    k4 = 0;
  for (let i = 0; i <= intervals; i++) {
    const s = i * step;
    const factor = weight(i, intervals) * Math.exp(-z * Math.cosh(s));
    k1 += factor * Math.cosh(s / 3);
    k4 += factor * Math.cosh((4 * s) / 3);
  }
  k1 *= step / 3;
  k4 *= step / 3;
  return (
    (((27 * Math.sqrt(3)) / (8 * Math.PI)) * z * z * (k4 * k1 - 0.6 * z * (k4 - k1) * (k4 + k1))) /
    Math.sqrt(t)
  );
}

/**
 * Integrate the p = 3 electron distribution after the substitution v = (Xu)³.
 * The second coordinate Y captures Razin suppression. At Y = 0 this also gives
 * the vacuum spectrum. One extra inverse Lorentz factor above the cooling
 * break weighs the vacuum integrand by u^(3/2).
 */
function electronIntegral(kernel: Float64Array, cooled = false): (x: number, y: number) => number {
  const rule = Array.from({ length: electronSteps }, (_, i) => {
    const u = (i + 1) / electronSteps;
    return {
      a: u * u * pitchScale,
      b: pitchScale / u,
      weight: (weight(i + 1, electronSteps) * u ** (cooled ? 4.5 : 3)) / electronSteps,
    };
  });
  return (x, y) => {
    let integral = 0;
    // The endpoint at u = 0 has zero weight even for Y = 0.
    for (const point of rule) {
      const t = x * x * point.a + y * y * point.b;
      if (t >= pitchSteps) {
        continue;
      }
      const i = Math.floor(t);
      const left = kernel[i] ?? NaN;
      const right = kernel[i + 1] ?? NaN;
      integral += point.weight * (left + (right - left) * (t - i));
    }
    return integral;
  };
}

const visibleFrequency = 5e14;
const light = speedOfLight * 100;
const cyclotronPerGauss = 2.799248987e6;
const electronSquared = 2.307077552e-19;
const unitCoefficient =
  ((4 * Math.PI) / 9) *
  ((electronSquared * cyclotronPerGauss) / (1.5 * light)) *
  (solarGravitationalRadius * 100);
const visibleNormalization = (1e-3 * visibleFrequency) / blackbodyXYZ(6500)[1];

/** Source parameters that rescale the universal synchrotron table at each emission event. */
export interface JetSpectrum {
  readonly band: "visible" | "radio";
  readonly logScale: number;
  /** Log of one gravitational time divided by t_syn(γ_min) at the reference field. */
  readonly logCooling: number;
  readonly amplitude: number;
}

/**
 * Factor emission into a dimensionless shape, frequency shift and normalization.
 * Path length uses the same nominal solar mass as the thermal disk. Monochrome
 * intensity uses the Rayleigh–Jeans reference at 6500 K, in cgs units.
 */
export function jetSpectrum(jet: Jet, massSolar: number, frequencyGHz?: number): JetSpectrum {
  const frequency = frequencyGHz === undefined ? visibleFrequency : frequencyGHz * 1e9;
  const normalization =
    frequencyGHz === undefined
      ? visibleNormalization
      : (light / frequency) ** 2 / (2 * (boltzmannConstant * 1e7) * 6500);
  const critical = 1.5 * cyclotronPerGauss * jet.field * jet.gammaMin ** 2;
  return {
    band: frequencyGHz === undefined ? "visible" : "radio",
    logScale: Math.fround(Math.log(frequency / critical)),
    // Isotropic synchrotron loss time ≈ 7.75e8 / (B[G]² γ) seconds.
    logCooling:
      Math.log(massSolar) +
      2 * Math.log(jet.field) +
      Math.log(((solarGravitationalRadius / speedOfLight) * jet.gammaMin) / 7.75e8),
    amplitude: Math.fround(unitCoefficient * jet.density * massSolar * jet.field * normalization),
  };
}

/** RGB samples in vacuum or samples along each axis of the scalar plasma table. */
export const jetTableSize = 256;

/**
 * Tabulate a band once, independently of the scene. The caller owns the data.
 * Visible rows are linear RGB. Radio rows hold log integrals at fixed Y, with
 * increasing X along each row. The shader restores the analytic factor X⁴/x.
 */
export function createJetTable(band: JetSpectrum["band"]): Float32Array<ArrayBuffer> {
  const kernel = Float64Array.from({ length: pitchSteps + 1 }, (_, i) =>
    pitchKernel(i / pitchScale),
  );
  const integral = electronIntegral(kernel);
  if (band === "radio") {
    const step = extent / (jetTableSize - 1);
    const table = new Float32Array(jetTableSize ** 2);
    for (let row = 0; row < jetTableSize; row++) {
      for (let column = 0; column < jetTableSize; column++) {
        const value = integral(column * step, row * step);
        // Keep log interpolation finite in the discarded exponential tail.
        table[row * jetTableSize + column] = value > 0 ? Math.log(value) : -(extent ** 3);
      }
    }
    return table;
  }

  // Each half holds the spectrum for one slope. Their difference
  // replaces just the electrons above the local cooling break.
  const table = new Float32Array(jetTableSize * 6);
  visibleSpectrum(table, integral);
  visibleSpectrum(table.subarray(jetTableSize * 3), electronIntegral(kernel, true));
  return table;
}

function visibleSpectrum(table: Float32Array, integral: ReturnType<typeof electronIntegral>) {
  // Resolve the vacuum edge once for all wavelengths of the color integral.
  const count = 1024;
  const edge = Float64Array.from({ length: count + 1 }, (_, i) =>
    integral((extent * i) / count, 0),
  );
  const cumulative = (x: number) => {
    const root = Math.cbrt(x);
    const t = (root * count) / extent;
    const i = Math.min(Math.floor(t), count - 1);
    const left = edge[i] ?? NaN,
      right = edge[i + 1] ?? NaN;
    return x * root * (left + (right - left) * (t - i));
  };
  // At ln x = 4 even the reddest wavelength is beyond 39 critical
  // frequencies. Both slopes have reached their power-law asymptotes.
  for (let row = 0; row < jetTableSize; row++) {
    const ratio = Math.exp(-10 + (14 * row) / (jetTableSize - 1));
    let x = 0,
      y = 0,
      z = 0;
    for (const [i, match] of cie1931.entries()) {
      const wavelength = 360 + i;
      const frequency = (speedOfLight * 1e9) / wavelength;
      const end = i === 0 || i === cie1931.length - 1 ? 0.5 : 1;
      const factor =
        (end / (wavelength * ratio)) * cumulative((frequency / visibleFrequency) * ratio);
      x += factor * match[0];
      y += factor * match[1];
      z += factor * match[2];
    }
    table.set(xyzToLinearRGB([x, y, z]), row * 3);
  }
}
