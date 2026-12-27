import { latticeByte, latticeSize } from "../../src/physics/lattice.ts";

const fade = (t: number) => t * t * t * (t * (6 * t - 15) + 10);

/** Ideal quintic lattice interpolant in binary64, before hardware filtering and coordinate rounding. */
export function sampleNoise(x: number, y: number, z: number): number {
  const size = latticeSize;
  const ix = Math.floor(x),
    iy = Math.floor(y),
    iz = Math.floor(z);
  const u = fade(x - ix),
    v = fade(y - iy),
    w = fade(z - iz);
  let sum = 0;
  for (let dz = 0; dz < 2; dz++) {
    for (let dy = 0; dy < 2; dy++) {
      for (let dx = 0; dx < 2; dx++) {
        const index =
          (((iz + dz) & (size - 1)) * size + ((iy + dy) & (size - 1))) * size +
          ((ix + dx) & (size - 1));
        const weight = (dx === 0 ? 1 - u : u) * (dy === 0 ? 1 - v : v) * (dz === 0 ? 1 - w : w);
        sum += (latticeByte(index) / 127.5 - 1) * weight;
      }
    }
  }
  return sum;
}

/**
 * Unfiltered disk at unit structure on a radial equatorial ray, with a 6 M
 * Schwarzschild inner edge. Ingoing null time and longitude are constant
 * along this characteristic. Evaluate every octave in binary64.
 */
export function equatorialCloud(azimuth: number, time: number) {
  const life = 4 * Math.PI * 6 ** 1.5;
  const age = time / life;
  const first = Math.floor(age);
  const fraction = age - first;
  const blend = fraction * fraction * (3 - 2 * fraction);

  function cohort(r: number, index: number) {
    const angle = azimuth + 6 * Math.sqrt(6 / r) - (time - life * index) / r ** 1.5;
    const radius = 4 + 7 * Math.log(r / 6);
    const x = radius * Math.cos(angle);
    const y = radius * Math.sin(angle);
    const offset = 17 * index;
    const coarse = sampleNoise(0.18 * x, 0.18 * y, offset / 4);
    let fine = 0;
    for (let octave = 0; octave < 6; octave++) {
      const scale = 2 ** octave;
      const noise = sampleNoise(scale * x, scale * y, scale * (offset + 0.6 * coarse));
      fine += 0.5 * 0.65 ** octave * noise;
    }
    return { coarse, fine };
  }

  return (r: number) => {
    const a = cohort(r, first);
    const b = cohort(r, first + 1);
    const coarse = (1 - blend) * a.coarse + blend * b.coarse;
    const fine = (1 - blend) * a.fine + blend * b.fine;
    const thickness = 1 + 0.4 * coarse;
    const height = (0.6 * coarse) / thickness;
    return {
      opacity: Math.exp(3 * (coarse + fine) - height ** 2 / 2) / thickness,
      temperature: Math.exp(0.18 * coarse + 0.72 * fine),
    };
  };
}
