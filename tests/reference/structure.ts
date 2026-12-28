import { latticeByte, latticeSize } from "../../src/physics/lattice.ts";

const fade = (t: number) => t * t * t * (t * (6 * t - 15) + 10);

/** Ideal quintic lattice interpolant in binary64, before hardware filtering and coordinate rounding. */
export function sampleNoise(x: number, y: number, z: number, channel = 0): number {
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
        sum += (latticeByte(index + channel * size ** 3) / 127.5 - 1) * weight;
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
  const life = 2 * Math.PI * 6 ** 1.5;
  function cohort(r: number, index: number) {
    const angle =
      3.2 * Math.sqrt(6 / r) + 4 * Math.PI * (6 / r) ** 3 - (time + life * (4 - index)) / r ** 1.5;
    const radius = 6 + 10.5 * Math.log(r / 6);
    const x = radius * Math.cos(azimuth + angle);
    const y = radius * Math.sin(azimuth + angle);
    const dx = 0.1875 * radius * Math.cos(azimuth + angle / 2);
    const dy = 0.1875 * radius * Math.sin(azimuth + angle / 2);
    const offset = 17 * index;
    const warp = sampleNoise(dx, dy, offset / 4);
    const heat = sampleNoise(dx, dy, offset / 4, 1);
    let red = 0;
    let green = 0;
    for (let octave = 0; octave < 6; octave++) {
      const scale = 2 ** octave;
      const z = scale * (offset + 0.6 * warp);
      const weight = 0.5 * 0.72 ** octave;
      red += weight * sampleNoise(scale * (x + 0.85 * warp), scale * (y + 0.85 * heat), z);
      green += weight * sampleNoise(scale * (x + 0.85 * warp), scale * (y + 0.85 * heat), z, 1);
    }
    return {
      warp,
      logDensity: 2.4 * (warp + red),
      logTemperature: 0.17 * heat - 0.07 * warp + 0.4 * red + 0.56 * green,
    };
  }

  return (r: number) => {
    const age = time / life + 4 * (1 - (6 / r) ** 1.5);
    const first = Math.floor(age);
    const u = age - first;
    const b = u * u * (3 - 2 * u);
    const a = 1 - b;
    const gain = Math.sqrt(26 / 35) / Math.hypot(a, b);
    const left = cohort(r, first);
    const right = cohort(r, first + 1);
    const warp = a * left.warp + b * right.warp;
    const thickness = 1 + 0.4 * warp;
    const height = (0.6 * warp) / thickness;
    const vertical = Math.exp(-(height ** 2) / 2);
    const density = Math.exp(gain * (a * left.logDensity + b * right.logDensity));
    const temperature = Math.exp(gain * (a * left.logTemperature + b * right.logTemperature));
    return {
      opacity: (density * vertical) / thickness,
      temperature: temperature * ((1 + vertical) / 2) ** 0.25,
    };
  };
}
