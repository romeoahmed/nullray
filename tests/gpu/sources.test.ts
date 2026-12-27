import { expect } from "vitest";

import { sampleCounts, sampleOffset } from "../../src/gpu/imaging/sampling.ts";
import { createSkyTexture } from "../../src/gpu/sources/sky.ts";
import { createStructureField } from "../../src/gpu/sources/structure.ts";
import radiation from "../../src/gpu/wgsl/imaging/radiation.wgsl?raw";
import fold from "../../src/gpu/wgsl/sources/fold.wgsl?raw";
import stellar from "../../src/gpu/wgsl/sources/stars.wgsl?raw";
import { blackbodyXYZ, createBlackbodyTable, xyzToLinearRGB } from "../../src/physics/radiation.ts";
import type { Star } from "../../src/physics/sky.ts";
import { createStarTree } from "../../src/physics/stars.ts";
import { createSkyMap, cubeTexelSolidAngle } from "../reference/sky.ts";
import { readPixels, test, computeReadback } from "./compute.ts";

test("stellar tree queries preserve repeated sources, nearly rank-one images and rotated fold tails", async () => {
  const catalogue: Star[] = Array.from({ length: 97 }, (_, index) => {
    const x = ((index % 13) - 6) * 0.002;
    const y = (Math.floor(index / 13) - 3) * 0.003;
    return {
      direction: [x, y, Math.sqrt(1 - x * x - y * y)],
      temperature: 6500,
      flux: (index + 1) * 1e-12,
    };
  });
  catalogue.push(
    ...Array.from({ length: 9 }, () => ({
      direction: [0, 0, 1] as const,
      temperature: 6500,
      flux: 1e-10,
    })),
  );
  catalogue.push({ direction: [0, 0, -1], temperature: 6500, flux: 1e-5 });
  // The two equatorial stars are equally bright. The one at +x also has
  // companions too faint to affect it individually in f32.
  const companions = 256;
  const primary: Star = { direction: [1, 0, 0], temperature: 6500, flux: 2 ** -20 };
  catalogue.push(primary, { ...primary, direction: [-1, 0, 0] });
  for (let i = 0; i < companions; i++) {
    catalogue.push({ ...primary, flux: primary.flux * 2 ** -25 });
  }
  const footprints = new Float32Array([
    0.01, 0, 0, 0.02, 0.03, 0.03, 0.02, 0.020001, 0.001, 0.0002, -0.0003, 0.002,
  ]);
  const normalization = blackbodyXYZ(6500)[1];
  const spectrum = xyzToLinearRGB(blackbodyXYZ(6500)).map((value) => value / normalization);
  const tree = createStarTree(catalogue);
  const result = await computeReadback(
    `${radiation}\n${fold}\n${stellar}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
      var beam = StellarBeam();
      beam.n = vec3f(0, 0, 1);
      beam.east = vec3f(1, 0, 0);
      beam.north = vec3f(0, 1, 0);
      if (id.x < arrayLength(&input)) {
        beam.x = input[id.x].xy;
        beam.y = input[id.x].zw;
      } else if (id.x > arrayLength(&input)) {
        let side = select(-1.0, 1.0, id.x == arrayLength(&input) + 1u);
        beam.n = vec3f(side, 0, 0);
        beam.east = vec3f(0, side, 0);
        beam.north = vec3f(0, 0, 1);
      } else {
        // The pole lies just outside a box clipped before rotating the residuals.
        let sine = 510e-6;
        let cosine = sqrt(1 - sine * sine);
        beam.n = vec3f(sine, 0, cosine);
        beam.east = vec3f(cosine, 0, -sine);
        beam.fold = StellarFold(vec2f(100e-6, 0), vec2f(0), vec2f(6e-6, 0.06e-6));
      }
      output[id.x] = stellar_radiance(beam, 1, StellarAxis());
    }`,
    footprints,
    footprints.length + 12,
    footprints.length / 4 + 3,
    [createBlackbodyTable()],
    "probe",
    (device) => {
      const buffer = device.createBuffer({
        size: tree.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
      });
      device.queue.writeBuffer(buffer, 0, tree);
      return { entries: [{ binding: 18, resource: { buffer } }], dispose: () => buffer.destroy() };
    },
  );
  for (let index = 0; index < footprints.length; index += 4) {
    const [xx = NaN, xy = NaN, yx = NaN, yy = NaN] = footprints.slice(index, index + 4);
    const cxx = 0.4225 * (xx * xx + yx * yx) + 1e-12;
    const cyy = 0.4225 * (xy * xy + yy * yy) + 1e-12;
    const cxy = 0.4225 * (xx * xy + yx * yy);
    // Compare the stable f32 form with a direct binary64 inverse on this near-singular fixture.
    const determinant = cxx * cyy - cxy * cxy;
    let flux = 0;
    for (const star of catalogue) {
      const norm = Math.hypot(...star.direction);
      const [x, y, z] = star.direction.map((value) => Math.fround(value / norm));
      if (x === undefined || y === undefined || z === undefined || z <= 0) {
        continue;
      }
      const squared = (cyy * x * x - 2 * cxy * x * y + cxx * y * y) / determinant;
      if (squared <= 16) {
        flux +=
          (Math.fround(star.flux) * Math.exp(-0.5 * squared)) /
          (2 * Math.PI * Math.sqrt(determinant));
      }
    }
    expect(result[index + 3]).toBe(1);
    for (let channel = 0; channel < 3; channel++) {
      const expected = flux * (spectrum[channel] ?? NaN);
      expect(Math.abs((result[index + channel] ?? NaN) / expected - 1)).toBeLessThan(0.006);
    }
  }
  // Equal spectra and footprints cancel in the ratio, including table error.
  const cluster = result[footprints.length + 5] ?? NaN;
  const isolated = result[footprints.length + 9] ?? NaN;
  expect(Math.abs(cluster / isolated - (1 + companions * 2 ** -25))).toBeLessThan(3e-7);

  // Only the repeated sources and the grid center reach this fold. Integrate
  // their original Gaussian after marginalizing over the 100σ linear axis.
  const step = 1 / 64;
  let response = 0;
  for (let i = 0; i < 512; i++) {
    const v = (i + 0.5) * step - 4;
    const squared = v * v + (510 + 6 * v * v) ** 2 / 10001 + (0.06 * v * v) ** 2;
    response += Math.exp(-0.5 * squared);
  }
  const flux = catalogue.reduce(
    (total, star) => total + (star.direction[2] === 1 ? star.flux : 0),
    0,
  );
  const expected =
    (flux * response * step * (spectrum[1] ?? NaN)) /
    ((2 * Math.PI) ** 1.5 * Math.sqrt(10001) * 1e-12);
  // The 4σ clipping in the rotated chart removes 0.55% of this faint tail.
  expect(Math.abs((result[footprints.length + 1] ?? NaN) / expected - 1)).toBeLessThan(0.008);
});

test("both arms of a translated, rotated stellar fold retain flux and centroid across the caustic", async () => {
  // Tangent coordinates in intrinsic source widths. Integrate an 11×11
  // detector region at the same angular scale in every case.
  const sources = [-2, 0, 2, 8];
  const samples = sampleCounts.photograph;
  const area = 11 ** 2;
  const offsets = Array.from({ length: samples }, (_, i) => sampleOffset("photograph", i));
  const density = await computeReadback(
    `${fold}
    @group(0) @binding(0) var<storage, read> jitter: array<vec2f>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(64) fn probe(@builtin(global_invocation_id) id: vec3u) {
      let index = id.x / arrayLength(&jitter);
      let source = array<f32, ${sources.length}>(${sources.join(", ")})[index / ${area}u];
      let point = vec2f(f32(index % 11u) - 5.15, f32((index / 11u) % 11u) - 5.3)
        + jitter[id.x % arrayLength(&jitter)];
      let uv = vec2f(dot(point,vec2f(0.8,0.6)),dot(point,vec2f(-0.6,0.8)));
      // α = 250u, β = 16v². The detector basis is rotated by atan(3/4).
      let fold = stellar_fold(1e-6 * vec2f(200, -19.2 * uv.y), 1e-6 * vec2f(150, 25.6 * uv.y),
        vec2f(0,11.52e-6), vec2f(0,-15.36e-6), vec2f(0,20.48e-6));
      if (any(fold.bend != vec2f(0))) {
        let displacement = 1e-6 * vec2f(-250 * uv.x, source - 16 * uv.y * uv.y);
        output[id.x] = 250e-12 * fold_weight(fold, displacement);
      }
    }`,
    new Float32Array(offsets.flat()),
    area * sources.length * samples,
    (area * sources.length * samples) / 64,
  );
  for (const [i, source] of sources.entries()) {
    // The normalized detector PSF preserves total flux. Integrate the
    // unblurred finite source directly after removing the linear u axis.
    let expected = 0;
    for (let j = 0; j < 4096; j++) {
      const v = (j + 0.5) / 4096;
      expected +=
        (2 * Math.exp(-0.5 * (16 * v * v - source) ** 2)) / (4096 * Math.sqrt(2 * Math.PI));
    }
    let total = 0,
      mx = 0,
      my = 0;
    for (let j = 0; j < area * samples; j++) {
      const light = (density[i * area * samples + j] ?? NaN) / samples;
      const pixel = Math.floor(j / samples);
      total += light;
      mx += light * ((pixel % 11) - 5.15);
      my += light * (Math.floor(pixel / 11) - 5.3);
    }
    expect(Math.abs(total / expected - 1)).toBeLessThan(0.002);
    expect(Math.hypot(mx, my) / total).toBeLessThan(0.001);
  }
});

test("an oblique fold resolves the narrow brightness peak inside one detector pixel", async () => {
  // In intrinsic source widths α = 250(u + 20v), β = 3v². The source
  // crosses the pixel at u = −7 near v = 0.35, between coarse PSF nodes.
  const offsets = Array.from({ length: sampleCounts.photograph }, (_, i) =>
    sampleOffset("photograph", i),
  );
  const density = await computeReadback(
    `${fold}
    @group(0) @binding(0) var<storage, read> jitter: array<vec2f>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(64) fn probe(@builtin(global_invocation_id) id: vec3u) {
      let p = vec2f(-7, 0) + jitter[id.x];
      let f = stellar_fold(vec2f(250e-6, 0), 1e-6 * vec2f(5000, 6 * p.y),
        vec2f(0), vec2f(0), vec2f(0, 6e-6));
      let displacement = -1e-6 * vec2f(250 * (p.x + 20 * p.y), 3 * p.y * p.y);
      if (any(f.bend != vec2f(0))) {
        output[id.x] = 250e-12 * fold_weight(f, displacement);
      }
    }`,
    new Float32Array(offsets.flat()),
    offsets.length,
    1,
  );
  // Integrate the original source in image coordinates. Convolution along
  // u adds 1/250² to the PSF variance. Use direct midpoints along v.
  const psf = 0.65;
  const variance = psf ** 2 + 1 / 250 ** 2;
  const step = 1 / 128;
  let worst = 0;
  for (const [index, [dx, dy]] of offsets.entries()) {
    let sum = 0;
    for (let i = 0; i < 256; i++) {
      const v = (i + 0.5) * step - 1;
      const residual = (dx - 7 + 20 * v) ** 2 / variance + ((dy - v) / psf) ** 2 + (3 * v * v) ** 2;
      sum += Math.exp(-0.5 * residual);
    }
    const reference = (sum * step) / ((2 * Math.PI) ** 1.5 * psf * Math.sqrt(variance));
    worst = Math.max(worst, Math.abs((density[index] ?? NaN) / reference - 1));
  }
  expect(worst).toBeLessThan(0.0002);
});

test.for([1, 64])(
  "GPU spectral cube at face size %s agrees with an independent source and conserves mip flux",
  async (size, { device }) => {
    using owned = new DisposableStack();
    const field = owned.adopt(createStructureField(device), (value) => value.dispose());
    const texture = owned.adopt(await createSkyTexture(device, field, size), (value) =>
      value.destroy(),
    );
    const reference = createSkyMap(size);
    let initialFlux: readonly number[] | undefined;
    for (const [mip, level] of reference.entries()) {
      const flux = [0, 0, 0];
      let worst = { face: 0, pixel: 0, channel: 0, actual: 0, expected: 0, ratio: 0 };
      // Read all faces together; each copy uses an independent staging buffer.
      // oxlint-disable-next-line no-await-in-loop
      const faces = await Promise.all(
        Array.from({ length: 6 }, (_, face) => readPixels(device, texture, mip, face)),
      );
      for (const [face, pixels] of faces.entries()) {
        expect(pixels.every(Number.isFinite)).toBe(true);
        for (let pixel = 0; pixel < level.size ** 2; pixel++) {
          const area = cubeTexelSolidAngle(
            level.size,
            pixel % level.size,
            Math.floor(pixel / level.size),
          );
          for (let channel = 0; channel < 3; channel++) {
            const actual = pixels[pixel * 4 + channel] ?? NaN;
            const expected = level.data[(face * level.size ** 2 + pixel) * 4 + channel] ?? NaN;
            // f32 source arithmetic and f16 storage perturb the binary64 procedural reference.
            const difference = Math.abs(actual - expected);
            const ratio = difference / (0.01 * Math.abs(expected) + 2e-5);
            if (ratio > worst.ratio) {
              worst = { face, pixel, channel, actual, expected, ratio };
            }
            flux[channel] = (flux[channel] ?? 0) + actual * area;
          }
        }
      }
      expect(worst.ratio, `mip ${mip}, worst sample ${JSON.stringify(worst)}`).toBeLessThan(1);
      initialFlux ??= flux;
      for (const [channel, value] of flux.entries()) {
        // Allow the compared mip integrals' separate f16 storage roundings in this tolerance.
        expect(Math.abs(value / (initialFlux[channel] ?? NaN) - 1)).toBeLessThan(0.001);
      }
    }
  },
);
