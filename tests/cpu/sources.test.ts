import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import * as fc from "fast-check";
import { describe, expect, test } from "vitest";

import { brightStars } from "../../src/data/bright-stars.ts";
import { cie1931 } from "../../src/data/cie1931.ts";
import { chartPrimitives } from "../../src/physics/atlas.ts";
import { createAtmosphereTable } from "../../src/physics/atmosphere.ts";
import { circularOrbit, isco } from "../../src/physics/circular-orbits.ts";
import {
  createDiskProfile,
  diskColumnNormalization,
  matchingAccretionRate,
  steadyTemperature,
} from "../../src/physics/disk.ts";
import { kerrMetric } from "../../src/physics/geometry.ts";
import { blackbodyWhiteBalance, blackbodyXYZ } from "../../src/physics/radiation.ts";
import { createStars, decodeFaintStars } from "../../src/physics/sky.ts";
import {
  boltzmannConstant as k,
  planckConstant as h,
  speedOfLight as c,
} from "../../src/physics/units.ts";
import { kerrFlux } from "../reference/disk.ts";
import { symmetric } from "./arbitraries.ts";

describe("Charged thermal disks", () => {
  test("the zero-torque profile sets a one-face flux and a mass-dependent effective temperature", () => {
    const space = kerrMetric({ spin: 0, charge: 0 });
    expect(circularOrbit(space, 6, 1)?.ut).toBeCloseTo(Math.SQRT2, 12);
    const disk = createDiskProfile(space, 6, 14);
    const peak = steadyTemperature(disk, 10, 1e14);
    expect(peak / 1_775_735).toBeCloseTo(1, 5);
    expect(steadyTemperature(disk, 40, 1e14)).toBeCloseTo(peak / 2, 8);
    expect(steadyTemperature(disk, 10, 16e14)).toBeCloseTo(peak * 2, 8);
    expect(matchingAccretionRate(disk, 40, peak) / 1e14).toBeCloseTo(16, 10);
    const outer = 4e6;
    const far = createDiskProfile(space, 1e6, outer);
    const newtonian = (3 / (8 * Math.PI * outer ** 3)) * (1 - Math.sqrt(far.inner / outer));
    expect(Math.abs((far.flux.at(-1) ?? NaN) / newtonian - 1)).toBeLessThan(1e-6);

    // The uploaded angular distribution integrates to the same flux.
    const angular = createAtmosphereTable();
    const n = angular.length / 4 - 1;
    let face = 0;
    for (let i = 0; i <= n; i++) {
      face += ((i === n ? 1 : 2) * (i / n) * (angular[4 * i] ?? NaN)) / n;
    }
    expect(Math.abs(face - 1)).toBeLessThan(5e-6);
  });
  test("opposite inflows cancel in Boyer–Lindquist time and longitude", () => {
    for (const spin of [-0.998, 0, 0.998]) {
      const space = kerrMetric({ spin, charge: 0 });
      const edge = isco(space, 1);
      expect.assert(edge !== null && space.roots.kind !== "none");
      const plungeEdge = 0.95 * space.roots.outer + 0.05 * edge;
      const { streamlines } = createDiskProfile(space, edge, 48, { plungeEdge });
      const start = chartPrimitives(space, edge);
      expect.assert(streamlines && start);
      if (spin === 0) {
        // With x = √(6/r − 1), integrate 2√3 x/(x³ + 0.02) from the ISCO to r = 2.2 M.
        expect(streamlines.at(-3)).toBeCloseTo(12.80162538553611, 5);
      }
      let time = 0,
        angle = 0;
      for (let i = 0; i < streamlines.length; i += 4) {
        const r = edge + ((plungeEdge - edge) * i) / (streamlines.length - 4);
        const shift = chartPrimitives(space, r);
        expect.assert(shift);
        const [w = NaN, psi = NaN, reverseW = NaN, reversePsi = NaN] = streamlines.subarray(
          i,
          i + 4,
        );
        // Only the ingoing chart shifts remain in the sum of the two flows.
        time = Math.max(time, Math.abs(w + reverseW - 2 * (shift[1] - start[1])));
        angle = Math.max(angle, Math.abs(psi + reversePsi - 2 * (shift[0] - start[0])));
      }
      expect(time).toBeLessThan(3e-5);
      expect(angle).toBeLessThan(6e-6);
    }
  });

  test("the charged prograde throat resolves the marginal orbit above the outer horizon", () => {
    const space = kerrMetric({ spin: Math.fround(0.96), charge: Math.fround(0.28) });
    // Bisection on the expanded cubic + 8a(r−q²)^(3/2) with 65 decimal digits,
    // using the exact lifted binary32 inputs. The stable branch lies near r = 1.
    expect(isco(space, 1)).toBeCloseTo(1.0044747337443012, 13);
    const opposite = kerrMetric({ ...space, spin: -space.spin });
    expect(isco(opposite, -1)).toBe(isco(space, 1));
  });
  test("tapered disk columns retain their peak optical depth for compact and extended annuli", () => {
    for (const outer of [6.01, 14, 36, 1000]) {
      const scale = diskColumnNormalization(6, outer);
      let peak = 0;
      let minimum = 1;
      // Uniform source-coordinate sampling supplies an independent maximum estimate.
      for (let index = 0; index <= 10000; index++) {
        const x = index / 10000;
        const r = 6 + (outer - 6) * x;
        const depth = scale * 6.75 * x * (1 - x) ** 2 * (6 / r) ** 2;
        minimum = Math.min(minimum, depth);
        peak = Math.max(peak, depth);
      }
      expect(minimum).toBeGreaterThanOrEqual(0);
      expect(peak).toBeLessThanOrEqual(1 + 1e-12);
      expect(peak).toBeGreaterThan(0.9999);
    }
  });
  test("disk flux matches the independent closed Kerr profile across both spin signs", async () => {
    await fc.assert(
      fc.property(symmetric(0.99), (spin) => {
        const space = kerrMetric({ spin, charge: 0 });
        const inner = isco(space, 1);
        expect.assert(inner !== null);
        const { flux } = createDiskProfile(space, inner, 64);
        expect(flux[0]).toBe(0);
        let worst = 0;
        for (const [index, value] of flux.entries()) {
          const r = inner * (64 / inner) ** ((index / (flux.length - 1)) ** 2);
          worst = Math.max(worst, Math.abs(value - kerrFlux(spin, inner, r)));
        }
        // Normalize by the peak since the zero-torque edge has vanishing flux.
        expect(worst / Math.max(...flux)).toBeLessThan(1e-10);
      }),
      { examples: [[-0.9], [0], [0.99]] },
    );
  });

  test("charged neutral-emitter profiles converge under radial grid refinement", () => {
    for (const space of [
      { spin: 0, charge: 0.9 },
      { spin: 0.7, charge: 0.2 },
      { spin: Math.fround(0.96), charge: Math.fround(0.28) },
      { spin: -0.7, charge: 0.5 },
    ].map(kerrMetric)) {
      const inner = isco(space, 1);
      expect.assert(inner !== null);
      const coarse = createDiskProfile(space, inner, 64, { size: 257 });
      const fine = createDiskProfile(space, inner, 64, { size: 513 });
      const peak = Math.max(...fine.flux);
      for (let index = 0; index < coarse.flux.length; index++) {
        expect(
          Math.abs((coarse.flux[index] ?? Number.NaN) - (fine.flux[2 * index] ?? Number.NaN)),
        ).toBeLessThan(peak * 1e-6);
      }
    }
  });
});

describe("Spectral transfer", () => {
  test("CIE luminance at the shifted temperature agrees with transport per frequency", async () => {
    expect(blackbodyXYZ(0)).toEqual([0, 0, 0]);
    await fc.assert(
      fc.property(
        fc.double({ min: 0.3, max: 3, noNaN: true }),
        fc.double({ min: 2500, max: 30000, noNaN: true }),
        (g, temperature) => {
          // Integrate g³ Bν(ν/g, T) with the frequency-to-wavelength Jacobian.
          let luminance = 0;
          for (const [i, [, y]] of cie1931.entries()) {
            const wavelength = (360 + i) * 1e-9;
            const emitted = c / (g * wavelength);
            const radiance =
              (2 * h * emitted ** 3) / (c ** 2 * Math.expm1((h * emitted) / (k * temperature)));
            const width = i === 0 || i === 470 ? 0.5e-9 : 1e-9;
            luminance += g ** 3 * radiance * (c / wavelength ** 2) * y * width;
          }
          expect(blackbodyXYZ(g * temperature)[1] / luminance).toBeCloseTo(1, 12);
        },
      ),
    );
  });

  test("white balance neutralizes the Planckian color at its original luminance", () => {
    const xyz = blackbodyXYZ(6500);
    const sum = xyz[0] + xyz[1] + xyz[2];
    expect(xyz[0] / sum).toBeCloseTo(0.3135, 3);
    expect(xyz[1] / sum).toBeCloseTo(0.3236, 3);
    for (const temperature of [2500, 5000, 12000]) {
      // Direct XYZ to linear Display P3 (D65), independent of the working sRGB conversion.
      const [x, y, z] = blackbodyXYZ(temperature);
      const p3 = [
        2.4934969119 * x - 0.9313836179 * y - 0.4027107845 * z,
        -0.8294889696 * x + 1.7626640603 * y + 0.0236246858 * z,
        0.0358458302 * x - 0.0761723893 * y + 0.956884524 * z,
      ];
      const gains = blackbodyWhiteBalance(temperature);
      for (const [channel, value] of p3.entries()) {
        expect(Math.abs((value * (gains[channel] ?? NaN)) / y - 1)).toBeLessThan(5e-8);
      }
    }
  });
});

test("HYG 4.4 retains corrected source IDs, photometry, and the pinned faint subset", () => {
  const stars = createStars();
  expect(stars).toHaveLength(8920);
  expect(new Set(brightStars.map(([id]) => id)).size).toBe(stars.length);
  expect(brightStars.filter(([, , , , color]) => color === null)).toHaveLength(40);
  // HYG 4.3/4.4 corrects which p Eridani component belongs to each catalogue ID.
  expect(brightStars.find(([id]) => id === 7736)).toEqual([
    7736, 0.43537304995866666, -0.9807811326846, 5.8, 0.86,
  ]);
  expect(brightStars.find(([id]) => id === 118084)).toEqual([
    118084, 0.43541673470447556, -0.9808122092628587, 5.76, 0.88,
  ]);
  const sirius = stars[brightStars.findIndex(([id]) => id === 32263)];
  const polaris = stars[brightStars.findIndex(([id]) => id === 11734)];
  expect.assert(sirius && polaris, "Missing reference star.");
  expect((Math.atan2(sirius.direction[1], sirius.direction[0]) * 12) / Math.PI).toBeCloseTo(
    6.752481,
    5,
  );
  expect((Math.asin(sirius.direction[2]) * 180) / Math.PI).toBeCloseTo(-16.716116, 5);
  expect((Math.asin(polaris.direction[2]) * 180) / Math.PI).toBeCloseTo(89.264109, 5);
  expect(sirius.flux / polaris.flux).toBeCloseTo(10 ** (0.4 * (1.97 + 1.44)), 10);
  const invalid = stars.find(
    ({ direction, temperature, flux }, index) =>
      !(
        Math.abs(Math.hypot(...direction) - 1) < 5e-15 &&
        flux > 0 &&
        temperature > 1800 &&
        temperature < 18000 &&
        (brightStars[index]?.[4] !== null || temperature === 6500)
      ),
  );
  expect(invalid).toBeUndefined();
  const data = new Uint8Array(
    readFileSync(new URL("../../src/data/faint-stars.bin", import.meta.url)),
  ).buffer;
  const faint = decodeFaintStars(data);
  expect(faint).toHaveLength(99147);
  expect(createHash("sha256").update(new Uint8Array(data)).digest("hex")).toBe(
    "ff74992bccb2773567a2d901b64ad58de42c3eee1fadc742a6d30c3b886cd886",
  );
  expect(faint.every((star) => star.flux > 0 && star.flux < 4e-5 * 10 ** (-0.4 * 6.5))).toBe(true);
  expect(() => decodeFaintStars(data.slice(0, data.byteLength - 1))).toThrow();
});
