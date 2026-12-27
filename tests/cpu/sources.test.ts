import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import * as fc from "fast-check";
import { describe, expect, test } from "vitest";

import { brightStars } from "../../src/data/bright-stars.ts";
import { createAtmosphereTable } from "../../src/physics/atmosphere.ts";
import { isco } from "../../src/physics/circular-orbits.ts";
import {
  createDiskProfile,
  diskColumnNormalization,
  matchingAccretionRate,
  steadyTemperature,
} from "../../src/physics/disk.ts";
import { kerrMetric } from "../../src/physics/geometry.ts";
import {
  blackbodyWhiteBalance,
  blackbodyXYZ,
  diskFrequencyRatio,
  planck,
  xyzToLinearRGB,
} from "../../src/physics/radiation.ts";
import { createStars, decodeFaintStars } from "../../src/physics/sky.ts";
import { kerrFlux } from "../reference/disk.ts";
import { symmetric } from "./arbitraries.ts";

describe("Charged thermal disks", () => {
  test("the zero-torque profile sets a one-face flux and a mass-dependent effective temperature", () => {
    const space = kerrMetric({ spin: 0, charge: 0 });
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
      const coarse = createDiskProfile(space, inner, 64, 257);
      const fine = createDiskProfile(space, inner, 64, 513);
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
  test("blackbody temperature shifting obeys wavelength radiance transport", async () => {
    // Stay above the underflow tail so the ratio measures transport, not 0/0.
    await fc.assert(
      fc.property(
        fc.double({ min: 0.3, max: 3, noNaN: true }),
        fc.double({ min: 400e-9, max: 700e-9, noNaN: true }),
        fc.double({ min: 2500, max: 30000, noNaN: true }),
        (g, wavelength, temperature) => {
          const shifted = planck(wavelength, temperature * g);
          const transported = g ** 5 * planck(wavelength * g, temperature);
          expect(shifted / transported).toBeCloseTo(1, 12);
        },
      ),
    );
    expect(planck(500e-9, 0)).toBe(0);
  });

  test("CIE integration retains the Planckian chromaticity and absolute brightness", () => {
    const xyz = blackbodyXYZ(6500);
    const sum = xyz[0] + xyz[1] + xyz[2];
    expect(xyz[0] / sum).toBeCloseTo(0.3135, 3);
    expect(xyz[1] / sum).toBeCloseTo(0.3236, 3);
    expect(blackbodyXYZ(13000)[1]).toBeGreaterThan(4 * xyz[1]);
    for (const temperature of [2500, 5000, 12000]) {
      const reference = blackbodyXYZ(temperature);
      const [r, g, b] = xyzToLinearRGB(reference);
      const p3 = [
        0.82246197 * r + 0.17753803 * g,
        0.0331942 * r + 0.9668058 * g,
        0.01708263 * r + 0.07239744 * g + 0.91051993 * b,
      ];
      const gains = blackbodyWhiteBalance(temperature);
      for (const [channel, value] of p3.entries()) {
        expect((value * (gains[channel] ?? NaN)) / reference[1]).toBeCloseTo(1, 12);
      }
    }
  });

  test("Schwarzschild disk frequency includes orbital time dilation", () => {
    const photon = {
      energy: 1,
      angularMomentum: 0,
      carter: 0,
      radialVelocity: 1,
      polarVelocity: 0,
    };
    expect(diskFrequencyRatio(kerrMetric({ spin: 0, charge: 0 }), photon, 6, 1)).toBeCloseTo(
      Math.sqrt(0.5),
      12,
    );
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
