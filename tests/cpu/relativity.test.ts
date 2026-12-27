import * as fc from "fast-check";
import { expect, test } from "vitest";

import { chartPrimitives } from "../../src/physics/atlas.ts";
import { criticalCurve } from "../../src/physics/critical-curve.ts";
import {
  changeOrbitChart,
  observerWorldline,
  conditionOrbit,
  createGeodesic,
  orbitPoint,
  orbitTangent,
  regularOrbit,
} from "../../src/physics/geodesic.ts";
import {
  chartSign,
  combine,
  fromCartesian,
  horizons,
  inner,
  kerrGeometry,
  kerrMetric,
  lower,
  raise,
  stationaryLimits,
  toCartesian,
} from "../../src/physics/geometry.ts";
import type { FourVector, KerrChart } from "../../src/physics/geometry.ts";
import { advanceGeodesic } from "../../src/physics/integration.ts";
import { motionFromTangent, motionRadialPotential } from "../../src/physics/motion.ts";
import {
  boostFrame,
  comovingFrame,
  coordinateObserver,
  measuredFrequency,
  observerPhoton,
  principalFrame,
  staticObserver,
} from "../../src/physics/observer.ts";
import { plasmaCutoff } from "../../src/physics/plasma.ts";
import { gyroscopeFrame } from "../../src/physics/transport.ts";
import { dyadic } from "../reference/dyadic.ts";
import { referenceGeodesic } from "../reference/hamiltonian.ts";
import { polarizationScreen, walkerPenrose } from "../reference/polarization.ts";
import { signedAngle, symmetric } from "./arbitraries.ts";

test("vacuum and refracted sphere paths agree with independent metric Hamiltonian trajectories", () => {
  for (const { space, plasma } of [
    { space: kerrMetric({ spin: 0.8, charge: 0.3 }), plasma: null },
    { space: kerrMetric({ spin: 1.2, charge: 0.6 }), plasma: null },
    { space: kerrMetric({ spin: 0.8, charge: 0.3 }), plasma: { amplitude: 50, scaleSquared: 100 } },
    { space: kerrMetric({ spin: 1.2, charge: 0.6 }), plasma: { amplitude: 50, scaleSquared: 100 } },
  ]) {
    const radius = 8;
    const inclination = 0.9;
    const geometry = kerrGeometry(space, { radius, inclination, azimuth: 0, chart: "ingoing" });
    expect.assert(geometry);
    const observer = principalFrame(geometry);
    const vacuum = observerPhoton(observer, [0.6, 0.48, 0.64]);
    const speed = Math.sqrt(1 - (plasma ? plasmaCutoff(plasma, geometry) : 0));
    const tangent = combine(observer.velocity, 1 - speed, vacuum, speed);
    const motion = motionFromTangent(geometry, tangent, 0);
    const photon = {
      ...motion.constants,
      radialVelocity: motion.radialVelocity,
      polarVelocity: motion.polarVelocity,
    };
    const initial = createGeodesic(geometry, tangent, 0, 0, undefined, plasma);
    const conditioned = conditionOrbit(initial);
    expect.assert(conditioned, "Regular initial chart required.");
    expect(orbitTangent(conditioned)).toEqual(tangent.map((value) => expect.closeTo(value, 11)));
    const duration = 0.015;
    const reference = referenceGeodesic(
      space,
      photon,
      radius,
      inclination,
      duration,
      1e-11,
      plasma ?? undefined,
    );
    const result = advanceGeodesic(initial, -duration, { tolerance: 1e-12 });
    expect(result.kind).toBe("complete");
    const point = orbitPoint(result.path);
    expect.assert(point, "Expected finite endpoint.");
    const before = chartPrimitives(space, radius);
    const after = chartPrimitives(space, point.radius);
    expect.assert(before && after, "Expected chart overlaps.");
    expect(point.radius).toBeCloseTo(reference.state[0], 8);
    expect(point.inclination).toBeCloseTo(reference.state[1], 8);
    expect(point.azimuth - chartSign(point.chart) * after[0] + before[0]).toBeCloseTo(
      reference.state[2],
      8,
    );
    expect(result.path.state.radial[2] - chartSign(point.chart) * after[1] + before[1]).toBeCloseTo(
      reference.state[3],
      8,
    );
  }
});

test("the quantized horizon residual agrees with exact dyadics on both sides of extremality", () => {
  for (const [a, q] of [
    [1, 0],
    [1, 2 ** -27],
    [0.6, 0.8],
    [0.96, 0.28],
    [1 - 2 ** -24, 2 ** -12],
  ] as const) {
    for (const [spin, charge] of [
      [Math.fround(a), Math.fround(q)],
      [-Math.fround(q), Math.fround(a)],
    ] as const) {
      const space = kerrMetric({ spin, charge });
      const exact = 2n ** 298n - dyadic(spin) ** 2n - dyadic(charge) ** 2n;
      const roots = space.roots;
      expect(roots.kind).toBe(exact < 0n ? "none" : exact > 0n ? "pair" : "extremal");
      expect(roots.discriminant).toBe(Number(exact) / 2 ** 298);
      expect(chartPrimitives(space, 1) === undefined).toBe(exact === 0n);
      if (roots.kind === "pair") {
        expect(chartPrimitives(space, roots.outer)).toBeUndefined();
        expect(chartPrimitives(space, roots.inner)).toBeUndefined();
      }
    }
  }
});

test("distinguishes horizon topology from stationary limits and curvature singularities", () => {
  expect(horizons({ spin: 0, charge: 0 })).toMatchObject({ kind: "single", outer: 2 });
  expect(horizons({ spin: 1, charge: 0 })).toMatchObject({ kind: "extremal", outer: 1 });
  expect(horizons({ spin: 1.2, charge: 0 })).toMatchObject({ kind: "none" });
  const space = kerrMetric({ spin: 0.7, charge: 0.2 });
  const roots = space.roots;
  expect.assert(roots.kind === "pair");
  expect(roots.inner * roots.outer).toBeCloseTo(space.spin ** 2 + space.charge ** 2, 14);
  expect(stationaryLimits({ spin: 1.2, charge: 0 }, 0)).toBeUndefined();
  expect(stationaryLimits({ spin: 1.2, charge: 0 }, Math.PI / 2)?.[1]).toBe(2);
  const point = { radius: 0, inclination: Math.PI / 2, azimuth: 0, chart: "ingoing" as const };
  expect(kerrGeometry(space, point)).toBeUndefined();
  expect(kerrGeometry(space, { ...point, inclination: 0 })).toBeDefined();
  expect(
    kerrGeometry(kerrMetric({ spin: 0, charge: 0.5 }), { ...point, inclination: 0 }),
  ).toBeUndefined();
});

test("principal rays cross both horizons and the regular disk into negative radius, then end at infinity", () => {
  const schwarzschild = kerrMetric({ spin: 0, charge: 0 });
  const horizon = kerrGeometry(schwarzschild, {
    radius: 2,
    inclination: 0,
    azimuth: 0,
    chart: "ingoing",
  });
  expect.assert(horizon, "Regular horizon fixture required.");
  const launched = advanceGeodesic(createGeodesic(horizon, [1, 0, 0, -1], 0), -0.1);
  expect(launched.kind).toBe("complete");
  expect(orbitPoint(launched.path)?.radius).toBeCloseTo(2.5, 10);
  expect(launched.path.block).toEqual({ kind: "exterior", universe: 0, side: 1 });
  const space = kerrMetric({ spin: 0.8, charge: 0.3 });
  const geometry = kerrGeometry(space, { radius: 3, inclination: 0, azimuth: 0, chart: "ingoing" });
  expect.assert(geometry, "Regular axial fixture required.");
  // Exact ingoing principal null tangent: T'=1, z'=-1 in Cartesian KS coordinates.
  const path = createGeodesic(geometry, [1, 0, 0, -1], 0);
  const radius = -2;
  const duration = (Math.atan(3 / space.spin) - Math.atan(radius / space.spin)) / space.spin;
  const result = advanceGeodesic(path, duration, { tolerance: 1e-12 });
  expect(result.kind).toBe("complete");
  expect(orbitPoint(result.path)?.radius).toBeCloseTo(radius, 8);
  expect(result.path.state.radial[2]).toBeCloseTo(0, 11);
  const endpoint = advanceGeodesic(path, 10, { tolerance: 1e-12 });
  expect(endpoint.kind).toBe("infinity");
  expect(endpoint.elapsed).toBeCloseTo((Math.atan(3 / space.spin) + Math.PI / 2) / space.spin, 8);
  expect(orbitPoint(endpoint.path)).toBeUndefined();
});

test("Walker–Penrose screens retain the Carter norm and the equatorial parallel-transport solution", () => {
  const space = kerrMetric({ spin: 0.8, charge: 0.3 });
  for (const radius of [8, 1, 0.1, -2]) {
    const g = kerrGeometry(space, { radius, inclination: 0.9, azimuth: 0.3, chart: "ingoing" });
    expect.assert(g);
    const observer = principalFrame(g);
    const p = observerPhoton(observer, [0.6, 0.48, 0.64]);
    const screen = polarizationScreen(space, g, p, observer.velocity);
    expect.assert(screen, "Nonprincipal ray required.");
    expect(inner(g, screen.first, screen.first)).toBeCloseTo(1, 9);
    expect(inner(g, screen.second, screen.second)).toBeCloseTo(1, 9);
    expect(inner(g, screen.first, screen.second)).toBeCloseTo(0, 9);
    expect(inner(g, screen.first, p)).toBeCloseTo(0, 9);
    expect(inner(g, screen.first, observer.velocity)).toBeCloseTo(0, 9);
    const constants = motionFromTangent(g, p, 0).constants;
    const wp = walkerPenrose(space, g, p, screen.first);
    expect(wp.real ** 2 + wp.imaginary ** 2).toBeCloseTo(
      constants.carter + (constants.angularMomentum - space.spin * constants.energy) ** 2,
      8,
    );
  }
  const g = kerrGeometry(space, {
    radius: 8,
    inclination: Math.PI / 2,
    azimuth: 0,
    chart: "ingoing",
  });
  expect.assert(g);
  const p = observerPhoton(principalFrame(g), [0.6, 0, 0.8]);
  const initial = walkerPenrose(space, g, p, [0, 0, 0, 1]);
  const result = advanceGeodesic(createGeodesic(g, p, 0), -0.02, { tolerance: 1e-12 });
  expect(result.kind).toBe("complete");
  const point = orbitPoint(result.path);
  const tangent = orbitTangent(result.path);
  const end = point && kerrGeometry(space, point);
  expect.assert(end && tangent, "Regular endpoint required.");
  const final = walkerPenrose(space, end, tangent, [0, 0, 0, 1]);
  expect(final.real).toBeCloseTo(initial.real, 8);
  expect(final.imaginary).toBeCloseTo(initial.imaginary, 8);
});

test("generic polarization transport agrees with the independent metric connection", () => {
  const space = kerrMetric({ spin: 0.8, charge: 0.3 });
  const g = kerrGeometry(space, { radius: 6, inclination: 0.9, azimuth: 0, chart: "ingoing" });
  expect.assert(g, "Regular polarization fixture required.");
  const frame = principalFrame(g);
  const photon = observerPhoton(frame, [0.6, 0.48, 0.64]);
  const f = combine(combine(frame.radial, 0.8, frame.polar, -0.36), 1, frame.azimuthal, -0.48);
  const regular = fromCartesian(g, f);
  expect.assert(regular, "Off-axis vector fixture required.");
  const initial = walkerPenrose(space, g, photon, f);
  const motion = motionFromTangent(g, photon, 0);
  const bl: FourVector = [
    regular[0] - ((2 * g.point.radius - space.charge ** 2) / g.delta) * regular[1],
    regular[1],
    regular[2],
    regular[3] - (space.spin / g.delta) * regular[1],
  ];
  const reference = referenceGeodesic(
    space,
    { ...motion.constants, ...motion },
    6,
    0.9,
    0.035,
    1e-12,
    undefined,
    bl,
  );
  const path = advanceGeodesic(createGeodesic(g, photon, 0), -0.035, { tolerance: 1e-12 });
  const point = orbitPoint(path.path);
  const tangent = orbitTangent(path.path);
  const end = point && kerrGeometry(space, point);
  expect.assert(
    path.kind === "complete" && end && tangent,
    "Regular transported endpoint required.",
  );
  expect(end.point.radius).toBeCloseTo(reference.state[0], 8);
  const [, , , , , , ft, fr, ftheta, fphi] = reference.state;
  const sign = chartSign(end.point.chart);
  const transported = toCartesian(end, [
    ft + ((sign * (2 * end.point.radius - space.charge ** 2)) / end.delta) * fr,
    fr,
    ftheta,
    fphi + ((sign * space.spin) / end.delta) * fr,
  ]);
  expect(inner(end, transported, transported)).toBeCloseTo(1, 8);
  expect(inner(end, transported, tangent)).toBeCloseTo(0, 8);
  const final = walkerPenrose(space, end, tangent, transported);
  expect(final.real).toBeCloseTo(initial.real, 8);
  expect(final.imaginary).toBeCloseTo(initial.imaginary, 8);
});

test("zero-energy free fall crosses the bifurcation sphere instead of stalling at the horizon", () => {
  const space = kerrMetric({ spin: 0, charge: 0 });
  const g = kerrGeometry(space, { radius: 1, inclination: 0, azimuth: 0, chart: "outgoing" });
  expect.assert(g, "Regular white-hole fixture required.");
  const initial = createGeodesic(g, principalFrame(g).velocity, 1);
  expect(initial.constants.energy === 0).toBe(true);
  // Cycloidal Schwarzschild solution r=1+cos(eta), tau=eta+sin(eta), from eta=-pi/2 to pi/2.
  const elapsed = Math.PI + 2;
  const result = advanceGeodesic(initial, elapsed, { parameter: "proper", tolerance: 1e-12 });
  expect(result.kind).toBe("complete");
  expect(result.path.block).toEqual({ kind: "black-hole", universe: 0 });
  expect(orbitPoint(result.path)?.radius).toBeCloseTo(1, 8);
  const velocity = orbitTangent(result.path);
  expect(velocity?.[0]).toBeCloseTo(2, 8);
  expect(velocity?.[3]).toBeCloseTo(-1, 8);
  const reverse = advanceGeodesic(result.path, -elapsed, { parameter: "proper", tolerance: 1e-12 });
  expect(reverse.kind).toBe("complete");
  expect(reverse.path.block).toEqual(initial.block);
  expect(orbitPoint(reverse.path)?.radius).toBeCloseTo(1, 8);
  const rotating = kerrMetric({ spin: 0.5, charge: 0.25 });
  const start = kerrGeometry(rotating, {
    radius: 1,
    inclination: Math.PI / 2,
    azimuth: 0,
    chart: "outgoing",
  });
  expect.assert(start, "Regular rotating bifurcation fixture required.");
  const cycle = {
    ...createGeodesic(start, observerPhoton(principalFrame(start), [1, 0, 0]), 0),
    constants: { energy: 0, angularMomentum: 0, carter: 1, massSquared: 0 },
    state: {
      radial: [1, Math.sqrt(1 - rotating.spin ** 2 - rotating.charge ** 2), 0, 0] as const,
      direction: [1, 0, 0] as const,
      angular: [0, 1, 0] as const,
    },
  };
  // E=L=0 gives r=1+d*sin(γ), θ=π/2+γ with this fixture's Mino parameter γ; BL t/φ stay fixed.
  const periodic = advanceGeodesic(cycle, 2 * Math.PI, { tolerance: 1e-12 });
  expect(periodic.kind).toBe("complete");
  expect(periodic.path.block).toEqual({ kind: "white-hole", universe: 1 });
  const regular = regularOrbit(periodic.path);
  expect(regular?.state.radial[0]).toBeCloseTo(1, 8);
  expect(regular?.state.radial[2]).toBeCloseTo(0, 8);
  expect(regular?.state.direction[0]).toBeCloseTo(1, 8);
  expect(regular?.state.direction[1]).toBeCloseTo(0, 8);
  expect(regular?.state.direction[2]).toBeCloseTo(0, 8);
});

test("charged radial free fall measures proper time and emerges through the next white-hole block", () => {
  const space = kerrMetric({ spin: 0, charge: 0.8 });
  const g = kerrGeometry(space, { radius: 3, inclination: 1, azimuth: 0, chart: "ingoing" });
  expect.assert(g);
  const initial = createGeodesic(g, principalFrame(g).velocity, 1);
  const result = advanceGeodesic(initial, 6, { parameter: "proper", tolerance: 1e-12 });
  expect(result.kind).toBe("complete");
  expect(result.path.block).toEqual({ kind: "exterior", universe: 1, side: 1 });
  expect(result.path.state.radial[3]).toBeCloseTo(6, 10);
  const point = orbitPoint(result.path);
  const tangent = orbitTangent(result.path);
  const end = point && kerrGeometry(space, point);
  expect.assert(end && tangent, "Regular endpoint required.");
  expect(inner(end, tangent, tangent)).toBeCloseTo(-1, 9);
  const back = advanceGeodesic(result.path, -6, { parameter: "proper", tolerance: 1e-12 });
  expect(back.kind).toBe("complete");
  expect(back.path.block).toEqual(initial.block);
  expect(orbitPoint(back.path)?.radius).toBeCloseTo(3, 8);
});

test("regular metric agrees with the Boyer–Lindquist line element under its Jacobian", () => {
  const tangent: FourVector = [0.8, -0.2, 0.13, 0.04];
  for (const space of [
    { spin: 0.7, charge: 0.2 },
    { spin: 1.2, charge: -0.6 },
  ].map(kerrMetric)) {
    for (const radius of [6, 1, 0.1, 0, -2]) {
      for (const chart of ["ingoing", "outgoing"] satisfies KerrChart[]) {
        const inclination = 0.8;
        const g = kerrGeometry(space, { radius, inclination, azimuth: 0.7, chart });
        expect.assert(g);
        const a = space.spin;
        const sine2 = Math.sin(inclination) ** 2;
        const [t, r, theta, phi] = tangent;
        const expected =
          (-g.delta * (t - a * sine2 * phi) ** 2 +
            sine2 * ((radius ** 2 + a ** 2) * phi - a * t) ** 2) /
            g.sigma +
          g.sigma * ((r * r) / g.delta + theta * theta);
        const sign = chart === "ingoing" ? 1 : -1;
        const regular: FourVector = [
          t + ((sign * (2 * radius - space.charge ** 2)) / g.delta) * r,
          r,
          theta,
          phi + ((sign * a) / g.delta) * r,
        ];
        const cartesian = toCartesian(g, regular);
        expect(inner(g, cartesian, cartesian)).toBeCloseTo(expected, 11);
        const restored = fromCartesian(g, cartesian);
        expect.assert(restored, "Expected an invertible off-axis Jacobian.");
        for (let i = 0; i < 4; i++) {
          expect(restored[i]).toBeCloseTo(regular[i] ?? NaN, 12);
          expect(raise(g, lower(g, cartesian))[i]).toBeCloseTo(cartesian[i] ?? NaN, 11);
        }
      }
    }
  }
});

test("boosted observers and photons retain local normalization across horizons and on the axis", () => {
  const space = kerrMetric({ spin: 0.8, charge: 0.3 });
  const structure = space.roots;
  expect.assert(structure.kind === "pair");
  for (const radius of [30, structure.outer, 1, structure.inner, 0, -3]) {
    for (const inclination of [0, 0.7, Math.PI]) {
      const g = kerrGeometry(space, { radius, inclination, azimuth: 0.3, chart: "ingoing" });
      expect.assert(g);
      const frame = boostFrame(principalFrame(g), [0.2, -0.4, 0.3]);
      expect.assert(frame, "Expected a timelike observer.");
      const tetrad = [frame.velocity, frame.radial, frame.polar, frame.azimuthal];
      for (const [i, left] of tetrad.entries()) {
        for (const [j, right] of tetrad.entries()) {
          expect(inner(g, left, right)).toBeCloseTo(i === j ? (i === 0 ? -1 : 1) : 0, 11);
        }
      }
      const photon = observerPhoton(frame, [0, 0.6, 0.8]);
      expect(inner(g, photon, photon)).toBeCloseTo(0, 11);
      expect(measuredFrequency(g, photon, frame.velocity)).toBeCloseTo(1, 11);
      const motion = motionFromTangent(g, photon, 0);
      expect(motion.radialVelocity ** 2).toBeCloseTo(
        motionRadialPotential(space, motion.constants, radius),
        8,
      );
    }
  }
});

test("custom coordinate velocities use the light cone, and static observers stop at the ergosurface", () => {
  const space = kerrMetric({ spin: 0.8, charge: 0 });
  const outer = kerrGeometry(space, { radius: 10, inclination: 1, azimuth: 0, chart: "ingoing" });
  const ergo = kerrGeometry(space, {
    radius: 2,
    inclination: Math.PI / 2,
    azimuth: 0,
    chart: "ingoing",
  });
  expect.assert(outer && ergo);
  expect(staticObserver(ergo)).toBeUndefined();
  const observer = coordinateObserver(outer, [-0.15, 0.1, 0.03]);
  expect.assert(observer, "Expected a timelike coordinate velocity.");
  expect(observer.velocity.slice(1).map((x) => x / observer.velocity[0])).toEqual([
    expect.closeTo(-0.15, 12),
    expect.closeTo(0.1, 12),
    expect.closeTo(0.03, 12),
  ]);
  expect(coordinateObserver(outer, [2, 0, 0])).toBeUndefined();
});

// These regular exterior/negative-radius charts complement the explicit horizon/axis families above.
test("generated observer boosts preserve the light cone, measured energy and metric inverse", async () => {
  const component = symmetric(0.4);
  await fc.assert(
    fc.property(
      symmetric(1.2),
      symmetric(0.8),
      fc.oneof(
        fc.double({ min: 3, max: 30, noNaN: true }),
        fc.double({ min: -8, max: -2, noNaN: true }),
      ),
      signedAngle.map(Math.abs),
      signedAngle,
      fc.constantFrom("ingoing", "outgoing"),
      fc.tuple(component, component, component),
      signedAngle,
      (spin, charge, radius, inclination, azimuth, chart, velocity, direction) => {
        const g = kerrGeometry(kerrMetric({ spin, charge }), {
          radius,
          inclination,
          azimuth,
          chart,
        });
        const frame = g && boostFrame(principalFrame(g), velocity);
        expect.assert(g && frame, "Generated regular timelike observer rejected.");
        const p = observerPhoton(frame, [Math.cos(direction), Math.sin(direction), 0]);
        expect(inner(g, frame.velocity, frame.velocity)).toBeCloseTo(-1, 10);
        expect(inner(g, p, p)).toBeCloseTo(0, 10);
        expect(measuredFrequency(g, p, frame.velocity)).toBeCloseTo(1, 10);
        for (const [index, value] of raise(g, lower(g, p)).entries()) {
          expect(value).toBeCloseTo(p[index] ?? NaN, 10);
        }
      },
    ),
  );
});

test("finite static shadows have the Reissner–Nordström angular radius on both sides of the photon sphere", () => {
  for (const charge of [0, 0.85, 1]) {
    const space = kerrMetric({ spin: 0, charge });
    const lapse = (r: number) => Math.sqrt(1 - 2 / r + (charge / r) ** 2);
    const photon = (3 + Math.sqrt(9 - 8 * charge ** 2)) / 2;
    for (const radius of [charge === 1 ? 1.25 : 2.12, photon, 65]) {
      const g = kerrGeometry(space, { radius, inclination: 0, azimuth: 0, chart: "outgoing" });
      const frame = g && staticObserver(g);
      const curve = frame && criticalCurve(g, frame);
      expect.assert(curve, "Expected an exterior sky.");
      const {
        direction: [x, y, z],
        radius: orbit,
      } = curve(0.65);
      expect(orbit).toBeCloseTo(photon, 13);
      expect(Math.hypot(y, z)).toBeCloseTo((photon * lapse(radius)) / (radius * lapse(photon)), 12);
      expect(x * (radius - photon)).toBeLessThanOrEqual(0);
    }
  }
});

test("the extremal Kerr horizon arc joins the exterior orbit at C/E² = 3 and vanishes on axis", () => {
  for (const spin of [-1, 1]) {
    const space = kerrMetric({ spin, charge: 0 });
    for (const inclination of [0, Math.PI / 2]) {
      const g = kerrGeometry(space, { radius: 8, inclination, azimuth: 0.42, chart: "ingoing" });
      const frame = g && boostFrame(principalFrame(g), [-0.2, 0.1, 0.3]);
      const curve = frame && criticalCurve(g, frame);
      expect.assert(frame && curve, "Expected an exterior sky.");
      for (const angle of [-Math.PI / 3, -0.4, 0, 0.4, Math.PI / 3]) {
        const phase = spin > 0 ? angle : Math.PI - angle;
        const { radius, direction } = curve(phase);
        if (inclination === 0) {
          expect(radius).toBeCloseTo(1 + Math.SQRT2, 13);
          continue;
        }
        expect(radius).toBeCloseTo(1, 13);
        const motion = motionFromTangent(g, observerPhoton(frame, direction), 0);
        const { energy, angularMomentum, carter } = motion.constants;
        expect(angularMomentum / energy).toBeCloseTo(2 * spin, 12);
        expect(carter / energy ** 2).toBeCloseTo(Math.tan(angle) ** 2, 12);
        expect(motion.radialVelocity).toBeGreaterThan(0);
      }
    }
  }
});

test("aberrated Kerr–Newman directions reconstruct reachable unstable double roots in either chart", () => {
  for (const chart of ["ingoing", "outgoing"] as const) {
    for (const inclination of [0, 1.2, Math.PI]) {
      const space = kerrMetric({ spin: -0.9, charge: 0.4 });
      const g = kerrGeometry(space, { radius: 1.8, inclination, azimuth: 1.17, chart });
      const frame = g && boostFrame(principalFrame(g), [0.21, -0.7, 0.3]);
      const curve = frame && criticalCurve(g, frame);
      expect.assert(curve && frame, "Expected an exterior sky.");
      for (let phase = 0; phase < 2 * Math.PI; phase += 0.2) {
        const { radius: s, direction } = curve(phase);
        expect(Math.hypot(...direction)).toBeCloseTo(1, 12);
        const motion = motionFromTangent(g, observerPhoton(frame, direction), 0);
        const { energy, angularMomentum, carter } = motion.constants;
        const l = angularMomentum / energy;
        const k = (l - space.spin) ** 2 + carter / energy ** 2;
        const p = s ** 2 + space.spin * (space.spin - l);
        expect(motion.radialVelocity * (g.point.radius - s)).toBeGreaterThanOrEqual(0);
        expect(p ** 2 - (s ** 2 - 2 * s + space.spin ** 2 + space.charge ** 2) * k).toBeCloseTo(
          0,
          9,
        );
        expect(4 * s * p - 2 * (s - 1) * k).toBeCloseTo(0, 9);
        expect(4 * p + 8 * s ** 2 - 2 * k).toBeGreaterThan(0);
      }
    }
  }
});

test("a carried gyroscope accumulates the neutral circular-orbit precession after one revolution", () => {
  const r = 9;
  for (const space of [
    { spin: 0, charge: 0 },
    { spin: 0.75, charge: 0 },
    { spin: 0, charge: 0.8 },
    { spin: 0.75, charge: 0.45 },
  ].map(kerrMetric)) {
    const { spin: a, charge: q } = space;
    const u = Math.sqrt(r - q * q);
    const omega = u / (r * r + a * u);
    const g = kerrGeometry(space, {
      radius: r,
      inclination: Math.PI / 2,
      azimuth: 0,
      chart: "ingoing",
    });
    expect.assert(g, "Circular fixture required.");
    const coordinateRate = toCartesian(g, [1, 0, 0, omega]);
    const frame = comovingFrame(g, coordinateRate);
    expect.assert(frame, "Circular orbit must be timelike.");
    const period = (2 * Math.PI * Math.sqrt(-inner(g, coordinateRate, coordinateRate))) / omega;
    const result = advanceGeodesic(observerWorldline(g, frame, "gyroscope"), period, {
      parameter: "proper",
    });
    expect(result.kind).toBe("complete");
    const path = result.path.chart === g.point.chart ? result.path : changeOrbitChart(result.path);
    const axes = path?.state.triad;
    const tangent = path && orbitTangent(path);
    expect.assert(path && axes && tangent, "Regular return in launch chart required.");
    expect(orbitPoint(path)?.radius).toBeCloseTo(r, 8);
    expect(orbitPoint(path)?.azimuth).toBeCloseTo(0, 8);
    expect(gyroscopeFrame(g, tangent, axes)).toBeDefined();
    // BL parallel transport reduces to Sᵣ″ + (1−3/r+2q²/r²+2au/r²) Sᵣ = 0 in longitude.
    const precession = 2 * Math.PI * (1 - Math.sqrt(1 - 3 / r + (2 * (q * q + a * u)) / r ** 2));
    expect(inner(g, axes[0], frame.radial)).toBeCloseTo(Math.cos(precession), 8);
    expect(inner(g, axes[0], frame.azimuthal)).toBeCloseTo(Math.sin(precession), 8);
    expect(inner(g, axes[1], frame.polar)).toBeCloseTo(1, 8);
  }
});

test("an inclined charged-geometry gyroscope follows the independent BL metric connection through a chart change", () => {
  const space = kerrMetric({ spin: 0.8, charge: 0.3 });
  const g = kerrGeometry(space, { radius: 6, inclination: 0.9, azimuth: 0, chart: "outgoing" });
  const frame = g && boostFrame(principalFrame(g), [-0.55, 0.27, 0.3]);
  expect.assert(frame, "Timelike launch required.");
  const launch = fromCartesian(g, frame.radial);
  expect.assert(launch, "Off-axis launch required.");
  const motion = motionFromTangent(g, frame.velocity, 1);
  const reference = referenceGeodesic(
    space,
    { ...motion.constants, ...motion },
    6,
    0.9,
    0.055,
    1e-12,
    undefined,
    [
      launch[0] + ((12 - space.charge ** 2) / g.delta) * launch[1],
      launch[1],
      launch[2],
      launch[3] + (space.spin / g.delta) * launch[1],
    ],
  );
  const result = advanceGeodesic(observerWorldline(g, frame, "gyroscope"), -0.055, {
    tolerance: 1e-12,
  });
  expect(result.kind).toBe("complete");
  expect(result.path.chart).toBe("ingoing");
  const point = orbitPoint(result.path);
  const end = point && kerrGeometry(space, point);
  const axes = result.path.state.triad;
  expect.assert(end && axes, "Regular transported endpoint required.");
  const [r, , , , , , t, dr, dtheta, dphi] = reference.state;
  const expected = toCartesian(end, [
    t + ((2 * r - space.charge ** 2) / end.delta) * dr,
    dr,
    dtheta,
    dphi + (space.spin / end.delta) * dr,
  ]);
  expect(reference.maxResidual).toBeLessThan(1e-10);
  expect(end.point.radius).toBeCloseTo(r, 9);
  for (const i of [0, 1, 2, 3] as const) {
    expect(axes[0][i]).toBeCloseTo(expected[i], 9);
  }
});
