import * as fc from "fast-check";
import { describe, expect, test } from "vitest";

import { matchingAccretionRate } from "../../src/physics/disk.ts";
import { dot, cross } from "../../src/physics/vector.ts";
import { createCamera, initialCamera, turnCamera } from "../../src/scene/camera.ts";
import { fromComponents, navigationAxes, translateCamera } from "../../src/scene/navigation.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import type { PhysicalObserver } from "../../src/scene/preparation.ts";
import { createScene, initialScene } from "../../src/scene/scene.ts";
import type { Scene, SceneInput } from "../../src/scene/scene.ts";
import { criticalSegments } from "../../src/scene/shadow.ts";
import { signedAngle, symmetric } from "./arbitraries.ts";

function sceneFrom(input: SceneInput, previous?: Scene): Scene {
  const result = createScene(input, previous);
  if (!result.ok) {
    throw new Error(result.error);
  }
  return result.value;
}

const equatorial = (radius: number, inclination = Math.PI / 2) =>
  createScene({
    ...initialScene,
    observer: { ...initialScene.observer, radius, inclination },
  });

test("a magnified Schwarzschild limb crosses the center of the projected capture guide", () => {
  // Aim at an arbitrary position angle on the static observer's analytic
  // shadow circle. A uniform 0.5° tessellation misses this by several pixels.
  const radius = 65;
  const sine = (3 * Math.sqrt(3 * (1 - 2 / radius))) / radius;
  const scene = sceneFrom({
    ...initialScene,
    observer: { ...initialScene.observer, radius, fieldOfView: 0.0001, motion: { kind: "static" } },
    camera: {
      forward: [-Math.sqrt(1 - sine * sine), sine * Math.sin(2.007), sine * Math.cos(2.007)],
      up: [0, -1, 0],
    },
  });
  let distance = Infinity;
  for (const [[x, y], [u, v]] of criticalSegments(scene, 3840, 2160)) {
    const dx = u - x,
      dy = v - y;
    const t = -(x * dx + y * dy) / (dx * dx + dy * dy);
    if (t >= 0 && t <= 1) {
      distance = Math.min(distance, Math.hypot(x + t * dx, y + t * dy));
    }
  }
  expect(distance).toBeLessThan(0.04);
});

describe("Coupled scene validation", () => {
  test("camera and source edits preserve a free-fall endpoint while physical time advances it", () => {
    const motion = {
      kind: "freefall",
      orientation: "gyroscope",
      velocity: [0, 0, 0],
      properTime: 4,
    } as const;
    const scene = sceneFrom({
      ...initialScene,
      // Rewrapping this negative angle used to move the launch by one ulp on replay.
      observer: { ...initialScene.observer, azimuth: -0.2, motion },
    });
    const edits = sceneFrom(
      {
        ...scene,
        camera: turnCamera(scene.camera, 0.5, 0.2),
        observer: { ...scene.observer, fieldOfView: 0.8 },
        disk: { ...scene.disk, outer: scene.disk.outer * 2 },
      },
      scene,
    );
    expect(edits.observer.azimuth).toBe(scene.observer.azimuth);
    expect(edits.prepared.geometry).toBe(scene.prepared.geometry);
    expect(edits.prepared.frame).toBe(scene.prepared.frame);
    expect(edits.prepared.timeOffset).toBe(scene.prepared.timeOffset);
    expect(edits.prepared.disk.outer).toBe(scene.disk.outer * 2);
    const later = sceneFrom(
      {
        ...edits,
        observer: { ...edits.observer, motion: { ...motion, properTime: 5 } },
      },
      edits,
    );
    expect(later.prepared.geometry.point.radius).toBeLessThan(scene.prepared.geometry.point.radius);
    expect(later.prepared.timeOffset).toBeGreaterThan(scene.prepared.timeOffset);
  });

  test("observer model changes recompute endpoints while camera edits reuse each model", () => {
    const motions: readonly PhysicalObserver[] = [
      { kind: "regular" },
      { kind: "static" },
      { kind: "custom", velocity: [0.01, 0, 0] },
      { kind: "freefall", orientation: "gyroscope", velocity: [0.01, 0.02, 0.17], properTime: 4 },
      { kind: "freefall", orientation: "local", velocity: [0.01, 0.02, 0.17], properTime: 4 },
      { kind: "zamo" },
    ];
    let previous = initialScene;
    for (const motion of motions) {
      const input = { ...previous, observer: { ...previous.observer, motion } };
      const changed = sceneFrom(input, previous);
      const fresh = sceneFrom(input);
      expect(changed.prepared.launch).toEqual(fresh.prepared.launch);
      expect(changed.prepared.frame).toEqual(fresh.prepared.frame);
      const camera = turnCamera(changed.camera, 0.1, 0.2);
      previous = sceneFrom({ ...changed, camera }, changed);
      expect(previous.prepared.geometry).toBe(changed.prepared.geometry);
      expect(previous.prepared.frame).toBe(changed.prepared.frame);
    }
  });

  test("scene construction retains a valid coupled spacetime after GPU quantization", async () => {
    await fc.assert(
      fc.property(
        symmetric(0.99).map(Math.abs),
        signedAngle,
        fc.double({ min: 2.1, max: 200, noNaN: true }),
        (magnitude, phase, radius) => {
          const {
            space,
            observer,
            prepared: {
              disk: { inner: diskInner, outer: diskOuter },
            },
          } = sceneFrom({
            space: { spin: magnitude * Math.cos(phase), charge: magnitude * Math.sin(phase) },
            observer: { ...initialScene.observer, radius },
          });
          expect(space.spin ** 2 + space.charge ** 2).toBeLessThan(1);
          const outer = 1 + Math.sqrt(1 - space.spin ** 2 - space.charge ** 2);
          expect(observer.radius).toBeGreaterThan(outer);
          expect(diskInner).toBeGreaterThan(outer);
          expect(diskInner).toBeLessThan(diskOuter);
          const inputs = [space.spin, space.charge, observer.radius, diskInner, diskOuter];
          expect(inputs).toEqual(inputs.map(Math.fround));
        },
      ),
      {
        examples: [
          [0, 0, 2.1],
          [1e-18, 0, 200],
        ],
      },
    );
  });

  test("fixed edges survive metric edits, while following the ISCO changes only the inner radius", () => {
    const space = { spin: 0.01, charge: 0 };
    const fixed = sceneFrom({ ...initialScene, space }, initialScene);
    const followed = sceneFrom(
      { ...initialScene, space, disk: { ...initialScene.disk, inner: "isco" } },
      initialScene,
    );
    expect(fixed.disk).toEqual(initialScene.disk);
    expect(followed.prepared.disk.inner).toBeCloseTo(5.9673, 4);
    expect(followed.prepared.disk.outer).toBe(initialScene.disk.outer);
    expect(followed.observer).toEqual(fixed.observer);
    for (const spin of [1e-16, 0.01]) {
      expect(createScene({ ...initialScene, space: { spin, charge: 0 } }).ok).toBe(true);
      expect(createScene({ ...initialScene, space: { spin: -spin, charge: 0 } }).ok).toBe(false);
    }
    // An extremal horizon is not a material orbit. Only the prograde
    // Kerr limit here coincides with the horizon.
    for (const [spin, charge, radius] of [
      [0, -1, 4],
      [-1, 0, 9],
    ] as const) {
      const extreme = sceneFrom({ ...followed, space: { spin, charge } });
      expect(extreme.prepared.disk.inner).toBe(radius);
    }
    expect(createScene({ ...followed, space: { spin: 1, charge: 0 } }).ok).toBe(false);
  });

  test("the plunging photosphere changes the emitting edge without changing the circular annulus", () => {
    const disk = { model: "plunge", inner: "isco", outer: initialScene.disk.outer } as const;
    const scene = sceneFrom({ ...initialScene, disk }, initialScene);
    const { prepared } = scene;
    expect(prepared.emittingEdge).toBeCloseTo(2.2);
    expect(prepared.disk.inner).toBe(6);
    expect(prepared.disk.flux[0]).toBeGreaterThan(0);
    const observer = { ...scene.observer, radius: 4, inclination: Math.PI / 2 };
    expect(createScene({ ...scene, observer }, scene).ok).toBe(false);
    expect(createScene({ ...scene, plasma: initialPlasma }, scene).ok).toBe(false);
    expect(createScene({ ...scene, space: { spin: 0, charge: 0.1 } }, scene).ok).toBe(false);
    const accretionRate = matchingAccretionRate(prepared.disk, scene.massSolar, 4800);
    const steady = sceneFrom(
      { ...scene, disk: { ...disk, model: "steady", accretionRate } },
      scene,
    );
    expect(steady.prepared.emittingEdge).toBe(6);
    expect(steady.prepared.disk.flux[0]).toBe(0);
    expect(steady.prepared.peakTemperature).toBe(4800);
    expect(createScene({ ...steady, observer }, steady).ok).toBe(true);
  });

  test("the heated cutoff admits a propagating polar line of sight through the entire cycle", () => {
    const plasma = { density: 8e12, radius: 10, frequencyGHz: 10 };
    const observe = (inclination: number, heating: number) =>
      createScene({
        ...initialScene,
        observer: { ...initialScene.observer, radius: 20, inclination },
        plasma: { ...plasma, heating },
      });
    // χ_bg ≈ 1.290 at the peak of the window. At 30° the minimum wave is 63/128.
    expect(observe(Math.PI / 6, 0).ok).toBe(false);
    expect(observe(Math.PI / 6, 6).ok).toBe(true);
    expect(observe(Math.PI / 2, 6).ok).toBe(false);
  });

  test("scene construction rejects invalid inputs and boundaries erased by quantization", () => {
    expect(createScene({ ...initialScene, plasma: initialPlasma }).ok).toBe(true);
    expect(
      createScene({ ...initialScene, plasma: { ...initialPlasma, frequencyGHz: 0.1 } }).ok,
    ).toBe(false);
    expect(
      createScene({ ...initialScene, plasma: { ...initialPlasma, frequencyGHz: 1e30 } }).ok,
    ).toBe(false);
    for (const space of [
      { spin: 1e-30, charge: 0 }, // The inner horizon would round to zero.
      { spin: Infinity, charge: 0 },
      { spin: 0, charge: NaN },
      { spin: NaN, charge: 0 },
    ]) {
      expect(createScene({ ...initialScene, space }).ok).toBe(false);
    }
    for (const radius of [0, 2, 2 + 1e-9, Infinity]) {
      expect(
        createScene({
          ...initialScene,
          space: { spin: 0, charge: 0 },
          observer: { ...initialScene.observer, radius },
        }).ok,
      ).toBe(false);
    }
    for (const fieldOfView of [0, 1e-99, 1e-45, Math.PI, Infinity]) {
      expect(
        createScene({ ...initialScene, observer: { ...initialScene.observer, fieldOfView } }).ok,
      ).toBe(false);
    }
    for (const inclination of [0, Math.PI]) {
      expect(
        createScene({ ...initialScene, observer: { ...initialScene.observer, inclination } }).ok,
      ).toBe(true);
    }
  });

  test("scene construction excludes the emitting surface after quantization without excluding its hole", () => {
    const middle = (initialScene.prepared.disk.inner + initialScene.disk.outer) / 2;
    for (const radius of [
      initialScene.prepared.disk.inner,
      middle,
      initialScene.disk.outer,
      initialScene.disk.outer + 1e-8,
    ]) {
      expect(equatorial(radius).ok).toBe(false);
    }
    expect(equatorial(middle, Math.PI / 2 + 1e-8).ok).toBe(true);
    expect(equatorial((2 + initialScene.prepared.disk.inner) / 2).ok).toBe(true);
    expect(equatorial(initialScene.disk.outer + 1e-4).ok).toBe(true);
    expect(equatorial(middle, Math.PI / 2 - 1e-4).ok).toBe(true);
    expect(equatorial(middle, Math.PI / 2 + 1e-4).ok).toBe(true);
  });
});

describe("Camera and navigation", () => {
  test("camera turns preserve handedness, orthogonality, and full-sphere orientation", async () => {
    const turns = fc.array(fc.tuple(signedAngle, signedAngle), { minLength: 1, maxLength: 12 });
    await fc.assert(
      fc.property(turns, (steps) => {
        const camera = steps.reduce(
          (current, [yaw, pitch]) => turnCamera(current, yaw, pitch),
          initialCamera,
        );
        expect(dot(camera.forward, camera.up)).toBeCloseTo(0, 14);
        expect(dot(camera.forward, camera.right)).toBeCloseTo(0, 14);
        expect(dot(camera.up, camera.right)).toBeCloseTo(0, 14);
        expect(dot(cross(camera.forward, camera.up), camera.right)).toBeCloseTo(1, 14);
        for (const axis of [camera.forward, camera.up, camera.right]) {
          expect(Math.hypot(...axis)).toBeCloseTo(1, 14);
        }
      }),
    );
    expect(turnCamera(initialCamera, Math.PI / 2, 0).forward[2]).toBeCloseTo(1, 14);
    expect(turnCamera(initialCamera, Math.PI, 0).forward[0]).toBeCloseTo(1, 14);
    expect(turnCamera(initialCamera, 0, Math.PI / 2).forward[1]).toBeCloseTo(1, 14);
  });

  test("camera inputs reject degenerate axes without excluding steep or polar views", () => {
    for (const value of [
      null,
      {},
      { forward: [0, 0, 0], up: [1, 0, 0] },
      { forward: [1, 0, 0], up: [-1, 0, 0] },
      { forward: [1, 2, 3], up: [11, 22, 33] },
      { forward: [1, 0, 0], up: [0, NaN, 0] },
      { forward: [1, "0", 0], up: [0, 1, 0] },
      { forward: [1, 0], up: [0, 1, 0] },
      { forward: Array(3), up: [0, 1, 0] },
      { forward: [1, 0, 0], up: [undefined, 1, 0] },
    ]) {
      expect(createCamera(value)).toBeUndefined();
    }
    for (const axes of [
      { forward: [1e308, 0, 0], up: [0, 1e308, 0] },
      { forward: [1, 0, 0], up: [1, 1e-100, 0] },
      { forward: [1, 2, 3], up: [1 + Number.EPSILON, 2, 3] },
      { forward: [Number.MIN_VALUE, Number.MIN_VALUE, Number.MIN_VALUE], up: [1, 0, 0] },
    ]) {
      const camera = createCamera(axes);
      expect.assert(camera, "Expected a non-collinear camera.");
      expect(dot(camera.forward, camera.right)).toBeCloseTo(0, 14);
      expect(dot(cross(camera.forward, camera.up), camera.right)).toBeCloseTo(1, 14);
    }
  });

  test("free translations preserve chart orientation across poles and longitude seams", () => {
    for (const inclination of [0, 1e-8, Math.PI / 2, Math.PI - 1e-8, Math.PI]) {
      for (const azimuth of [0, 2 * Math.PI - 1e-8]) {
        const initial = sceneFrom({
          ...initialScene,
          // Keep equatorial chart checks outside the emitting annulus.
          observer: {
            ...initialScene.observer,
            radius: initialScene.disk.outer + 16,
            inclination,
            azimuth,
          },
          camera: turnCamera(initialCamera, 0.7, -0.4),
        });
        const moved = sceneFrom(translateCamera(initial, [1, 0.5, -0.3], 0.4));
        const oldAxes = navigationAxes(initial.observer);
        const axes = navigationAxes(moved.observer);
        for (const key of ["forward", "up"] as const) {
          const before = fromComponents(initial.camera[key], oldAxes);
          const after = fromComponents(moved.camera[key], axes);
          for (let i = 0; i < 3; i++) {
            expect(after[i]).toBeCloseTo(before[i] ?? NaN, 13);
          }
        }
      }
    }
  });
});
