import { expect, test } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import { plasmaFrequencySquared } from "../../src/physics/plasma.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialCamera, projectDirection, turnCamera } from "../../src/scene/camera.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import { createScene } from "../../src/scene/scene.ts";
import type { SceneInput } from "../../src/scene/scene.ts";
import { shadowCurve } from "../../src/scene/shadow.ts";
import { extremalTransit, innerTransit, returningDiskHit } from "../reference/lensing.ts";
import { computeReadback, readPixels, test as gpuTest } from "./compute.ts";
import { geodesics, orbitInput } from "./geodesics.ts";

// Minimized 1080p shadow-normal scans on Chromium 161 / Metal 3. The signed
// Mino interval for the middle ray is ∫ |dx| / sqrt(F), from x ∓ 0.001 to
// the opposite edge (+) or the first turn (−). Independent Simpson quadrature
// after expanding the quartic at its minimum with 65 decimal digits, using
// sinh for passage and cosh from the root for reflection. At r = 2 in
// extremal RN, F = 1 − 16 x²(1−x)² has a double root. In the plasma
// case H = r³/(r−2) − 100 r²/(r²+64) has H(4) = 12, H′(4) = 0.
// Neither critical ray can leave the interval in finite Mino time.
test.each([
  {
    a: 0.83,
    q: 0.4,
    e: 0.93135983,
    l: 2.1410122,
    c: 5.2719498,
    x: 0.58401280071,
    inverse: true,
    interval: 7.84607,
  },
  {
    a: 0.96,
    q: 0.28,
    e: 0.9845047,
    l: -4.6176925,
    c: 17.492804,
    x: 0.28291493,
    inverse: true,
    interval: 2.65429,
  },
  {
    a: 0.7,
    q: 0,
    e: 0.98449516,
    l: -5.2584963,
    c: 10.441453,
    x: 0.27950796,
    inverse: true,
    interval: 2.51703,
  },
  {
    a: -0.98,
    q: 0,
    e: 0.95389366,
    l: -2.1253026,
    c: 2.4904776,
    x: 0.32087201,
    inverse: false,
    interval: -2.88789,
  },
  {
    a: 0.99999994,
    q: 0,
    e: 0.9710083,
    l: 1.8582815,
    c: 5.524436,
    x: 0.29366011,
    inverse: false,
    interval: 7.39433,
  },
  { a: 0, q: 1, e: 1, l: 2, c: 12, x: 0.5, inverse: true, interval: 0 },
  { a: 0, q: 0, e: 1, l: 1, c: 11, x: 0.25, inverse: true, interval: 0, plasma: [100, 64] },
])("radial passage or reflection within one Carter ulp at spin $a", async (probe) => {
  const space = { spin: Math.fround(probe.a), charge: Math.fround(probe.q) };
  const energy = Math.fround(probe.e);
  const angular = Math.fround(probe.l);
  const carter = Math.fround(probe.c);
  const [amplitude = 0, scale = 1] = probe.plasma ?? [];
  const spacing = 2 ** (Math.floor(Math.log2(carter)) - 23);
  const x = Math.fround(probe.x);
  const sign = probe.inverse ? 1 : -1;
  const start = Math.fround(x - sign * 0.001);
  const rows = [-1, 0, 1].map((side) => {
    const c = carter + side * spacing;
    const potential = (u: number) => {
      const r = probe.inverse ? 1 / u : 1 + u;
      const p = energy * (r * r + space.spin ** 2) - space.spin * angular;
      const delta = r * r - 2 * r + space.spin ** 2 + space.charge ** 2;
      const mass = c + (angular - energy * space.spin) ** 2 + (amplitude * r * r) / (r * r + scale);
      return (p * p - delta * mass) * (probe.inverse ? u ** 4 : 1);
    };
    return { c, velocity: -sign * Math.sqrt(potential(start)), expected: potential(x) };
  });
  const result = await computeReadback(
    `${geodesics}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec2f>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      let row = input[2u + id.x];
      var path: KerrOrbit;
      path.space = input[0].xy;
      path.plasma = input[1].xy;
      path.constants = vec4f(input[0].zw, row.x, 0);
      path.inverse = row.z < 0;
      let side = select(-1.0, 1.0, path.inverse);
      if (!path.inverse) { path.center = vec2f(1, shell_center(path)); }
      path.chart = -1;
      path.state.radial = vec4f(row.yz, 0, 0);
      path.state.direction = vec3f(1, 0, 0);
      path.state.angular = vec3f(0, sqrt(row.x), path.constants.y);
      let f = shell_potential(path, vec2f(row.w, 0));
      var interval = 0.0;
      let end = 2 * row.w - row.y;
      for (var i = 1u; i <= 1000u; i++) {
        let trial = kerr_step(path, -0.01, 1e-5);
        if (!trial.valid || trial.error > 1e-5) { break; }
        path.state = kerr_oriented(trial.state);
        if (path.state.radial.y * side > 0) { interval = -0.01 * f32(i); break; }
        if ((path.state.radial.x - end) * side >= 0) { interval = 0.01 * f32(i); break; }
      }
      output[id.x] = vec2f(f, interval);
    }`,
    orbitInput(space, [
      energy,
      angular,
      amplitude,
      scale,
      0,
      0,
      ...rows.flatMap((row) => [row.c, start, row.velocity, x]),
    ]),
    rows.length * 2,
    rows.length,
  );
  for (const [i, { expected }] of rows.entries()) {
    expect(Math.abs((result[i * 2] ?? NaN) - expected)).toBeLessThan(4e-12);
    const interval = result[i * 2 + 1] ?? NaN;
    expect(Math.sign(interval), `F at the minimum ≈ ${expected}`).toBe(Math.sign(expected));
    // The endpoint is the first full step after the event.
    if (i === 1) {
      expect(Math.abs(interval - probe.interval)).toBeLessThan(0.02);
    }
  }
});

gpuTest(
  "a radially boosted detector resolves both sides of the aberrated shadow",
  async ({ device }) => {
    // With the original relative cancellation test, 13 pixels stalled on
    // entering the compensated projection. No center is within 0.018 px of the limb.
    const radius = 8,
      speed = 0.71,
      fieldOfView = 2.8;
    const width = 192,
      height = 160;
    const scene = createScene({
      space: { spin: 0, charge: 0 },
      observer: {
        radius,
        inclination: 0.62,
        azimuth: 0.199,
        chart: "outgoing",
        fieldOfView,
        motion: { kind: "freefall", orientation: "local", velocity: [speed, 0, 0], properTime: 0 },
      },
      camera: initialCamera,
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device, { catalogue: [] }), (value) =>
      value.dispose(),
    );
    const encoder = device.createCommandEncoder();
    const image = optics.encode(encoder, scene.value, width, height, {
      view: "shadow",
      time: 0,
      appearance: initialAppearance,
    });
    device.queue.submit([encoder.finish()]);
    const pixels = await readPixels(device, image.stokes);

    // The outgoing principal frame moves at 1/(r−1) relative to a static
    // observer. Compose the radial velocities, then aberrate b_c = √27.
    const principal = 1 / (radius - 1);
    const beta = (speed + principal) / (1 + speed * principal);
    const cosine = Math.sqrt(1 - (27 * (1 - 2 / radius)) / radius ** 2);
    const limb = (cosine - beta) / (1 - cosine * beta);
    const screen = Math.sqrt(1 - limb * limb) / limb;
    const edge = (screen * height) / (2 * Math.fround(Math.tan(fieldOfView / 2)));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const r = Math.hypot(x + 0.5 - width / 2, y + 0.5 - height / 2);
        const index = 4 * (y * width + x);
        if (pixels[index + 3] !== 1 || pixels[index] !== Number(r > edge)) {
          throw new Error(`Incorrect capture at (${x}, ${y}), ${r - edge} px outside the limb.`);
        }
      }
    }
  },
);

// The old cubic path missed these two returning intersections.
// The first crosses the equator once, the second twice. Shrinking
// the disk just beyond the reference hit must expose the sky.
gpuTest.for([
  {
    space: { spin: 0, charge: 0 },
    inclination: 1.51,
    fieldOfView: 0.34,
    pixel: [302.5 / 384, 81.5 / 216],
    outer: 14,
    smaller: 13.99985,
    interval: 0.213,
    radiusTolerance: 2e-5,
  },
  {
    space: { spin: 0.5, charge: 0.25 },
    inclination: 1.48,
    fieldOfView: 0.56,
    pixel: [335.5 / 736, 304.5 / 414],
    outer: 24,
    smaller: 23.999,
    interval: 0.361,
    radiusTolerance: 1.5e-4,
  },
] as const)(
  "returning ray resolves the $outer M rim, frequency and ingoing time",
  async (
    { space, inclination, fieldOfView, pixel, interval, outer, smaller, radiusTolerance },
    { device },
  ) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device, { catalogue: [] }), (value) =>
      value.dispose(),
    );
    const trace = async (rim: number) => {
      const scene = createScene({
        space,
        observer: { radius: 65, inclination, azimuth: 1.45, fieldOfView },
        camera: { forward: [-1, 0, 0], up: [0, -Math.cos(0.16), Math.sin(0.16)] },
        disk: { inner: 6, outer: rim, accretionRate: null },
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const encoder = device.createCommandEncoder();
      optics.encode(encoder, scene.value, 16, 9, {
        view: "image",
        appearance: {
          ...initialAppearance,
          diskThickness: 0,
          diskStructure: 0,
          skyBrightness: 0,
        },
        time: 0,
      });
      device.queue.submit([encoder.finish()]);
      return optics.inspect(pixel);
    };
    const hit = await trace(outer);
    expect(hit.kind).toBe("surface");
    const start = hit.points[0];
    const end = hit.points.at(-1);
    if (!start || !end || hit.frequency?.source !== "surface") {
      throw new Error("Missing ray or frequency at the disk surface.");
    }
    const expected = returningDiskHit(space, start, interval);
    expect(expected.radius).toBeGreaterThan(smaller);
    expect(expected.radius).toBeLessThan(outer);
    expect(Math.abs(end.radius - expected.radius)).toBeLessThan(radiusTolerance);
    expect(end.chart).toBe("ingoing");
    expect(Math.abs(end.time - expected.time)).toBeLessThan(1e-4);
    expect(Math.abs(hit.frequency.shift - expected.shift)).toBeLessThan(8e-7);
    expect((await trace(smaller)).kind).toBe("infinity");
  },
);

gpuTest(
  "a tangent plasma launch keeps the critical ray between escape and capture",
  async ({ device }) => {
    // At a static detector at r=4, E²=1/2. Scale the circular solution
    // above by 1/2 so that K=6 and the local frequency is unity.
    const scene = createScene({
      space: { spin: 0, charge: 0 },
      observer: {
        radius: 4,
        inclination: Math.PI / 2,
        azimuth: 1.45,
        fieldOfView: 1e-4,
        motion: { kind: "static" },
      },
      plasma: {
        radius: 8,
        density: 50e20 / (64 * plasmaFrequencySquared),
        frequencyGHz: 10,
        heating: 0,
      },
      camera: { forward: [0, 0, -1], up: [0, -1, 0] },
      disk: { inner: 76, outer: 95, accretionRate: null },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const command = device.createCommandEncoder();
    const image = optics.encode(command, scene.value, 3, 1, {
      time: 0,
      view: "image",
      appearance: { ...initialAppearance, diskThickness: 0, diskStructure: 0 },
    });
    device.queue.submit([command.finish()]);
    const pixels = await readPixels(device, image.stokes);
    expect([pixels[3], pixels[7], pixels[11]]).toEqual([1, 0, 1]);
    // The escaping coplanar ray meets the annulus beyond the detector.
    expect((await optics.inspect([1 / 6, 0.5])).kind).toBe("surface");
    expect((await optics.inspect([5 / 6, 0.5])).kind).toBe("singularity");
  },
);

gpuTest(
  "vacuum capture pixels straddle the finite-distance critical curve along its projected normal",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const observer = {
      radius: 65,
      inclination: 0,
      azimuth: 1.15,
      fieldOfView: 0.34,
      motion: { kind: "static" },
    } as const;
    const inputs: SceneInput[] = [
      {
        space: { spin: 0, charge: 0 },
        observer,
        plasma: { ...initialPlasma, heating: 6 },
        jet: initialJet,
      },
      {
        space: { spin: 0.83, charge: 0.4 },
        observer: { ...observer, radius: 15, inclination: 1.2, chart: "outgoing", fieldOfView: 1 },
      },
      {
        space: { spin: -0.85, charge: 0.4 },
        observer: {
          ...observer,
          radius: 20,
          inclination: 1.5,
          fieldOfView: 1.4,
          motion: {
            kind: "freefall",
            orientation: "gyroscope",
            velocity: [-0.21, 0.1, 0.15],
            properTime: 8,
          },
        },
        camera: turnCamera(initialCamera, 0.12, 0.04),
      },
      {
        space: { spin: 0, charge: 0 },
        observer: {
          ...observer,
          radius: 3,
          inclination: 1.45,
          fieldOfView: 2.8,
          motion: { kind: "regular" },
        },
      },
      {
        space: { spin: 0.85, charge: 0.4 },
        observer: {
          ...observer,
          radius: 3,
          inclination: 1.45,
          fieldOfView: 2.8,
          motion: { kind: "regular" },
        },
      },
      { space: { spin: 1, charge: 0 }, observer: { ...observer, inclination: Math.PI / 2 } },
      { space: { spin: 0, charge: 1 }, observer },
      { space: { spin: 0.96, charge: 0.28 }, observer: { ...observer, inclination: 1.54 } },
    ];
    for (const input of inputs) {
      const scene = createScene(input);
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const curve = shadowCurve(scene.value);
      const offset = (phase: number) => {
        const location =
          curve &&
          projectDirection(scene.value.camera, input.observer.fieldOfView, curve(phase).direction);
        if (!location) {
          throw new Error("Expected a visible exterior curve.");
        }
        return location;
      };
      const probes = Array.from({ length: 8 }, (_, i) => ({
        phase: (i * Math.PI) / 4,
        pixels: 0.25,
      }));
      // Replays from the 64-phase normal scan. Near a spherical launch the
      // Newton residual was dominated by f32 cancellation. In the near-extreme
      // throat Cartesian rotation exhausted 2,048 attempts.
      if (input.observer.radius === 3) {
        probes.push({ phase: (42.25 / 32) * Math.PI, pixels: 1 / 64 });
      }
      if (input.space.spin === 1) {
        // The two joins have a triple radial root. The middle of the
        // horizon arc (phase 0) has a double root at the same radius.
        probes.push(...[-1, 0, 1].map((i) => ({ phase: (i * Math.PI) / 3, pixels: 1 / 512 })));
      }
      if (input.space.spin === 0.96) {
        probes.push(
          { phase: (54.25 / 32) * Math.PI, pixels: 1 / 64 },
          { phase: 0, pixels: 1 / 512 },
        );
      }
      for (const { phase, pixels } of probes) {
        const [x, y] = offset(phase);
        const a = offset(phase - 1e-5);
        const b = offset(phase + 1e-5);
        const dx = b[0] - a[0];
        const dy = b[1] - a[1];
        for (const side of [-1, 1]) {
          // At 1×1 the jitter is exactly the offset in image heights. Probe
          // opposite sides in 1080p pixel units, never the infinite orbit.
          const fraction = (side * pixels) / (1080 * Math.hypot(dx, dy));
          const encoder = device.createCommandEncoder();
          const image = optics.encode(encoder, scene.value, 1, 1, {
            view: "shadow",
            appearance: initialAppearance,
            time: 1,
            batch: { first: 0, side: 1, offsets: [x + fraction * dy, y - fraction * dx] },
          });
          device.queue.submit([encoder.finish()]);
          // One uniform and one optical target serve the entire set of probes.
          // oxlint-disable-next-line no-await-in-loop
          const pixel = await readPixels(device, image.stokes);
          const light = Number(side > 0);
          expect([...pixel], `a=${input.space.spin}, phase=${phase}, side=${side}`).toEqual([
            light,
            light,
            light,
            1,
          ]);
        }
      }
    }
    const path = await optics.inspect();
    expect(path.kind).toBe("horizon");
    expect(path.frequency).toBeNull();
    expect(path.points.at(-1)?.radius).toBeCloseTo(
      1 + Math.sqrt(1 - Math.fround(0.96) ** 2 - Math.fround(0.28) ** 2),
      6,
    );
  },
);

function longitudeError(delta: number) {
  return Math.abs(Math.atan2(Math.sin(delta), Math.cos(delta)));
}

gpuTest.for([
  {
    // Reduced from Blue sample 50 and Steady sample 20 at 160×90.
    // P(r₋)/E ≈ ±2e−5. Both turns round to the same f32 as r₋.
    name: "sub-ulp turn",
    space: { spin: 0.5, charge: 0.75 },
    offsets: [-0.06439909654, -0.06439102396],
    angleTolerance: 5e-5,
    timeTolerance: 5e-5,
  },
  {
    // The f32 inputs give two distinct horizons. Each transit spans
    // over 20,000 M and the old single-term clock lost up to 0.021 M.
    name: "near-extremal transit",
    space: { spin: 0.96, charge: 0.28 },
    offsets: [-0.10475108069, -0.10474808406],
    angleTolerance: 0.008,
    timeTolerance: 0.015,
  },
] as const)(
  "$name preserves the interior side, longitude and chart time",
  async ({ space, offsets, angleTolerance, timeTolerance }, { device }) => {
    const radius = 8;
    const scene = createScene({
      space,
      observer: {
        radius,
        inclination: Math.PI / 2,
        azimuth: 0,
        chart: "outgoing",
        fieldOfView: 1,
        motion: { kind: "static" },
      },
      disk: { inner: 12, outer: 24, accretionRate: null },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device, { catalogue: [] }), (value) =>
      value.dispose(),
    );
    const encoder = device.createCommandEncoder();
    optics.encode(encoder, scene.value, 1, 1, {
      view: "vacuum",
      time: 0,
      appearance: initialAppearance,
    });
    device.queue.submit([encoder.finish()]);
    for (const [i, offset] of offsets.entries()) {
      const side = i === 0 ? -1 : 1;
      // One inspection buffer serves both rays.
      // oxlint-disable-next-line no-await-in-loop
      const path = await optics.inspect([0.5 + offset, 0.5]);
      const start = path.points[0];
      const last = path.points.at(-1);
      const turn = path.points.reduce((closest, point) =>
        point.radius < closest.radius ? point : closest,
      );
      if (!start || turn.azimuth === null || !last || last.azimuth === null) {
        throw new Error("The ray must enter the interior and escape.");
      }
      const expected = innerTransit(
        scene.value.space,
        radius,
        start.angularMomentum / start.energy,
      );
      expect(expected.side).toBe(side);
      expect(turn).toMatchObject({ block: "interior", side });
      expect(Math.abs(turn.radius - expected.turn)).toBeLessThan(2e-11);
      expect(longitudeError(expected.closest.longitude - turn.azimuth)).toBeLessThan(
        angleTolerance,
      );
      expect(Math.abs(turn.time - expected.closest.time)).toBeLessThan(timeTolerance);
      expect(path.kind).toBe("infinity");
      expect(last).toMatchObject({ block: "exterior", universe: -1, side: 1, chart: "ingoing" });
      expect(longitudeError(last.azimuth - expected.longitude)).toBeLessThan(angleTolerance);
      expect(Math.abs(last.time - expected.time)).toBeLessThan(timeTolerance);
    }
  },
);

gpuTest(
  "near-critical extremal rays retain longitude and chart time across either turn",
  async ({ device }) => {
    // A 1280×720 Classic exposure at a=1 stalled on (538,333), Halton 8,
    // and (538,339), Halton 15. Reduce to the equator for direct quadrature.
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const radius = 8;
    for (const spin of [-1, 1]) {
      const result = createScene({
        space: { spin, charge: 0 },
        observer: {
          radius,
          inclination: Math.PI / 2,
          azimuth: 0,
          chart: "outgoing",
          fieldOfView: 2,
          motion: { kind: "static" },
        },
      });
      if (!result.ok) {
        throw new Error(result.error);
      }
      const middle = spin > 0 ? 0 : Math.PI;
      const curve = shadowCurve(result.value);
      // An offset of 2⁻²⁵ at either triple-root join exhausted 2,048
      // attempts on the branch returning through a second exterior.
      const probes = [middle, middle + Math.PI / 3].flatMap((phase) => {
        const edge = curve?.(phase);
        const point = edge && projectDirection(initialCamera, 2, edge.direction);
        if (!point) {
          throw new Error("Expected the extremal horizon arc in view.");
        }
        const join = phase !== middle;
        return [-1, 1].map((side) => ({
          x: point[0] + side * 2 ** (join ? -25 : -24),
          y: point[1],
          angleTolerance: join ? 0.01 : 2e-4,
          timeTolerance: join ? 0.03 : 0.002,
        }));
      });
      if (spin === 1) {
        // Two detector ordinates near the exterior double root at p>0.
        // On Metal the outer turn gives 271 crossings. The returning
        // branch stalled after 394 of 533, at a delay of millions of M.
        for (const y of [-0.06171509250998497, -0.06171508505940437]) {
          probes.push({ x: -0.03675936907529831, y, angleTolerance: 0.1, timeTolerance: 0.2 });
        }
      }
      for (const { x, y, angleTolerance, timeTolerance } of probes) {
        const encoder = device.createCommandEncoder();
        const image = optics.encode(encoder, result.value, 1, 1, {
          view: "vacuum",
          time: 0,
          appearance: initialAppearance,
          batch: { first: 0, side: 1, offsets: [x, y] },
        });
        device.queue.submit([encoder.finish()]);
        // Shared target and one inspection buffer require sequential readback.
        // oxlint-disable-next-line no-await-in-loop
        const [pixels, path] = await Promise.all([
          readPixels(device, image.stokes),
          optics.inspect([0.5 + x, 0.5 + y]),
        ]);
        expect(pixels[3]).toBeGreaterThan(0);
        const first = path.points[0];
        const last = path.points.at(-1);
        if (!first || first.polarMomentum === null || !last || last.azimuth === null) {
          throw new Error("Expected a launch and an endpoint off the rotation axis.");
        }
        const expected = extremalTransit(
          spin,
          radius,
          first.energy,
          first.angularMomentum,
          first.polarMomentum,
        );
        expect(path.kind).toBe("infinity");
        expect(last.universe).toBe(expected.universe);
        expect(
          Math.abs(Math.min(...path.points.map((p) => p.radius)) - expected.radius),
        ).toBeLessThan(1e-10);
        const turn = expected.longitude - last.azimuth;
        expect(longitudeError(turn)).toBeLessThan(angleTolerance);
        expect(Math.abs(Math.cos(last.inclination) - expected.z)).toBeLessThan(5e-4);
        expect(path.equatorialCrossings).toBe(expected.crossings);
        expect(Math.abs(expected.time - last.time)).toBeLessThan(timeTolerance);
      }
    }
  },
);
