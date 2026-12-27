import { expect, test } from "vitest";

import { createPolarimeter } from "../../src/gpu/imaging/polarimeter.ts";
import { createOptics } from "../../src/gpu/optics/engine.ts";
import geometrySource from "../../src/gpu/wgsl/geodesics/geometry.wgsl?raw";
import { chartPrimitives } from "../../src/physics/atlas.ts";
import { combine, kerrGeometry, kerrMetric } from "../../src/physics/geometry.ts";
import type { FourVector } from "../../src/physics/geometry.ts";
import { motionFromTangent } from "../../src/physics/motion.ts";
import { boostFrame, observerPhoton, principalFrame } from "../../src/physics/observer.ts";
import { plasmaCutoff, plasmaProfile } from "../../src/physics/plasma.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import { createScene, initialScene } from "../../src/scene/scene.ts";
import { referenceGeodesic } from "../reference/hamiltonian.ts";
import { walkerPenrose } from "../reference/polarization.ts";
import { computeReadback, readPixels, test as gpuTest } from "./compute.ts";
import { geodesics, orbitInput } from "./geodesics.ts";

test("GPU chart primitives retain the near-extremal gap in both radial coordinates", async () => {
  const space = kerrMetric({ spin: Math.fround(0.96), charge: Math.fround(0.28) });
  // A null-chart flip at a turn about 2⁻²² M above an extremal horizon
  // once mapped an equatorial unit direction to the zero vector on Metal.
  const probes = [
    [1, 0],
    [1 + 2 ** -21, -8_388_608],
    [1 - 2 ** -13, 8_388_607.5],
    [1 + 2 ** -12, 29_058_976],
    [1.5, Math.fround(Math.PI)],
    [8, 1e8],
    [64, -65],
  ] as const;
  const result = await computeReadback(
    `${geodesics}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      let r = input[1u + id.x].x;
      let primitive = kerr_chart_primitives(input[0].xy, r);
      output[2 * id.x] = vec4f(primitive.xy, kerr_delta(r, false), kerr_delta(r, true));
      let n = kerr_rotate(vec3f(1, 0, 0), input[1u + id.x].y);
      output[2 * id.x + 1] = vec4f(n, 0);
    }`,
    orbitInput(space, [0, 0, ...probes.flatMap(([r, phase]) => [r, phase, 0, 0])]),
    probes.length * 8,
    probes.length,
  );
  const d = 1 - space.spin ** 2 - space.charge ** 2;
  for (const [i, [r, phase]] of probes.entries()) {
    const offset = 8 * i + 4;
    // Allow 2⁻¹¹ for WGSL trigonometry plus the error of reducing the input angle.
    expect(Math.abs((result[offset] ?? NaN) - Math.cos(phase))).toBeLessThan(0.0005);
    expect(Math.abs((result[offset + 1] ?? NaN) - Math.sin(phase))).toBeLessThan(0.0005);
    const chart = chartPrimitives(space, r);
    if (!chart) {
      throw new Error("Regular overlap required.");
    }
    const expected = [...chart, (r - 1) ** 2 - d, (1 - r) ** 2 - d * r * r];
    for (const [lane, value] of expected.entries()) {
      const error = Math.abs((result[i * 8 + lane] ?? NaN) - value);
      expect(error, `r=${r}, lane ${lane}`).toBeLessThan(
        lane < 2 ? 5e-6 * Math.max(1, Math.abs(value)) : 1e-6 * Math.abs(value),
      );
    }
  }
});

gpuTest(
  "near-extremal principal rays keep the correct exterior copy through the negative sheet",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const observation = async (spin: number, charge: number, otherUniverses: number) => {
      const scene = createScene({
        space: { spin, charge },
        observer: {
          radius: 3,
          inclination: 0,
          azimuth: 0,
          fieldOfView: 1,
          chart: "outgoing",
          motion: { kind: "regular" },
        },
        disk: { inner: 16, outer: 32, accretionRate: null },
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, scene.value, 1, 1, {
        appearance: { ...initialAppearance, skyBrightness: 1, otherUniverses },
        time: 0,
        view: "image",
      });
      device.queue.submit([encoder.finish()]);
      const pixel = Array.from(await readPixels(device, image.stokes));
      const ray = await optics.inspect();
      expect(ray.kind).toBe("infinity");
      expect(ray.points.at(-1)?.radius).toBe(-Infinity);
      expect(pixel[3]).toBe(1);
      return { pixel, points: ray.points };
    };
    // 01f68d5, Chromium 161 / Metal 3. Recomputing a²+q² in f32 moved the naked
    // ray to universe +1 and let a remote brightness control extinguish its sky.
    const dark = await observation(0.6, 0.8, 0);
    const bright = await observation(0.6, 0.8, 1);
    expect(dark.points.every((p) => p.block === "naked" && p.universe === 0)).toBe(true);
    expect(dark.pixel[1]).toBeGreaterThan(0);
    expect(bright.pixel).toEqual(dark.pixel);
    const pair = await observation(0.96, 0.28, 0);
    expect(pair.points.at(-1)).toMatchObject({ block: "interior", universe: -1 });
    expect(pair.pixel).toEqual([0, 0, 0, 1]);
  },
);

gpuTest(
  "a single step across the horizon and into the axial jet uses its exterior emitter",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const scene = createScene({
      ...initialScene,
      observer: {
        ...initialScene.observer,
        radius: 1.99,
        inclination: 0,
        motion: { kind: "regular" },
      },
      camera: { forward: [1, 0, 0], up: [0, -1, 0] },
      jet: { ...initialJet, inner: 2.0001, outer: 6 },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const encoder = device.createCommandEncoder();
    const image = optics.encode(encoder, scene.value, 1, 1, {
      appearance: { ...initialAppearance, skyBrightness: 0 },
      time: 0,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    const pixel = await readPixels(device, image.stokes);
    expect(pixel[3]).toBe(1);
    expect(pixel[1]).toBeGreaterThan(0);
    const ray = await optics.inspect();
    expect(ray.points.at(-1)).toMatchObject({ radius: Infinity, side: 1, universe: 0 });
    const launch = ray.points[0];
    const sample = ray.frequency;
    if (!launch || sample?.source !== "jet") {
      throw new Error("Expected an axial jet measurement.");
    }
    // Ingoing Schwarzschild photon and outward radial flow in the static frame.
    const beta = initialJet.speed;
    const shift = Math.sqrt(((1 - 2 / sample.radius) * (1 - beta)) / (1 + beta)) / launch.energy;
    expect(sample.shift).toBeCloseTo(shift, 5);
  },
);

test("refracted GPU trajectories agree with an independent plasma Hamiltonian", async () => {
  const space = kerrMetric({ spin: Math.fround(0.8), charge: Math.fround(0.3) });
  const inclination = Math.fround(0.9);
  const g = kerrGeometry(space, { radius: 8, inclination, azimuth: 0, chart: "ingoing" });
  if (!g) {
    throw new Error("Regular plasma fixture required.");
  }
  const plasma = { amplitude: 50, scaleSquared: 100 };
  const observer = principalFrame(g);
  const vacuum = observerPhoton(observer, [0.6, 0.48, 0.64]);
  const speed = Math.sqrt(1 - plasmaCutoff(plasma, g));
  const launch = combine(observer.velocity, 1 - speed, vacuum, speed);
  const p: FourVector = [
    Math.fround(launch[0]),
    Math.fround(launch[1]),
    Math.fround(launch[2]),
    Math.fround(launch[3]),
  ];
  const motion = motionFromTangent(g, p, 0);
  const reference = referenceGeodesic(
    space,
    {
      ...motion.constants,
      radialVelocity: motion.radialVelocity,
      polarVelocity: motion.polarVelocity,
    },
    8,
    inclination,
    0.008,
    1e-12,
    plasma,
  );
  const result = await computeReadback(
    `${geodesics}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn main() {
      let g = kerr_geometry(input[0].xy, vec3f(input[0].zw, 0), 1);
      var path = kerr_orbit(g, input[0].y, input[2], 0);
      path.plasma = input[1].xy;
      for (var i = 0u; i < 16u; i++) { path = kerr_condition(path); path.state = kerr_oriented(kerr_step(path, -0.0005, 1e-5).state); }
      var r = path.state.radial.x;
      if (path.inverse) { r = 1 / r; }
      let n = normalize(path.state.direction);
      let theta = acos(n.z);
      let phi = atan2(n.y, n.x);
      let start = kerr_chart_primitives(path.space, input[0].z);
      let end = kerr_chart_primitives(path.space, r);
      output[0] = vec4f(r, theta, phi - path.chart * end.x + start.x, path.state.radial.z - path.chart * end.y + start.y);
      let endpoint = kerr_geometry(path.space, vec3f(r, theta, phi), path.chart);
      let p = kerr_tangent(path).affine;
      let cutoff = path.plasma.x * r * r / ((r * r + path.plasma.y) * endpoint.sigma);
      output[1] = vec4f(dot(kerr_lower(endpoint, p), p) + cutoff, 0, 0, 0);
    }`,
    orbitInput(space, [8, inclination, plasma.amplitude, plasma.scaleSquared, 0, 0, ...p]),
    8,
    1,
  );
  for (let i = 0; i < 4; i++) {
    const expected = reference.state[i] ?? NaN;
    expect(Math.abs((result[i] ?? NaN) - expected)).toBeLessThan(
      3e-5 * Math.max(1, Math.abs(expected)),
    );
  }
  expect(Math.abs(result[4] ?? NaN)).toBeLessThan(3e-5);
});

gpuTest(
  "a bipolar jet is continuous on axis and gives the radial Doppler factor",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const radius = 65;
    const observe = async (inclination: number, speed: number, density: number, radio = false) => {
      const scene = createScene({
        space: { spin: 0, charge: 0 },
        observer: {
          radius,
          inclination,
          azimuth: 1.45,
          fieldOfView: 4e-7,
          motion: { kind: "static" },
        },
        jet: { ...initialJet, speed, density, gammaMin: radio ? 10 : initialJet.gammaMin },
        plasma: radio ? initialPlasma : null,
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, scene.value, 3, 3, {
        appearance: { ...initialAppearance, diskThickness: 0, skyBrightness: 0 },
        time: 0,
        view: "image",
      });
      device.queue.submit([encoder.finish()]);
      const [pixels, ray] = await Promise.all([readPixels(device, image.stokes), optics.inspect()]);
      if (ray.frequency?.source !== "jet") {
        throw new Error("Expected jet light along the symmetry axis.");
      }
      // Radial emission and detection both use static Schwarzschild reference frames.
      const beta = Math.fround(speed);
      const gravity = (1 - 2 / ray.frequency.radius) / (1 - 2 / radius);
      let shift = Math.sqrt((gravity * (1 + beta)) / (1 - beta));
      if (radio) {
        const { amplitude, scaleSquared } = plasmaProfile(initialPlasma);
        const cutoff = amplitude / (ray.frequency.radius ** 2 + scaleSquared);
        const energy = 1 / Math.sqrt(gravity);
        // The local spatial momentum in plasma is shorter than the energy.
        shift = Math.sqrt(1 - beta ** 2) / (energy - beta * Math.sqrt(energy ** 2 - cutoff));
        const q = await readPixels(device, image.stokes, 0, 1);
        const u = await readPixels(device, image.stokes, 0, 2);
        expect(q[16]).toBe(0);
        expect(u[16]).toBe(0);
        expect(pixels[16]).toBe(pixels[17]);
        expect(pixels[16]).toBe(pixels[18]);
      }
      expect(Math.abs(ray.frequency.shift / shift - 1)).toBeLessThan(5e-6);
      const intensity = (offset: number) =>
        (pixels[offset] ?? NaN) * 2 ** ((pixels[offset + 3] ?? NaN) - 1);
      const center = intensity(16);
      expect(center).toBeGreaterThan(0);
      for (let i = 0; i < pixels.length; i += 4) {
        expect(pixels[i + 3]).toBeGreaterThanOrEqual(1);
        expect(Math.abs(intensity(i) / center - 1)).toBeLessThan(0.002);
      }
      return center;
    };
    const north = await observe(0, 0.9, 1e3);
    const south = await observe(Math.PI, 0.9, 2e3);
    // Opposite poles are equivalent and thin emissivity is linear in launch density.
    expect(Math.abs(south / north - 2)).toBeLessThan(0.003);
    await observe(0, 0.99999, 1e3);
    await observe(0, 0.9, 1e3, true);
  },
);

gpuTest("the production optical pass resolves finite disk and sky radiance", async ({ device }) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const encoder = device.createCommandEncoder();
  const image = optics.encode(encoder, initialScene, 48, 32, {
    appearance: initialAppearance,
    time: 0,
    view: "image",
  });
  device.queue.submit([encoder.finish()]);
  const pixels = await readPixels(device, image.stokes);
  expect(pixels.every(Number.isFinite)).toBe(true);
  expect(pixels.some((value, index) => index % 4 < 3 && value > 0)).toBe(true);
  expect(
    pixels.filter((_, index) => index % 4 === 3).every((weight) => weight === 0 || weight === 1),
  ).toBe(true);
  const q = await readPixels(device, image.stokes, 0, 1);
  const u = await readPixels(device, image.stokes, 0, 2);
  expect(q.every(Number.isFinite) && u.every(Number.isFinite)).toBe(true);
  let polarized = false;
  for (let i = 0; i < pixels.length; i += 4) {
    const y = (data: Float32Array) =>
      0.2126 * (data[i] ?? 0) + 0.7152 * (data[i + 1] ?? 0) + 0.0722 * (data[i + 2] ?? 0);
    const linear = Math.hypot(y(q), y(u));
    polarized ||= linear > 1e-4;
    // The Milne source peaks at 11.713%; allow half-float storage rounding.
    expect(linear).toBeLessThanOrEqual(0.118 * Math.max(0, y(pixels)) + 1e-6);
  }
  expect(polarized).toBe(true);
  const detector = owned.adopt(await createPolarimeter(device), (value) => value.dispose());
  const measure = async (angle: number) => {
    const command = device.createCommandEncoder();
    const output = detector.encode(command, image.stokes, angle, "image");
    device.queue.submit([command.finish()]);
    return readPixels(device, output);
  };
  const measurements = [await measure(0), await measure(Math.PI / 2)];
  for (let i = 0; i < pixels.length; i++) {
    if (i % 4 === 3) {
      continue;
    }
    const intensity = pixels[i] ?? NaN;
    expect(
      Math.abs((measurements[0]?.[i] ?? NaN) + (measurements[1]?.[i] ?? NaN) - intensity),
    ).toBeLessThanOrEqual(0.002 * Math.max(1, Math.abs(intensity)));
  }
  const axial = createScene({
    space: { spin: 0.8, charge: 0.3 },
    observer: {
      radius: 3,
      inclination: 0,
      azimuth: 0,
      fieldOfView: 1,
      chart: "outgoing",
      motion: { kind: "regular" },
    },
  });
  if (!axial.ok) {
    throw new Error(axial.error);
  }
  const probe = device.createCommandEncoder();
  const ray = optics.encode(probe, axial.value, 1, 1, {
    appearance: initialAppearance,
    time: 0,
    view: "image",
  });
  const staging = owned.adopt(
    device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
    (value) => value.destroy(),
  );
  probe.copyTextureToBuffer(
    { texture: ray.domains },
    { buffer: staging, bytesPerRow: 256 },
    [1, 1],
  );
  device.queue.submit([probe.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  // A backward principal ray traverses the white-hole and inner horizons to the negative-radius end.
  expect(Array.from(new Int16Array(staging.getMappedRange(), 0, 4))).toEqual([1, -1, 1, -1]);
  staging.unmap();
  const path = await optics.inspect();
  expect(path.kind).toBe("infinity");
  expect(path.points.at(-1)?.radius).toBe(-Infinity);
  expect(path.points.some((point) => point.block === "white-hole")).toBe(true);
  expect(path.points.at(-1)?.universe).toBe(-1);
  const horizonScene = createScene({
    space: { spin: 0, charge: 0 },
    observer: {
      radius: 2,
      inclination: 0,
      azimuth: 0,
      fieldOfView: 1,
      motion: { kind: "regular" },
    },
    camera: { forward: [1, 0, 0], up: [0, -1, 0] },
  });
  if (!horizonScene.ok) {
    throw new Error(horizonScene.error);
  }
  const horizonEncoder = device.createCommandEncoder();
  optics.encode(horizonEncoder, horizonScene.value, 1, 1, {
    appearance: initialAppearance,
    time: 0,
    view: "image",
  });
  device.queue.submit([horizonEncoder.finish()]);
  const horizonPath = await optics.inspect();
  expect(horizonPath.kind).toBe("infinity");
  expect(horizonPath.points.at(-1)?.block).toBe("exterior");
  expect(horizonPath.points.at(-1)?.radius).toBe(Infinity);
});

const quantize = (v: FourVector): FourVector => [
  Math.fround(v[0]),
  Math.fround(v[1]),
  Math.fround(v[2]),
  Math.fround(v[3]),
];

test("uploaded observer frames preserve native f32 Carter data and polarization across the extended geometry", async () => {
  const cases = [
    [0.8, 0.3, 8, 0.9, 0.3, 1],
    [0.8, 0.3, 1, 0.9, 0.3, 1],
    [0.8, 0.3, 0.5, 0.9, 0.3, -1], // Positive detector frequency, negative Killing energy.
    [0.8, 0.3, 0.1, 0.9, 0.3, -1],
    [0.8, 0.3, 0, 0, 0.3, 1],
    [0.8, 0.3, -2, 0.9, 0.3, 1],
    [1.2, 0.6, 1, 0.9, 0.3, -1],
  ].map((entry) => entry.map(Math.fround));
  const fixtures = cases.map(
    ([spin = NaN, charge = NaN, radius = NaN, inclination = NaN, azimuth = NaN, sign = NaN]) => {
      const space = kerrMetric({ spin, charge });
      const g = kerrGeometry(space, {
        radius,
        inclination,
        azimuth,
        chart: sign > 0 ? "ingoing" : "outgoing",
      });
      const boosted =
        g && boostFrame(principalFrame(g), [Math.fround(0.2), Math.fround(-0.3), Math.fround(0.1)]);
      if (!g || !boosted) {
        throw new Error("Expected a regular timelike fixture.");
      }
      const frame = {
        velocity: quantize(boosted.velocity),
        radial: quantize(boosted.radial),
        polar: quantize(boosted.polar),
        azimuthal: quantize(boosted.azimuthal),
      };
      return {
        space,
        g,
        frame,
        data: [
          spin,
          charge,
          0,
          0,
          radius,
          inclination,
          azimuth,
          sign,
          ...frame.velocity,
          ...frame.radial,
          ...frame.polar,
          ...frame.azimuthal,
        ],
      };
    },
  );
  const source = `${geometrySource}
    struct Input { space: vec4f, point: vec4f, frame: mat4x4f }
    @group(0) @binding(0) var<storage, read> inputs: array<Input>;
    @group(0) @binding(1) var<storage, read_write> outputs: array<vec4f>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      let input = inputs[id.x];
      let g = kerr_geometry(input.space.xy, input.point.xyz, input.point.w);
      let frame = input.frame;
      let p = frame * vec4f(1, -0.6, -0.48, -0.64);
      let motion = kerr_motion(g, p, 0);
      let wp = walker_penrose(g, p, frame[2]);
      outputs[id.x * 3] = motion.constants;
      outputs[id.x * 3 + 1] = vec4f(motion.radial, motion.angular);
      outputs[id.x * 3 + 2] = vec4f(wp, dot(kerr_lower(g, p), p), dot(kerr_lower(g, frame[0]), p));
    }`;
  const results = await computeReadback(
    source,
    new Float32Array(fixtures.flatMap(({ data }) => data)),
    cases.length * 12,
    cases.length,
  );
  for (const [i, { space, g, frame }] of fixtures.entries()) {
    const p = observerPhoton(frame, [Math.fround(0.6), Math.fround(0.48), Math.fround(0.64)]);
    const motion = motionFromTangent(g, p, 0);
    const wp = walkerPenrose(space, g, p, frame.polar);
    const expected = [
      motion.constants.energy,
      motion.constants.angularMomentum,
      motion.constants.carter,
      0,
      motion.radialVelocity,
      ...motion.angular,
      wp.real,
      wp.imaginary,
      0,
      -1,
    ];
    for (const [j, value] of expected.entries()) {
      expect(Math.abs((results[i * 12 + j] ?? NaN) - value)).toBeLessThan(
        3e-5 * Math.max(1, Math.abs(value)),
      );
    }
  }
});
