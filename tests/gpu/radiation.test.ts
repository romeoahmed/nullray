import { describe, expect, test } from "vitest";

import { opticalFrameLanes, writeOpticalFrame } from "../../src/gpu/optics/frame.ts";
import { opticalSource } from "../../src/gpu/optics/shaders.ts";
import { createStructureField } from "../../src/gpu/sources/structure.ts";
import structure from "../../src/gpu/wgsl/imaging/structure.wgsl?raw";
import synchrotron from "../../src/gpu/wgsl/imaging/synchrotron.wgsl?raw";
import fieldSource from "../../src/gpu/wgsl/sources/field.wgsl?raw";
import { createAtmosphereTable } from "../../src/physics/atmosphere.ts";
import { circularOrbit, isco } from "../../src/physics/circular-orbits.ts";
import { kerrMetric } from "../../src/physics/geometry.ts";
import { latticeSize } from "../../src/physics/lattice.ts";
import { plasmaFrequencySquared } from "../../src/physics/plasma.ts";
import { inflowFraction } from "../../src/physics/plunge.ts";
import { blackbodyXYZ, createBlackbodyTable, xyzToLinearRGB } from "../../src/physics/radiation.ts";
import { createJetTable, jetSpectrum, jetTableSize } from "../../src/physics/synchrotron.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { diskLimit } from "../../src/scene/preparation.ts";
import { createScene, initialScene } from "../../src/scene/scene.ts";
import { inflowRays, kerrFlux } from "../reference/disk.ts";
import { computeReadback, readPixels, test as gpuTest } from "./compute.ts";

const periodicError = (x: number, period: number) => Math.abs(x - period * Math.round(x / period));

describe("Spectral transport", () => {
  // Probe the circular-emitter normalization used by the image and volume paths.
  const source = `${Object.values(opticalSource).join("\n")}
    fn emitter_frequency(a: f32, q: f32, e: f32, l: f32, r: f32, d: f32) -> vec2f {
      let root = sqrt(r - q * q);
      let g = kerr_geometry(vec2f(a, q), vec3f(r, 1.570796326794897, 0), 1);
      let orbit = disk_orbit(g, root, d, 1);
      return vec2f(disk_frequency(g, orbit, vec2f(e, l)), orbit.omega);
    }`;

  test("visible cooling break matches direct electron, pitch and color integrals", async () => {
    // [x at 500 THz, γ_min/γ_break, linear RGB]. Integrate K_{5/3} via cosh
    // and pitch with 320 Simpson intervals each, then ln(γ/γ_min) with
    // 1536 intervals per slope and CIE samples at 1 nm. No moment tables.
    const cases = [
      [1e-6, 1, 0.0025435182, 0.0028914893, 0.0045771333],
      [0.03, 0.05, 0.068047034, 0.076800573, 0.1201945],
      [1, 0.3, 0.10815738, 0.11152191, 0.15161911],
      [1, 1, 0.10527048, 0.10693578, 0.14186505],
      [4, 0.8, 0.037232047, 0.032810619, 0.036075288],
      [30, 0.12, 0.0062450543, 0.0056588381, 0.0065496691],
      [240, 0.5, 0.00011973564, 0.00010189842, 0.00010877839],
      [1e5, 0.001, 1.9924581e-6, 1.829218e-6, 2.1629772e-6],
      [1e5, 1, 9.6786107e-9, 8.2367717e-9, 8.7929011e-9],
    ] as const;
    const result = await computeReadback(
      synchrotron +
        `
      @group(0) @binding(0) var<storage, read> inputs: array<vec2f>;
      @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
      @group(0) @binding(2) var<storage, read> jet_table: array<f32>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = inputs[id.x];
        let spectrum = vec4f(log(p.x), 1, 0, ${jetTableSize});
        output[id.x] = vec4f(jet_emissivity(spectrum, 1, 1, p.y, 0, false), 1);
      }`,
      new Float32Array(cases.flatMap(([x, q]) => [x, q])),
      4 * cases.length,
      cases.length,
      [createJetTable("visible")],
    );
    for (const [i, [x, q, ...rgb]] of cases.entries()) {
      for (const [j, value] of rgb.entries()) {
        expect(Math.abs((result[i * 4 + j] ?? NaN) / value - 1), `x=${x}, q=${q}`).toBeLessThan(
          0.002,
        );
      }
    }
  });

  test("radio synchrotron recovers the thin power law and the pitch-averaged Razin spectrum", async () => {
    // [x, γ_min² χ/ε², S]. Independent integration over ln(γ/γ_min),
    // pitch and the K_{5/3} cosh representation, with 2688 × 224 × 224
    // Simpson intervals. The last vacuum point has S = 1/x analytically.
    const samples = [
      [0.001, 0, 0.12534328],
      [0.001, 100, 0.019465942],
      [0.05, 0.25, 0.40213211],
      [1, 0, 0.55729033],
      [1, 0.25, 0.31579854],
      [1, 3, 0.00007548424],
      [3.5, 0.5, 0.0049313348],
      [18, 0.01, 0.038797303],
      [125, 0.001, 0.006251469],
      [250, 0.003, 0.00080432206],
      [1e4, 0, 1e-4],
      [1e4, 1e-4, 0.000011327928],
    ] as const;
    const jet = { ...initialJet, gammaMin: 10 };
    const observing = 1e12,
      mass = 1e6,
      density = 0.64;
    const { logScale, amplitude } = jetSpectrum(jet, mass, observing / 1e9);
    const cyclotron = 2.799248987e6 * jet.field;
    const frequencies = samples.map(
      ([x]) => (x * 1.5 * cyclotron * Math.sqrt(density) * jet.gammaMin ** 2) / observing,
    );
    const data = [logScale, amplitude, jet.gammaMin, jetTableSize];
    for (const [i, [, ratio]] of samples.entries()) {
      const e = frequencies[i] ?? NaN;
      data.push(e, density, ratio * (e / jet.gammaMin) ** 2, 0);
    }
    const result = await computeReadback(
      synchrotron +
        `
      @group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
      @group(0) @binding(1) var<storage, read_write> output: array<f32>;
      @group(0) @binding(2) var<storage, read> jet_table: array<f32>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = inputs[id.x + 1u];
        output[id.x] = jet_emissivity(inputs[0], p.x, p.y, 1, p.z, true).x;
      }`,
      new Float32Array(data),
      samples.length,
      samples.length,
      [createJetTable("radio")],
    );
    const light = 2.99792458e10;
    const coefficient =
      ((((4 * Math.PI) / 9) * 2.307077552e-19 * cyclotron ** 2) / light) *
      jet.density *
      1.476625038e5 *
      mass;
    const thermal = 2 * 1.380649e-16 * 6500 * (observing / light) ** 2;
    const tail = (coefficient * (jet.gammaMin * density) ** 2) / (observing * thermal);
    for (const [i, [x, ratio, shape]] of samples.entries()) {
      const expected = (tail * x * shape) / (frequencies[i] ?? NaN) ** 3;
      expect(Math.abs((result[i] ?? NaN) / expected - 1), `x=${x}, r=${ratio}`).toBeLessThan(0.002);
    }
  });

  test("large signed throat delays preserve independent disk and jet phases", async () => {
    const scene = createScene({
      space: { spin: 1, charge: 0 },
      observer: { radius: 65, inclination: 1.51, azimuth: 0, fieldOfView: 0.34 },
      jet: { ...initialJet, inner: 6.13 },
    });
    if (!scene.ok || !scene.value.jet) {
      throw new Error("Expected a jet in the extremal exterior.");
    }
    const frame = new Float32Array(opticalFrameLanes);
    const time = 123.125;
    writeOpticalFrame(
      frame,
      new Int32Array(frame.buffer),
      scene.value,
      {
        appearance: initialAppearance,
        time,
        view: "image",
      },
      1,
      1,
    );
    // A single f32 clock loses the entire local fractional epoch on these legs.
    const delays = new Float32Array([36754348, -58117896]);
    const phases = await computeReadback(
      `${Object.values(opticalSource).join("\n")}
      @group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
      @group(0) @binding(2) var<storage, read> delays: array<f32>;
      @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
        result[id.x] = emission_clock(delays[id.x]);
      }`,
      frame,
      4 * delays.length,
      delays.length,
      [delays],
      "probe",
      async (device) => {
        const field = createStructureField(device);
        return {
          entries: [{ binding: 20, resource: field.texture.createView() }],
          dispose: () => field.dispose(),
        };
      },
    );
    for (const [i, delay] of delays.entries()) {
      const age = (time + delay) / scene.value.prepared.disk.cohortDuration;
      const flow = (time + delay) / (4 * scene.value.jet.inner);
      const [fraction = NaN, count = NaN, winding = NaN, knots = NaN] = phases.subarray(i * 4);
      expect(periodicError(age - fraction - count, 4 * latticeSize)).toBeLessThan(2e-6);
      expect(periodicError(flow - winding, 2 * Math.PI)).toBeLessThan(2e-6);
      expect(periodicError(flow - knots, 2 * latticeSize)).toBeLessThan(2e-5);
    }
  });

  test("Schwarzschild shear per orbit and log radius is −3π even in a distant annulus", async () => {
    const radii = new Float32Array([6, 1e4, 1e10, 1e16]);
    const result = await computeReadback(
      `${fieldSource}\n${structure}
      @group(0) @binding(0) var<storage, read> radii: array<f32>;
      @group(0) @binding(1) var<storage, read_write> output: array<f32>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let r = radii[id.x];
        let period = 6.283185307179586 * r * sqrt(r);
        output[id.x] = disk_log_shear(vec2f(0), r, sqrt(r) / (r * r), period);
      }`,
      radii,
      radii.length,
      radii.length,
    );
    for (const shear of result) {
      expect(shear).toBeCloseTo(-3 * Math.PI, 5);
    }
  });

  test("advected material repeats after a full lattice period and joins across renewals", async () => {
    const space = kerrMetric({ spin: 0.7, charge: 0.2 });
    const inner = 3.3;
    const orbit = circularOrbit(space, inner, 1);
    if (!orbit) {
      throw new Error("Timelike material fixture required.");
    }
    const life = (2 * Math.PI) / orbit.omega;
    const records = [6, 16, 30].flatMap((radius) =>
      [-1, 0, 1, 255].flatMap((epoch) =>
        [0, 1].map((footprint) => [radius, epoch, 0.7, footprint]),
      ),
    );
    const result = await computeReadback(
      `${fieldSource}\n${structure}
      @group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
      struct Samples { value: DiskCloud, wrap: DiskCloud, past: DiskCloud, future: DiskCloud, blurred: DiskCloud }
      @group(0) @binding(1) var<storage, read_write> outputs: array<Samples>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = inputs[id.x];
        let root = sqrt(p.x - 0.04);
        let omega = root / (p.x * p.x + 0.7 * root);
        // Straddle the local join by two millionths of a period. Keep
        // the integral epoch separate, as in the production frame clock.
        let life = ${life};
        let offset = 4 * (1 - omega * life / 6.283185307179586);
        let clock = vec3f(life, -offset, p.y);
        let span = p.w * vec4f(0.1, 0.005 - omega * 0.3, 0.2, 0.3);
        let direction = vec2f(cos(p.z), sin(p.z));
        let wrapped = clock + vec3f(0, 0, 256);
        outputs[id.x] = Samples(
          disk_cloud(vec2f(0.7, 0.2), 3.3, p.x, direction, 0, 0, omega, 1, clock, span, 0),
          disk_cloud(vec2f(0.7, 0.2), 3.3, p.x, direction, 0, 0, omega, 1, wrapped, span, 0),
          disk_cloud(vec2f(0.7, 0.2), 3.3, p.x, direction, 0, -2e-6 * life, omega, 1, clock, span, 0),
          disk_cloud(vec2f(0.7, 0.2), 3.3, p.x, direction, 0, 2e-6 * life, omega, 1, clock, span, 0),
          disk_cloud(vec2f(0.7, 0.2), 3.3, p.x, direction, 0, life * p.w / 2, omega, 1, clock, vec4f(0, 4, 0, 0), 0));
      }`,
      new Float32Array(records.flat()),
      records.length * 20,
      records.length,
      [],
      "main",
      async (device) => {
        const field = createStructureField(device);
        return {
          entries: [
            { binding: 20, resource: field.texture.createView() },
            { binding: 21, resource: field.sampler },
          ],
          dispose: () => field.dispose(),
        };
      },
    );
    expect(result.every(Number.isFinite)).toBe(true);
    // Once the whole field is unresolved, the same lognormal moments
    // must survive both the start and the midpoint of a handoff.
    const variance = (0.1616112067 * (26 / 35) * 0.25 * (1 - 0.72 ** 12)) / (1 - 0.72 ** 2);
    for (let i = 0; i < result.length; i += 20) {
      expect(result[i + 16]).toBeCloseTo(2.88 * variance, 6);
      expect(result[i + 18]).toBeCloseTo(0, 6);
      expect(result[i + 19]).toBeCloseTo(variance, 6);
      if (records[i / 20]?.[3] === 0) {
        expect(result[i + 3]).toBe(0);
      }
      for (const channel of [0, 1, 2, 3]) {
        expect(
          Math.abs((result[i + channel] ?? NaN) - (result[i + 4 + channel] ?? NaN)),
        ).toBeLessThan(2e-4);
        expect(
          Math.abs((result[i + 8 + channel] ?? NaN) - (result[i + 12 + channel] ?? NaN)),
        ).toBeLessThan(0.01);
      }
    }
  });

  test("Kerr inflow velocity and frequency match the Boyer–Lindquist contraction in both null charts", async () => {
    const data: number[] = [];
    const reference: number[][] = [];
    for (const spin of [-0.998, -0.6, 0, 0.7, 0.998]) {
      const a = Math.fround(spin);
      const space = kerrMetric({ spin: a, charge: 0 });
      const edge = diskLimit(space);
      expect.assert(edge !== null && space.roots.kind !== "none");
      const cutoff = space.roots.outer + 0.05 * (edge - space.roots.outer);
      // Straddle the ISCO at f32 resolution and include a radius where r⁴ overflows f32.
      const ulp = 2 ** (Math.floor(Math.log2(edge)) - 23);
      const radii = [cutoff, (edge + cutoff) / 2, edge - ulp, edge, 1.7 * edge, 1e10];
      for (const r of radii.map(Math.fround)) {
        const flow = [edge, Math.sqrt(2 / (3 * edge)), inflowFraction];
        for (const ray of inflowRays(a, edge, r, inflowFraction)) {
          const { time, radial, phi, delta, e, l, speed, frequency } = ray;
          for (const chart of [-1, 1]) {
            for (const side of [-1, 1]) {
              data.push(a, r, chart, side, ...flow, delta, side * e, side * l, speed, 0);
              const longitude = side * phi + (chart * a * radial) / delta;
              reference.push([
                side * time + (chart * 2 * r * radial) / delta,
                radial - chart * a * longitude,
                r * longitude,
                frequency,
              ]);
            }
          }
        }
      }
    }
    const result = await computeReadback(
      `${source}
      struct Input { event: vec4f, flow: vec4f, photon: vec4f }
      @group(0) @binding(0) var<storage, read> inputs: array<Input>;
      @group(0) @binding(1) var<storage, read_write> outputs: array<vec4f>;
      @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
        let p = inputs[id.x];
        let g = kerr_geometry_from_direction(vec2f(p.event.x, 0), p.event.y, vec3f(1, 0, 0), p.event.z);
        let tangent = MaterialTangent(vec4f(0), vec3f(p.photon.z, 0, 0), vec3f(0, 0.5, p.photon.y));
        let point = plunging_surface(g, tangent, p.photon.xy, p.event.w, p.flow.xyz, p.flow.w);
        outputs[id.x] = vec4f(point.velocity.xyz, point.frequency);
      }`,
      new Float32Array(data),
      4 * reference.length,
      reference.length,
      [],
      "probe",
    );
    for (const [i, expected] of reference.flat().entries()) {
      const scale = i % 4 === 3 ? expected : Math.max(1, Math.abs(expected));
      expect(Math.abs((result[i] ?? NaN) - expected) / scale, `component ${i}`).toBeLessThan(5e-6);
    }
  });

  test("charged circular-emitter frequency agrees with metric contraction for signed Killing energy", async () => {
    const geometries = [-0.95, -0.5, 0, 0.5, 0.95].flatMap((spin) =>
      [-0.2, 0, 0.2].map((charge) => ({ spin, charge })),
    );
    geometries.push(
      { spin: 0.96, charge: 0.28 },
      { spin: 1 - 2 ** -24, charge: 0 },
      { spin: 0, charge: 1 },
      { spin: -1, charge: 0 },
    );
    const records = geometries.flatMap(({ spin, charge }) => {
      const space = kerrMetric({ spin: Math.fround(spin), charge: Math.fround(charge) });
      const inner = isco(space, 1);
      expect.assert(inner !== null);
      return [inner * 1.001, 16, 64].flatMap((radius) =>
        [
          [1, -3],
          [1, 3],
          [0, -3],
          [-0.01, -3],
          [0, 3],
        ].map(([energy = 0, momentum = 0]) => [
          space.spin,
          space.charge,
          radius,
          energy,
          momentum,
          space.roots.discriminant,
          0,
          0,
        ]),
      );
    });
    const inputs = new Float32Array(records.flat());
    const result = await computeReadback(
      `${source}
    struct Input { space: vec4f, momentum: vec4f }
    @group(0) @binding(0) var<storage, read> inputs: array<Input>;
    @group(0) @binding(1) var<storage, read_write> outputs: array<vec2f>;
    @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
      let p = inputs[id.x];
      outputs[id.x] = emitter_frequency(p.space.x, p.space.y, p.space.w, p.momentum.x, p.space.z, p.momentum.y);
    }`,
      inputs,
      records.length * 2,
      records.length,
      [],
      "probe",
    );
    for (let index = 0; index < records.length; index++) {
      const [spin = NaN, charge = NaN, radius = NaN, energy = NaN, momentum = NaN] =
        inputs.subarray(index * 8, index * 8 + 5);
      const emitter = circularOrbit(kerrMetric({ spin, charge }), radius, 1);
      expect.assert(emitter, "Missing timelike reference emitter.");
      const contraction = emitter.ut * (energy - emitter.omega * momentum);
      const frequency = result[index * 2] ?? NaN;
      const omega = result[index * 2 + 1] ?? NaN;
      expect(Math.abs(frequency / contraction - 1)).toBeLessThan(3e-6);
      expect(Math.abs(omega / emitter.omega - 1)).toBeLessThan(5e-7);
    }
  });

  test("a near-comoving ray retains its momentum at an extremal inner edge", async () => {
    // Extremal Kerr at the equator with E = 1/2, L = 1 and pθ = 0.
    // R = r²(r−1)²[(1+2/r)/4 − χ]. Choose a profile with χ → 3/4
    // at the horizon so that the local radial motion is small but nonzero.
    const r = 1 + 2 ** -13;
    const cutoff = 1.5 / (r * r + 1);
    const radial = r * (r - 1) * Math.sqrt((1 + 2 / r) / 4 - cutoff);
    const scene = createScene({
      ...initialScene,
      space: { spin: 1, charge: 0 },
      disk: { inner: r, outer: 2, model: "prescribed" },
      plasma: { density: 1.5e20 / plasmaFrequencySquared, frequencyGHz: 10, radius: 1, heating: 0 },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const frame = new Float32Array(opticalFrameLanes);
    writeOpticalFrame(
      frame,
      new Int32Array(frame.buffer),
      scene.value,
      { appearance: initialAppearance, time: 0, view: "image" },
      1,
      1,
    );
    const result = await computeReadback(
      `${source}
      @group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
      @group(0) @binding(2) var<storage, read> radial: f32;
      @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
        let r = optical_frame.space.z;
        let chart = select(-1.0, 1.0, id.x == 1u);
        let g = kerr_geometry(vec2f(1, 0), vec3f(r, 1.570796326794897, 0), chart);
        let motion = kerr_motion_data(g, vec4f(0.5, -chart * radial, 0, 1), 0);
        var path = kerr_initial(g, 0, motion);
        path.plasma = optical_frame.plasma.xy;
        let orbit = disk_orbit(g, sqrt(r), 0, 1);
        let frequency = disk_frequency(g, orbit, motion.constants.xy);
        let tangent = kerr_tangent(kerr_condition(path));
        let speed = disk_speed(g, tangent, orbit, frequency);
        let drift = disk_drift(g, motion.constants.xy, 1, orbit.shift, tangent.chart.z);
        result[id.x] = vec4f(frequency, speed, drift, tangent.chart.x);
      }`,
      frame,
      8,
      2,
      [new Float32Array([radial])],
      "probe",
    );
    // Evaluate the prograde Kerr frequency analytically and recover
    // speed from the scalar dispersion law in double precision.
    const root = Math.sqrt(r);
    const frequency = (r + root + 1) / (2 * r ** 0.75 * Math.sqrt(root + 2));
    const speed = Math.sqrt(frequency ** 2 - cutoff);
    // Reverse the radial velocity with the chart. The local relative
    // phase rate is unchanged. Discarding the low part of 1/r loses it.
    const drag = ((r * r - 1) / 2 - radial) / (r - 1) ** 2;
    const drift = 0.5 + drag - (0.5 + (r * r + 1) * drag) / (1 + r ** 1.5);
    for (const i of [0, 4]) {
      expect(Math.abs((result[i] ?? NaN) - frequency)).toBeLessThan(3e-6);
      expect(Math.abs((result[i + 1] ?? NaN) - speed)).toBeLessThan(3e-6);
      expect(Math.abs((result[i + 2] ?? NaN) - drift)).toBeLessThan(1e-6);
      expect(Math.abs((result[i + 3] ?? NaN) / radial - (i === 0 ? 1 : -1))).toBeLessThan(1e-6);
    }
  });

  test("GPU thermal radiation agrees with direct CIE integration and endpoint frequency", async () => {
    const temperatures = [
      0,
      99,
      100,
      6500,
      100_000_008,
      1e15,
      ...Array.from({ length: 256 }, (_, i) => 480 * (1e11 / 480) ** (i / 255)),
    ];
    const space = kerrMetric({ spin: Math.fround(0.7), charge: Math.fround(0.2) });
    const rows = temperatures.map(Math.fround).map((temperature) => ({
      temperature,
      emitted: temperature,
      energy: 0,
      angular: 0,
    }));
    const emitter = circularOrbit(space, 6, 1);
    expect.assert(emitter);
    for (const angular of [-3, 3]) {
      const energy = Math.fround(0.9);
      const shift = 1 / (emitter.ut * (energy - emitter.omega * angular));
      rows.push({ temperature: 6500 * shift, emitted: 6500, energy, angular });
    }
    const result = await computeReadback(
      `${source}
      @group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
      @group(0) @binding(1) var<storage, read_write> outputs: array<vec4f>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = inputs[id.x];
        var temperature = p.x;
        if (p.y != 0) {
          let emitter = emitter_frequency(${space.spin}, ${space.charge}, p.y, p.z, 6, ${space.roots.discriminant});
          temperature = observed_temperature(p.x, emitter.x);
        }
        if (p.w != 0) { temperature = observed_temperature(p.x, p.w); }
        outputs[id.x] = blackbody_radiance(temperature);
      }`,
      new Float32Array([
        ...rows.flatMap(({ emitted, energy, angular }) => [emitted, energy, angular, 0]),
        1e30,
        0,
        0,
        1e-20,
      ]),
      (rows.length + 1) * 4,
      rows.length + 1,
      [createBlackbodyTable()],
      "main",
    );
    const normalization = blackbodyXYZ(6500)[1];
    for (const [i, { temperature }] of rows.entries()) {
      const expected = xyzToLinearRGB(blackbodyXYZ(temperature)).map(
        (value) => value / normalization,
      );
      const scale = Math.max(...expected.map(Math.abs));
      expect(result[i * 4 + 3]).toBe(1);
      for (const [channel, target] of expected.entries()) {
        expect(
          Math.abs((result[i * 4 + channel] ?? NaN) - target),
          `${temperature} K`,
        ).toBeLessThan(5e-5 * scale + 1e-16);
      }
    }
    // Overflow in the redshifted temperature is missing work, unlike a cold source.
    expect(result.at(-1)).toBe(0);
  });
});

gpuTest(
  "a steady disk pixel follows the Schwarzschild surface flux, angular response and redshift",
  async ({ device, optics }) => {
    const radius = 65;
    const impact = 10;
    const energy = Math.sqrt(1 - 2 / radius);
    const angle = Math.asin((impact * energy) / radius);
    const result = createScene({
      space: { spin: 0, charge: 0 },
      observer: { radius, inclination: 0, azimuth: 0, fieldOfView: 1, motion: { kind: "static" } },
      camera: { forward: [-Math.cos(angle), Math.sin(angle), 0], up: [0, 0, 1] },
      massSolar: 10,
      disk: { inner: "isco", outer: 14, model: "steady", accretionRate: 1e14 },
    });
    if (!result.ok) {
      throw new Error(result.error);
    }
    const encoder = device.createCommandEncoder();
    const image = optics.encode(encoder, result.value, 1, 1, {
      appearance: initialAppearance,
      time: 234,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    const [ray, pixel] = await Promise.all([optics.inspect(), readPixels(device, image.stokes)]);
    if (ray.kind !== "surface" || ray.frequency?.source !== "surface") {
      throw new Error("Expected one direct disk image.");
    }
    const r = ray.frequency.radius;
    const shift = Math.sqrt(1 - 3 / r) / energy;
    expect(ray.frequency.shift).toBeCloseTo(shift, 5);
    const mu = (shift * energy * impact) / r;
    const atmosphere = createAtmosphereTable();
    const location = mu * (atmosphere.length / 4 - 1);
    const lower = Math.floor(location);
    const mix = location - lower;
    const angular =
      (1 - mix) * (atmosphere[lower * 4] ?? NaN) + mix * (atmosphere[lower * 4 + 4] ?? NaN);
    const c = 299792458;
    const flux = (kerrFlux(0, 6, r) * 1e14 * c ** 2) / ((10 * 1.3271244e20) / c ** 2) ** 2;
    const temperature = (flux / 5.670374419e-8) ** 0.25 * shift;
    expect(temperature).toBeGreaterThan(1_000_000);
    const rgb = xyzToLinearRGB(blackbodyXYZ(temperature));
    for (const [channel, value] of rgb.entries()) {
      const expected = (value * angular) / blackbodyXYZ(6500)[1];
      expect(Math.abs((pixel[channel] ?? NaN) / expected - 1)).toBeLessThan(0.001);
    }
  },
);
