import { expect, test } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import { opticalSource } from "../../src/gpu/optics/shaders.ts";
import mediumSource from "../../src/gpu/wgsl/geodesics/medium.wgsl?raw";
import { kerrMetric } from "../../src/physics/geometry.ts";
import { heatingProfile, plasmaFrequencySquared, plasmaProfile } from "../../src/physics/plasma.ts";
import type { RayPath, RayPoint } from "../../src/physics/ray-path.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import { createScene } from "../../src/scene/scene.ts";
import { heatedTransit } from "../reference/heated.ts";
import { computeReadback, readPixels, test as gpuTest } from "./compute.ts";
import { geodesics, orbitInput } from "./geodesics.ts";

test("a five-ulp radial step orders the equator and the edge in both optical flows", async () => {
  // In a linear step the boundary lies at 2/5. At 3/8 and 7/16 the
  // absolute coordinate rounds to the same f32 value, on opposite sides.
  // Add −8t²(1−t)² ulp in the heated flow. Its crossing moves to 1/2.
  const edge = Math.fround(100.1);
  const ulp = 2 ** -17;
  const result = await computeReadback(
    `${Object.values(opticalSource).join("\n")}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn probe() {
      let r = input[0];
      var path: KerrOrbit;
      var step: KerrStep;
      path.state.radial.x = r.x;
      step.state.radial.x = r.y;
      path.state.direction.x = 1;
      step.state.direction.x = 1;
      step.first.radial.x = r.w;
      step.last.radial.x = r.w;
      let a = kerr_surface(path, step, -1, false, r.z);

      var state: HeatState;
      var first: HeatState;
      var heated: HeatStep;
      state.position = vec4f(r.x, 1, 0, 0);
      first.position.x = r.w;
      heated.state.position = vec4f(r.y, 1, 0, 0);
      heated.last = first;
      heated.quartic.position.x = input[1].x;
      let b = heat_surface(state, first, heated, -1, false, r.z);
      let span = vec2f(r.z, r.y);
      output[0] = vec4f(a.fraction, b.fraction,
        f32(inside_annulus(r.x - span, r.y - span, r.w, r.w, -1, 0.375, 0)),
        f32(inside_annulus(r.x - span, r.y - span, r.w, r.w, -1, 0.4375, 0)));
      // Equal endpoints with zero slopes hide two crossings when Q = −32.
      output[1] = vec4f(
        f32(inside_annulus(r.x - span, r.y - span, r.w, r.w, -1, 0.4375, input[1].x)),
        f32(inside_annulus(r.x - span, r.y - span, r.w, r.w, -1, 0.5625, input[1].x)),
        f32(event_ambiguous(1, 1, 0, 0, -1, -32)), f32(event_ambiguous(1, 1, 0, 0, -1, 32)));
    }`,
    new Float32Array([edge - 2 * ulp, edge + 3 * ulp, edge, -5 * ulp, -8 * ulp, 0, 0, 0]),
    8,
    1,
    [],
    "probe",
  );
  expect(result[0]).toBeCloseTo(0.4, 6);
  expect(result[1]).toBeCloseTo(0.5, 6);
  expect(Array.from(result.slice(2))).toEqual([0, 1, 0, 1, 1, 0]);
});

test("heated-plasma force and torque match derivatives at fixed BL coordinates", async () => {
  const space = kerrMetric({ spin: Math.fround(0.7), charge: Math.fround(0.2) });
  const plasma = { ...initialPlasma, heating: 4 };
  const profile = plasmaProfile(plasma);
  const heat = heatingProfile(plasma);
  if (!heat) {
    throw new Error("Heated profile required.");
  }
  await Promise.all(
    (["ingoing", "outgoing"] as const).map(async (chart) => {
      const point = { radius: 16, inclination: Math.fround(1.1), azimuth: Math.fround(0.3), chart };
      const sign = chart === "ingoing" ? 1 : -1;
      const { spin: a, charge: q } = space;
      const d = Math.sqrt(1 - a * a - q * q);
      const primitive = (r: number) => Math.log((r - 1 - d) / (r - 1 + d)) / (2 * d);
      const tortoise = (r: number) =>
        r + Math.log(r * r - 2 * r + a * a + q * q) + (2 - q * q) * primitive(r);
      const { radius: r, inclination: theta } = point;
      const phi = point.azimuth - sign * a * primitive(r);
      const phaseOrigin = Math.fround(10 * heat.frequency);
      const time = 2 - sign * tortoise(r);
      // Differentiate F = Σχ in BL coordinates. The two angular derivatives
      // give the torque projected on the azimuthal and axial directions.
      const scalar = (radius: number, polar: number, longitude: number) => {
        const s = (radius - heat.inner) / (heat.outer - heat.inner);
        const window = (4 * s * (1 - s)) ** 3;
        const phase =
          6 * (longitude + a * primitive(radius)) -
          heat.frequency * (time + tortoise(radius)) -
          phaseOrigin +
          2 * Math.PI * s;
        const wave = 0.5 * (1 + Math.sin(polar) ** 6 * Math.cos(phase));
        return (
          (profile.amplitude * radius ** 2) /
          (radius ** 2 + profile.scaleSquared) /
          (1 + heat.contrast * window * wave)
        );
      };
      const h = 1e-5;
      const [value, radial, azimuthal, axial] = [
        scalar(r, theta, phi),
        (scalar(r + h, theta, phi) - scalar(r - h, theta, phi)) / (2 * h),
        (scalar(r, theta - h, phi) - scalar(r, theta + h, phi)) / (4 * h),
        (scalar(r, theta, phi - h) - scalar(r, theta, phi + h)) / (4 * h),
      ] as const;
      const result = await computeReadback(
        `${geodesics}\n${mediumSource}
      @group(0) @binding(0) var<storage, read> input: array<vec4f>;
      @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
      fn heating_phase() -> f32 { return input[3].z; }
      @compute @workgroup_size(1) fn main() {
        let g = kerr_geometry(input[0].xy, vec3f(input[0].zw, input[1].x), input[1].y);
        let force = heat_force(input[0].xy, input[2].xy, vec4f(input[2].zw, input[3].xy), g.chart,
          g.radius, g.direction, input[1].z);
        output[0] = vec4f(force.value, force.radial, dot(force.torque, g.azimuthal), force.torque.z);
      }`,
        orbitInput(space, [
          point.radius,
          point.inclination,
          point.azimuth,
          sign,
          2,
          0,
          profile.amplitude,
          profile.scaleSquared,
          heat.inner,
          heat.outer,
          heat.contrast,
          heat.frequency,
          phaseOrigin,
          0,
        ]),
        4,
        1,
      );
      const [actual, slope, transverse, torque] = result;
      expect(Math.abs((actual ?? NaN) - value)).toBeLessThan(2e-6 * value);
      expect(Math.abs((slope ?? NaN) - radial)).toBeLessThan(2e-6 * Math.abs(radial));
      // A torque component passes through zero as the pattern rotates.
      // Measure both projections against the same vector scale.
      const error = Math.hypot((transverse ?? NaN) - azimuthal, (torque ?? NaN) - axial);
      expect(error).toBeLessThan(2e-6 * Math.hypot(azimuthal, axial));
    }),
  );
});

gpuTest(
  "the image and inspector launch just above cutoff at the coldest phase",
  async ({ device }) => {
    // Static Schwarzschild detector. At the trough the radial amplitude
    // is one f32 step below r²+r₀². Re-evaluating χ per pixel rounded it to 1.
    const r = 11.875;
    const amplitude = r * r + 100 - 2 ** -16;
    const s = (r - 10) / 20;
    const frequency = Math.fround(1.5 / 10 ** 1.5);
    const tortoise = r + 2 * Math.log(r - 2);
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (v) => v.dispose());
    const check = async (chart: "ingoing" | "outgoing", peak: 0 | 1) => {
      const scene = createScene({
        space: { spin: 0, charge: 0 },
        observer: {
          radius: r,
          inclination: Math.PI / 2,
          azimuth: (Math.PI * (1 - 2 * s)) / 6,
          chart,
          fieldOfView: 1,
          motion: { kind: "static" },
        },
        disk: { inner: 6, outer: 9, accretionRate: null },
        camera: { forward: [0, -1, 0], up: [1, 0, 0] },
        plasma: {
          ...initialPlasma,
          density: (amplitude * 1e20) / (plasmaFrequencySquared * 100),
          heating: 3,
        },
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      // Same ingoing event in each chart. A polar launch has pθ = r n.
      const time =
        ((2000 + peak) * Math.PI) / frequency - (chart === "outgoing" ? 2 * tortoise : 0);
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, scene.value, 1, 1, {
        appearance: initialAppearance,
        time,
        view: "image",
      });
      device.queue.submit([encoder.finish()]);
      expect((await readPixels(device, image.stokes))[3]).toBe(1);
      const launch = (await optics.inspect()).points[0];
      const ratio = 1 + peak * 3 * 64 * (s * (1 - s)) ** 3;
      const expected = r * Math.sqrt(1 - amplitude / ((r * r + 100) * ratio));
      expect(Math.abs((launch?.polarMomentum ?? NaN) / expected - 1)).toBeLessThan(1e-6);
    };
    // The inspector borrows the last submitted frame.
    await check("ingoing", 0);
    await check("outgoing", 0);
    await check("ingoing", 1);
    await check("outgoing", 1);
  },
);

gpuTest(
  "heated transits and a radial turn preserve helical energy and reach the BL exit",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (v) => v.dispose());
    const plasma = { ...initialPlasma, heating: 4 };
    const profile = plasmaProfile(plasma);
    const heat = heatingProfile(plasma);
    if (!heat) {
      throw new Error("Missing heated annulus.");
    }
    const leg = async (chart: "ingoing" | "outgoing") => {
      const outward = chart === "ingoing";
      const scene = createScene({
        space: { spin: 0.7, charge: 0.2 },
        observer: {
          radius: outward ? 8 : 34,
          inclination: 1.11,
          azimuth: 0.37,
          fieldOfView: 1,
          chart,
          motion: { kind: "regular" },
        },
        disk: { inner: 6, outer: 14, accretionRate: null },
        camera: { forward: [outward ? 1 : -1, -0.08, 0.04], up: [0, -1, 0] },
        plasma,
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      // Freeze the disk. The annulus is now the only time-dependent source.
      // At 1000 periods f32 absolute time erased increments of the heated leg.
      const render = async (time: number) => {
        const encoder = device.createCommandEncoder();
        const image = optics.encode(encoder, scene.value, 128, 80, {
          appearance: { ...initialAppearance, diskStructure: 0 },
          time,
          view: "image",
        });
        device.queue.submit([encoder.finish()]);
        return readPixels(device, image.stokes);
      };
      const initial = await render(12);
      const ray = await optics.inspect();
      // In the outer detector this ray turns at about 10.89 M. The old
      // third-order leg drifted by 0.0027 in L before returning to 30 M.
      const returning = outward ? null : await optics.inspect([0.3125, 0.5]);
      const shift = 1000 * ((2 * Math.PI) / heat.frequency);
      const late = await render(12 + shift);
      const replay = await optics.inspect();
      let error = 0,
        flux = 0,
        missing = 0;
      for (const [i, value] of initial.entries()) {
        const other = late[i] ?? NaN;
        if (i % 4 === 3) {
          if (value !== 1 || other !== 1) {
            missing++;
          }
        } else {
          error += Math.abs(other - value);
          flux += Math.abs(value);
        }
      }
      expect(missing).toBe(0);
      expect(error / flux).toBeLessThan(1e-4);
      const entryRadius = outward ? heat.inner : heat.outer;
      const exitRadius = outward ? heat.outer : heat.inner;
      const measure = (path: RayPath, expectedRadius: number) => {
        const first = path.points.findIndex((p) => Math.abs(p.radius - entryRadius) < 5e-6);
        const last = path.points.findIndex(
          (p, i) =>
            i > first &&
            Math.min(Math.abs(p.radius - heat.inner), Math.abs(p.radius - heat.outer)) < 5e-6,
        );
        const entry = path.points[first],
          exit = path.points[last];
        if (!entry || !exit) {
          throw new Error(`Missing heated boundary in ${chart} ${path.kind} ray.`);
        }
        expect(Math.abs(exit.radius - expectedRadius)).toBeLessThan(5e-6);
        const helical = (p: RayPoint) => p.energy - (heat.frequency * p.angularMomentum) / 6;
        const drift = Math.max(
          ...path.points.slice(first, last + 1).map((p) => Math.abs(helical(p) - helical(entry))),
        );
        const reference = heatedTransit(scene.value.space, profile, heat, entry, 512);
        const coarse = heatedTransit(scene.value.space, profile, heat, entry, 128);
        return { chart, entry, exit, drift, reference, coarse };
      };
      const center = measure(ray, exitRadius);
      const laterExit = replay.points.find((point) => Math.abs(point.radius - exitRadius) < 5e-6);
      expect(Math.abs((laterExit?.time ?? NaN) - shift - center.exit.time)).toBeLessThan(0.003);
      return returning ? [center, measure(returning, entryRadius)] : [center];
    };
    // Both scenes and all three inspection points borrow one set of GPU targets.
    const results = [...(await leg("ingoing")), ...(await leg("outgoing"))];
    for (const { entry, exit, chart, reference, coarse, drift } of results) {
      expect(entry.chart).toBe(chart);
      expect(exit.chart).toBe(chart);
      expect(drift).toBeLessThan(2e-6);
      expect(Math.abs(exit.energy - entry.energy)).toBeGreaterThan(1e-5);
      expect(reference.residual).toBeLessThan(1e-8);
      for (const [field, tolerance] of [
        ["radius", 5e-6],
        ["inclination", 2e-5],
        ["azimuth", 2e-5],
        ["time", 0.0005],
        ["polarMomentum", 0.0003],
        ["energy", 2e-6],
        ["angularMomentum", 0.0003],
      ] as const) {
        expect(Math.abs(reference[field] - coarse[field])).toBeLessThan(1e-6);
        const error = Math.abs(reference[field] - (exit[field] ?? NaN));
        expect(error, `${chart} ${field}`).toBeLessThan(tolerance);
      }
    }
  },
);
