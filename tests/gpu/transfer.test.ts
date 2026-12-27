import { expect } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import transport from "../../src/gpu/wgsl/imaging/transport.wgsl?raw";
import { chartPrimitives } from "../../src/physics/atlas.ts";
import { inner, kerrGeometry } from "../../src/physics/geometry.ts";
import type { FourVector } from "../../src/physics/geometry.ts";
import { plasmaProfile } from "../../src/physics/plasma.ts";
import { changeTriadChart } from "../../src/physics/transport.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { createScene } from "../../src/scene/scene.ts";
import { comovingColumn, radialColumn } from "../reference/disk.ts";
import { equatorialCloud } from "../reference/structure.ts";
import { computeReadback, readPixels, test } from "./compute.ts";

test("analytic propagation of a uniform slab agrees for one cell and two half cells", async () => {
  const depths = new Float32Array([0, 1e-7, 0.001, 0.05, 0.051, 1, 10, 60]);
  const result = await computeReadback(
    transport +
      `
    @group(0) @binding(0) var<storage, read> depth: array<f32>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn run(@builtin(global_invocation_id) id: vec3u) {
      let n = 1u + id.x % 2u;
      var cell = empty_transfer();
      for (var i = 0u; i < n; i++) {
        cell = propagate(cell, vec3f(5), vec3f(-0.25), vec3f(0.5), depth[id.x / 2u], 1 / f32(n));
      }
      output[id.x] = vec4f(cell.intensity.x, cell.q.x, cell.u.x, cell.transmission);
    }`,
    depths,
    depths.length * 8,
    depths.length * 2,
  );
  for (const [index, depth] of depths.entries()) {
    const integral = depth === 0 ? 1 : -Math.expm1(-depth) / depth;
    const expected = [5 * integral, -0.25 * integral, 0.5 * integral, Math.exp(-depth)];
    for (let lane = 0; lane < 8; lane++) {
      const ratio = (result[index * 8 + lane] ?? NaN) / (expected[lane % 4] ?? NaN);
      expect(Math.abs(ratio - 1)).toBeLessThan(4e-6);
    }
  }
});

test("grazing, departing and coplanar rays select the correct first disk event", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const radius = 29.75,
    hit = 10;
  const lapse = Math.sqrt(1 - 2 / radius);
  const trace = (offset: number, slope: number, outer = 14) => {
    const scene = createScene({
      space: { spin: 0, charge: 0 },
      observer: {
        radius,
        inclination: Math.PI / 2 - offset,
        azimuth: 1.45,
        fieldOfView: 0.34,
        motion: { kind: "static" },
      },
      disk: { inner: 6, outer, accretionRate: null },
      camera: { forward: [-1, slope, 0], up: [0, 0, 1] },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const encoder = device.createCommandEncoder();
    optics.encode(encoder, scene.value, 1, 1, {
      appearance: { ...initialAppearance, diskThickness: 0, diskStructure: 0 },
      time: 0,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    return optics.inspect();
  };
  for (const offset of [-1e-8, 1e-8]) {
    // First order in the small Schwarzschild impact parameter b:
    // Δθ = b(1/r_hit − 1/r_obs), sin α = b√(1−2/r_obs)/r_obs.
    // Both launch angles round to π/2 as scalars in f32.
    const slope = (offset * lapse) / (radius / hit - 1);
    // The inspector borrows this frame's single uniform buffer.
    // oxlint-disable-next-line no-await-in-loop
    const ray = await trace(offset, slope);
    expect(ray.equatorialCrossings).toBe(1);
    if (ray.frequency?.source !== "surface") {
      throw new Error("Expected an opaque disk hit.");
    }
    expect(Math.abs(ray.frequency.radius - hit)).toBeLessThan(4e-5);
    expect(ray.frequency.shift).toBeCloseTo(Math.sqrt(1 - 3 / hit) / lapse, 5);
  }
  // The product of consecutive latitudes can round to zero even though
  // both positions are strictly on the same side of the equator.
  expect(await trace(0, 1e-20)).toMatchObject({ kind: "singularity", equatorialCrossings: 0 });
  const coplanar = await trace(0, 0);
  expect(coplanar).toMatchObject({ kind: "surface", equatorialCrossings: 0 });
  expect(coplanar.points.at(-1)?.radius).toBeCloseTo(14, 5);

  // Chromium 161 / Metal 3. Start one f32 ulp outside the disk. For
  // u=1/r the meridional orbit satisfies u″=3u²−u, u′(0)=lapse/(radius·slope).
  // At 0.00038 rad the quadratic expansion puts the two crossings
  // 3.61e-7 M inside and 3.17e-7 M outside (remainder below 1e-11 M).
  const edge = radius - 2 ** -19;
  expect((await trace(0.00038, 2600, edge)).kind).toBe("surface");
  expect((await trace(0.00038, 3100, edge)).kind).toBe("infinity");
});

test("a dark column transmits a bright sky below 10⁻⁴ and a hot column preserves signed Stokes light", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const scene = createScene({
    space: { spin: 0, charge: 0 },
    observer: {
      radius: 5,
      inclination: Math.PI / 2,
      azimuth: 1.45,
      fieldOfView: 0.05,
      motion: { kind: "static" },
    },
    disk: { inner: 6, outer: 14, accretionRate: null },
    // The axial jet spans both disk edges but never touches this ray.
    jet: initialJet,
    camera: { forward: [1, 0, 0], up: [0, -1, 0] },
  });
  if (!scene.ok) {
    throw new Error(scene.error);
  }
  const observe = async (
    diskOpticalDepth: number,
    diskTemperature: number,
    skyBrightness: number,
    cloudTime?: number,
  ) => {
    const encoder = device.createCommandEncoder();
    const image = optics.encode(encoder, scene.value, 1, 1, {
      appearance: {
        ...initialAppearance,
        diskTemperature,
        diskThickness: 0.04,
        diskStructure: cloudTime === undefined ? 0 : 1,
        diskOpticalDepth,
        skyBrightness,
      },
      time: cloudTime ?? 0,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    const [ray, i, q, u] = await Promise.all([
      optics.inspect(),
      readPixels(device, image.stokes),
      readPixels(device, image.stokes, 0, 1),
      readPixels(device, image.stokes, 0, 2),
    ]);
    expect(i[3]).toBe(1);
    return { ray, i, q, u };
  };
  const sky = await observe(1e-10, 1000, 64);
  const dark = await observe(1.4, 1000, 64);
  const hot = await observe(1.4, 7000, 0);
  const reference = radialColumn(1.4, 2048);
  expect(dark.ray.kind).toBe("infinity");
  expect(dark.ray.transmission).toBeLessThan(1e-4);
  expect(Math.abs(dark.ray.transmission / reference.transmission - 1)).toBeLessThan(0.001);
  expect(hot.ray.frequency?.source).toBe("disk");
  for (const [lane, value] of reference.rgb.entries()) {
    const transmitted = (sky.i[lane] ?? NaN) * reference.transmission;
    expect(transmitted).toBeGreaterThan(1e-6);
    expect(Math.abs((dark.i[lane] ?? NaN) - transmitted)).toBeLessThan(
      0.002 * transmitted + 2 ** -24,
    );
    expect(Math.abs((hot.i[lane] ?? NaN) / value - 1)).toBeLessThan(0.002);
    expect(Math.abs((hot.q[lane] ?? NaN) / value + 0.11713)).toBeLessThan(0.0003);
    expect(hot.u[lane]).toBeCloseTo(0, 6);
  }
  const opaque = await observe(20, 7000, 0);
  expect(opaque.ray.kind).toBe("opacity");
  if (opaque.ray.frequency?.source !== "disk") {
    throw new Error("Expected the peak of the emitting disk column.");
  }
  // Near the peak, a transfer cell spans about 0.01 M. Using the
  // entrance transmission at the midpoint selects the next cell.
  const peak = radialColumn(20, 4096).radius;
  expect(Math.abs(opaque.ray.frequency.radius - peak)).toBeLessThan(0.006);
  expect(opaque.ray.transmission).toBe(0);
  expect(opaque.i[0]).toBeGreaterThan(0);

  // Compare the filtered image against fully resolved noise before the
  // nonlinear opacity and Planck transforms. Span one cohort in six samples.
  let referenceLight = 0;
  let error = 0;
  for (let phase = 0; phase < 6; phase++) {
    const time = (4 * Math.PI * 6 ** 1.5 * phase) / 6;
    const cloud = equatorialCloud(scene.value.observer.azimuth, time);
    const expected = radialColumn(0.12, 2048, cloud);
    // oxlint-disable-next-line no-await-in-loop
    const image = await observe(0.12, 7000, 0, time);
    for (const [index, value] of expected.rgb.entries()) {
      referenceLight += Math.abs(value);
      error += Math.abs((image.i[index] ?? NaN) - value);
    }
  }
  expect(error / referenceLight).toBeLessThan(0.018);
});

test("near comoving cutoff both volume columns survive and a grazing surface keeps its edge", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  // Chromium 161 on Apple Metal 3 lost the full fan around the 8.125 M turn
  // to cancellation in ε²−χ. A control disk at 22–24 M never lost the ray.
  const plasma = { density: 2215429255883.5176, radius: 10, frequencyGHz: 10, heating: 0 };
  const ref = comovingColumn(plasmaProfile(plasma).amplitude, 4096);
  for (const chart of ["ingoing", "outgoing"] as const) {
    const scene = createScene({
      space: { spin: 0, charge: 0 },
      observer: {
        radius: 65,
        inclination: Math.PI / 2,
        fieldOfView: 0.3,
        azimuth: 1.45,
        chart,
        motion: { kind: "static" },
      },
      plasma,
      disk: { inner: 6, outer: 14, accretionRate: null },
      camera: { forward: [-Math.sqrt(1 - ref.sine ** 2), 0, -ref.sine], up: [0, -1, 0] },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const command = device.createCommandEncoder();
    const image = optics.encode(command, scene.value, 1, 1, {
      appearance: {
        ...initialAppearance,
        diskStructure: 0,
        diskTemperature: 7000,
        diskThickness: 0.04,
        diskOpticalDepth: 0.1,
        skyBrightness: 0,
      },
      time: 0,
      view: "image",
    });
    device.queue.submit([command.finish()]);
    // The two charts share the device and its current frame uniform.
    // oxlint-disable-next-line no-await-in-loop
    const [ray, pixel] = await Promise.all([optics.inspect(), readPixels(device, image.stokes)]);
    expect(ray.kind).toBe("infinity");
    expect(Math.min(...ray.points.map((point) => point.radius))).toBeCloseTo(ref.turn, 3);
    expect(Math.abs(ray.transmission / ref.transmission - 1)).toBeLessThan(0.0003);
    expect(pixel[3]).toBe(1);
    expect(Math.abs((pixel[0] ?? NaN) / ref.brightness - 1)).toBeLessThan(0.002);

    // Move a coplanar surface edge to the comoving turn. The old dense
    // radius reported hits outside the annulus, some with missing weight.
    const edge = 8.125;
    const thin = createScene({
      ...scene.value,
      observer: { ...scene.value.observer, fieldOfView: 4e-8 },
      disk: { ...scene.value.disk, outer: edge },
    });
    if (!thin.ok) {
      throw new Error(thin.error);
    }
    const encoder = device.createCommandEncoder();
    const strip = optics.encode(encoder, thin.value, 32, 1, {
      appearance: { ...initialAppearance, diskStructure: 0, diskThickness: 0, skyBrightness: 0 },
      time: 0,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    // oxlint-disable-next-line no-await-in-loop
    const samples = await readPixels(device, strip.stokes);
    expect(samples.filter((_, i) => i % 4 === 3).every((weight) => weight === 1)).toBe(true);
    expect(samples[0]).toBe(0);
    expect(samples[31 * 4]).toBeGreaterThan(0);
    // Outside 8.125 M the effective potential decreases strictly. Its
    // sign test at the edge is sufficient for these quantized launches.
    const cutoff = plasmaProfile(plasma).amplitude / (edge ** 2 + 100);
    for (const column of [8, 16, 20]) {
      // oxlint-disable-next-line no-await-in-loop
      const path = await optics.inspect([(column + 0.5) / 32, 0.5]);
      const launch = path.points[0];
      if (!launch) {
        throw new Error("Missing launch state.");
      }
      const reaches =
        launch.energy ** 2 >= (1 - 2 / edge) * ((launch.angularMomentum / edge) ** 2 + cutoff);
      expect(path.kind).toBe(reaches ? "surface" : "infinity");
      if (reaches) {
        expect(path.frequency?.source).toBe("surface");
      }
    }
  }
});

test("principal and neighboring rays keep the signed Milne screen through a chart change", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  const observer = {
    radius: 5.5,
    inclination: Math.PI / 2 - 0.15,
    azimuth: 1.45,
    chart: "outgoing",
    fieldOfView: 1e-6,
    motion: { kind: "regular" },
  } as const;
  const base = createScene({
    space: { spin: 0.9, charge: 0.35 },
    observer,
    disk: { inner: 6, outer: 17, accretionRate: null },
  });
  if (!base.ok) {
    throw new Error(base.error);
  }
  const {
    space,
    prepared: { geometry, frame },
  } = base.value;
  // Specify the ingoing principal direction in an outgoing camera's own tetrad.
  const angle = 2 * (chartPrimitives(space, observer.radius)?.[0] ?? NaN);
  const incoming = kerrGeometry(space, {
    ...observer,
    azimuth: observer.azimuth + angle,
    chart: "ingoing",
  });
  if (!incoming) {
    throw new Error("Regular chart overlap required.");
  }
  const [, x, y, z] = incoming.principal;
  const axes = changeTriadChart(
    incoming,
    [[1, -x, -y, -z], incoming.polar, incoming.azimuthal],
    -angle,
  );
  if (!axes) {
    throw new Error("Principal screen unavailable.");
  }
  const invert = (v: FourVector) =>
    [
      -inner(geometry, v, frame.radial),
      -inner(geometry, v, frame.polar),
      -inner(geometry, v, frame.azimuthal),
    ] as const;
  const scene = createScene(
    { ...base.value, camera: { forward: invert(axes[0]), up: invert(axes[1]) } },
    base.value,
  );
  if (!scene.ok) {
    throw new Error(scene.error);
  }
  const encoder = device.createCommandEncoder();
  const image = optics.encode(encoder, scene.value, 3, 3, {
    appearance: {
      ...initialAppearance,
      skyBrightness: 0,
      diskStructure: 0,
      diskTemperature: 10000,
      diskOpticalDepth: 0.8,
      diskThickness: 0.12,
    },
    time: 0,
    view: "image",
  });
  device.queue.submit([encoder.finish()]);
  const [i, q, u] = await Promise.all([
    readPixels(device, image.stokes),
    readPixels(device, image.stokes, 0, 1),
    readPixels(device, image.stokes, 0, 2),
  ]);
  // Project dz into the emitter rest space by adding a multiple of p
  // to each parallel screen vector. In the ingoing principal chart this
  // gives Nφ/Nθ = Ωr cosθ/(1−aΩ) = √(r−q²) cosθ/r. Positive cell weights
  // place the resultant doubled angle between the two endpoint values.
  const phaseAt = (r: number) =>
    2 * Math.atan((Math.sqrt(r - space.charge ** 2) * Math.cos(observer.inclination)) / r);
  for (let index = 0; index < i.length; index += 4) {
    const intensity = i[index] ?? NaN;
    expect(intensity).toBeGreaterThan(0);
    const cosine = (q[index] ?? NaN) / intensity;
    const sine = (u[index] ?? NaN) / intensity;
    // μ lies in [0.118, 0.139]. Milne fractions at 0.10 and 0.15
    // bracket the local values, allowing for the small angle spread.
    const fraction = Math.hypot(cosine, sine);
    expect(fraction).toBeGreaterThan(0.06312 * Math.cos(phaseAt(6) - phaseAt(17)));
    expect(fraction).toBeLessThan(0.07449);
    const phase = Math.atan2(-sine, -cosine);
    expect(phase).toBeGreaterThan(phaseAt(17));
    expect(phase).toBeLessThan(phaseAt(6));
  }
});

test("normal incidence on the disk axis has a continuous, unpolarized limit", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
  // A thick column's tails reach the axis. A normal defined by ∇cosθ
  // vanished there and gave 11.713% polarization just 10⁻⁸ rad away.
  const axis = async (inclination: number) => {
    const axial = createScene({
      space: { spin: 0, charge: 0 },
      observer: {
        radius: 65,
        inclination,
        azimuth: 0.2,
        fieldOfView: 0.5,
        motion: { kind: "static" },
      },
      disk: { inner: 6, outer: 14, accretionRate: null },
    });
    if (!axial.ok) {
      throw new Error(axial.error);
    }
    const command = device.createCommandEncoder();
    const sample = optics.encode(command, axial.value, 1, 1, {
      appearance: {
        ...initialAppearance,
        diskTemperature: 30000,
        diskThickness: 0.2,
        diskStructure: 1,
        diskOpticalDepth: 100,
        skyBrightness: 0,
      },
      time: 0,
      view: "image",
    });
    device.queue.submit([command.finish()]);
    const [intensity, q, u] = await Promise.all([
      readPixels(device, sample.stokes),
      readPixels(device, sample.stokes, 0, 1),
      readPixels(device, sample.stokes, 0, 2),
    ]);
    // At 10⁻⁸ rad, f32 cos θ is exactly one while the Cartesian transverse
    // components still resolve the meridian. Inspection must keep it.
    const launch = (await optics.inspect()).points[0];
    expect(launch?.inclination).toBeCloseTo(inclination, 12);
    if (inclination === 0) {
      expect(launch?.azimuth).toBeNull();
      expect(launch?.polarMomentum).toBeNull();
    } else {
      expect(launch?.azimuth).toBeCloseTo(0.2, 6);
      expect(launch?.polarMomentum).not.toBeNull();
    }
    const light = intensity[0] ?? NaN;
    expect(light).toBeGreaterThan(0);
    expect(Math.hypot(q[0] ?? NaN, u[0] ?? NaN)).toBeLessThan(1e-4 * light);
    return light;
  };
  const center = await axis(0);
  const adjacent = await axis(1e-8);
  expect(Math.abs(adjacent / center - 1)).toBeLessThan(0.002);
});
