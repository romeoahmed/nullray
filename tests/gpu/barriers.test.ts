import * as fc from "fast-check";
import { expect, test } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import barrierSource from "../../src/gpu/wgsl/geodesics/barriers.wgsl?raw";
import { initialAppearance } from "../../src/scene/appearance.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import { createScene, initialScene } from "../../src/scene/scene.ts";
import { dyadic } from "../reference/dyadic.ts";
import { computeReadback, readPixels, test as gpuTest } from "./compute.ts";
import { geodesics, orbitInput } from "./geodesics.ts";

/** Exact sign after clearing the positive plasma denominator; no floating point cancellation. */
function potentialSign(values: readonly number[]): bigint {
  const [a = 0n, q = 0n, e = 0n, l = 0n, c = 0n, r = 0n, amplitude = 0n, scale = 0n, tail = 0n] =
    values.map(dyadic);
  const unit = 1n << 149n;
  const r2 = r * r;
  const p = e * (r2 + a * a) - a * l * unit;
  const delta = r2 - 2n * r * unit + a * a + q * q;
  const difference = l * unit - a * e;
  const k = difference * difference + (c + tail) * unit ** 3n;
  const denominator = r2 + scale * unit;
  return (p * p - delta * k) * denominator - delta * amplitude * r2 * unit ** 3n;
}

const finite = (min: number, max: number) => fc.double({ min, max, noNaN: true });

test("radial source-exclusion signs agree with exact dyadic arithmetic", async () => {
  const fixed: number[][] = [];
  for (const e of [-1, 0, 1]) {
    for (const radius of [0, 1, 3, 4, 10]) {
      for (const amplitude of [0, 20]) {
        fixed.push([0.7, 0.2, e, 0, 30, radius, amplitude, 4]);
      }
    }
  }
  const cancellation = fixed.length;
  // Exact cancellation and tiny perturbations must never become an invented forbidden region.
  for (const c of [0, 2 ** -149, -(2 ** -149), 2 ** -22, -(2 ** -22)]) {
    fixed.push([0.7, 0, 1, 0.2, c, 0, 0, 1]);
  }
  // At r_o = 1.4 M, pixel (295,104), settling sample 14 (zero-based) at 352 × 211
  // crossed 13 universes before the original interval lost this shallow barrier.
  const neck = fixed.length;
  const critical = [0.7, 0.2, -0.3430260419845581, -1.142107605934143];
  fixed.push([...critical, 0.2211449295282364, 2.013378858566284, 0, 1]);
  // Perturb only the low Carter term on either side of the limiting sign.
  for (const tail of [2 ** -25, -(2 ** -25)]) {
    fixed.push([...critical, 0.22114434838294983, 2.013378858566284, 0, 1, tail]);
  }
  fixed.push([1e30, 0, 1e30, 0, 0, 1, 0, 1]);
  const candidate = fc.tuple(
    finite(-1.5, 1.5),
    finite(-1, 1),
    finite(-2, 2),
    finite(-20, 20),
    finite(-10, 100),
    finite(-10, 30),
    finite(0, 100),
    finite(1, 100),
  );
  await fc.assert(
    fc.property(fc.array(candidate, { maxLength: 24 }), async (generated) => {
      const cases = [...fixed, ...generated];
      const inputs = new Float32Array(
        cases.flatMap((row) => [...row.slice(0, 8), row[8] ?? 0, 0, 0, 0]),
      );
      const output = await computeReadback(
        `${geodesics}\n${barrierSource}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      let first = input[id.x * 3]; let second = input[id.x * 3 + 1];
      var path: KerrOrbit;
      path.space = first.xy;
      path.constants = vec4f(first.zw, second.x, 0);
      path.plasma = second.zw;
      path.carter_tail = input[id.x * 3 + 2].x;
      let forbidden = radial_bounded(path, second.y) && radial_forbidden(path, second.y);
      output[id.x] = select(0.0, 1.0, forbidden);
    }`,
        inputs,
        cases.length,
        cases.length,
      );
      expect(output.every((value) => value === 0 || value === 1)).toBe(true);
      for (let i = 0; i < cases.length; i++) {
        if (output[i] === 1) {
          const values = Array.from(inputs.subarray(i * 12, i * 12 + 9));
          expect(potentialSign(values), `case ${i}`).toBeLessThan(0n);
          values[5] = -(values[5] ?? 0);
          expect(potentialSign(values), `reflected case ${i}`).toBeLessThan(0n);
        }
      }
      // Require useful exclusion without freezing how aggressively uncertain signs are certified.
      expect(Array.from(output.slice(neck, neck + 3))).toEqual([1, 1, 0]);
      expect(output[cancellation]).toBe(0);
      expect(output[fixed.length - 1]).toBe(0);
    }),
    { numRuns: 8 },
  );
});

test("extremal capture distinguishes both kinds of asymptote from nearby turns", async () => {
  // At a = E = 1 and L = 2, R = ρ²[ρ(4+ρ) − δ] for C = 3+δ.
  // For δ = 2⁻⁴¹ the turn is about 2⁻⁴³ M outside the horizon. The
  // original f32 projection crossed it and reported a captured ray.
  // At a = −1 and L = −7/4 the double root is at ρ = 1/2, C = 135/16.
  // Even f64 cannot add the two signed offsets to this second C.
  const result = await computeReadback(
    `${geodesics}\n${barrierSource}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      var path: KerrOrbit;
      path.space = vec2f(1, 0);
      path.inverse = true;
      path.state.radial = vec4f(0.125, -1, 0, 0);
      path.constants = vec4f(1, 2, 3, 0);
      path.carter_tail = input[0][id.x];
      output[id.x] = select(0.0, 1.0, exterior_throat_turn(path));
      output[3 + id.x] = f32(extremal_mask(path));
      path.space.x = -1;
      path.constants = vec4f(1, -1.75, 8.4375, 0);
      path.carter_tail = input[1][id.x];
      output[6 + id.x] = f32(extremal_mask(path));
    }`,
    new Float32Array([-(2 ** -41), 0, 2 ** -41, 0, -(2 ** -55), 0, 2 ** -55, 0]),
    9,
    3,
  );
  expect(Array.from(result)).toEqual([0, 0, 1, 0, 0, 1, 6, 0, 1]);
});

gpuTest(
  "interior image and selected rays distinguish excluded sources from disk hits",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const scene = createScene({
      ...initialScene,
      space: { spin: 0.7, charge: 0.2 },
      disk: { inner: 3.304466962814331, outer: 64, accretionRate: null },
      // Keep the minimized detector pixels independent of curated camera composition.
      camera: { forward: [-1, 0, 0], up: [0, -1, 0] },
      observer: {
        ...initialScene.observer,
        radius: 1,
        inclination: 1.2,
        azimuth: 0,
        fieldOfView: Math.PI / 3,
        motion: { kind: "regular" },
      },
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const encoder = device.createCommandEncoder();
    const image = optics.encode(encoder, scene.value, 64, 36, {
      // This fixture selects the opaque surface boundary model, separately from finite-depth volume transfer.
      appearance: { ...initialAppearance, diskThickness: 0 },
      time: 0,
      view: "image",
    });
    device.queue.submit([encoder.finish()]);
    const pixels = await readPixels(device, image.stokes);
    for (let i = 3; i < pixels.length; i += 4) {
      expect(pixels[i]).toBe(1);
    }
    // Pixel (54,0), minimized from the formerly unresolved interior image at 64×36.
    const trapped = await optics.inspect([54.5 / 64, 0.5 / 36]);
    expect(trapped.kind).toBe("source-free");
    const disk = await optics.inspect([29.5 / 64, 8.5 / 36]);
    expect(disk.kind).toBe("surface");
    // The disk boundary survives even when illumination in that exterior is off.
    expect(disk.frequency).toBeNull();
    const illuminated = device.createCommandEncoder();
    optics.encode(illuminated, scene.value, 64, 36, {
      appearance: { ...initialAppearance, diskThickness: 0, otherUniverses: 1 },
      time: 0,
      view: "frequency",
    });
    device.queue.submit([illuminated.finish()]);
    const source = await optics.inspect([29.5 / 64, 8.5 / 36]);
    expect(source.points.at(-1)).toEqual(disk.points.at(-1));
    expect(source.frequency?.source).toBe("surface");
    expect(source.frequency?.shift).toBeGreaterThan(0);
    const orders = device.createCommandEncoder();
    const map = optics.encode(orders, scene.value, 64, 36, {
      appearance: { ...initialAppearance, diskThickness: 0 },
      time: 0,
      view: "order",
    });
    device.queue.submit([orders.finish()]);
    const colors = await readPixels(device, map.stokes);
    const [red, green, blue, valid] = colors.slice(54 * 4, 55 * 4);
    // A source-free prefix has no final crossing count. It is a valid gray pixel.
    expect([red, green, valid]).toEqual([blue, blue, 1]);
    expect(red).toBeGreaterThan(0);
  },
);

gpuTest(
  "a horizon generator, an axial capture and both disconnected radial directions retain distinct results",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const horizon = createScene({
      ...initialScene,
      space: { spin: 0, charge: 0 },
      disk: { inner: 6, outer: 64, accretionRate: null },
      observer: {
        ...initialScene.observer,
        radius: 2,
        inclination: 0,
        motion: { kind: "regular" },
      },
    });
    if (!horizon.ok) {
      throw new Error(horizon.error);
    }
    const generatorEncoder = device.createCommandEncoder();
    const generatorImage = optics.encode(generatorEncoder, horizon.value, 1, 1, {
      appearance: initialAppearance,
      time: 0,
      view: "image",
    });
    device.queue.submit([generatorEncoder.finish()]);
    expect(Array.from(await readPixels(device, generatorImage.stokes))).toEqual([0, 0, 0, 1]);
    const generator = await optics.inspect();
    expect(generator.kind).toBe("source-free");
    expect(generator.points[0]?.radius).toBe(2);
    const axial = createScene({
      ...initialScene,
      observer: { ...horizon.value.observer, radius: 3, azimuth: 0, chart: "outgoing" },
    });
    if (!axial.ok) {
      throw new Error(axial.error);
    }
    const diagnostic = device.createCommandEncoder();
    const frequency = optics.encode(diagnostic, axial.value, 1, 1, {
      appearance: initialAppearance,
      time: 0,
      view: "frequency",
    });
    device.queue.submit([diagnostic.finish()]);
    const [red, green, blue, weight] = await readPixels(device, frequency.stokes);
    const singular = await optics.inspect();
    expect(singular).toMatchObject({
      kind: "singularity",
      equatorialCrossings: 0,
      frequency: null,
      transmission: 1,
    });
    expect([green, blue, weight]).toEqual([red, red, 1]);
    expect(red).toBeGreaterThan(0);
    expect(red).toBeLessThan(0.1);
    // The polar rays have L=C=0. Future dr/dλ has the opposite sign to
    // the viewing direction and cannot turn, even in the disconnected end.
    for (const direction of [-1, 1]) {
      const negative = createScene({
        ...horizon.value,
        observer: { ...horizon.value.observer, radius: -8 },
        camera: { forward: [direction, 0, 0], up: [0, 1, 0] },
      });
      if (!negative.ok) {
        throw new Error(negative.error);
      }
      const negativeEncoder = device.createCommandEncoder();
      const negativeImage = optics.encode(negativeEncoder, negative.value, 1, 1, {
        appearance: initialAppearance,
        time: 0,
        view: "image",
      });
      device.queue.submit([negativeEncoder.finish()]);
      // Read and inspect before changing the shared frame.
      // oxlint-disable-next-line no-await-in-loop
      const negativePixels = await readPixels(device, negativeImage.stokes);
      expect(negativePixels[3]).toBe(1);
      // oxlint-disable-next-line no-await-in-loop
      const negativePath = await optics.inspect();
      expect(negativePath.points.at(-1)?.block).toBe("disconnected");
      if (direction < 0) {
        expect(negativePath.kind).toBe("infinity");
        expect(negativePath.points.at(-1)?.radius).toBe(-Infinity);
      } else {
        expect(negativePath.kind).toBe("singularity");
        expect([...negativePixels]).toEqual([0, 0, 0, 1]);
      }
    }
  },
);

gpuTest(
  "radial, grazing and refracted rays distinguish the RN singularity from the next exterior",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());
    const charge = Math.fround(1e-12);
    const observe = (refracted: boolean) => {
      const scene = createScene({
        ...initialScene,
        space: { spin: 0, charge },
        disk: { inner: 10, outer: 30, accretionRate: null },
        plasma: refracted ? { ...initialPlasma, density: 1e8 } : null,
        observer: {
          radius: 65,
          inclination: 1.1,
          azimuth: 0.15,
          chart: "outgoing",
          fieldOfView: 2 * Math.atan(0.01 / 65),
          motion: { kind: "static" },
        },
        camera: { forward: [-1, 0, 0], up: [0, -1, 0] },
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const encoder = device.createCommandEncoder();
      optics.encode(encoder, scene.value, 1, 1, {
        appearance: { ...initialAppearance, diskThickness: 0 },
        time: 0,
        view: "domain",
      });
      device.queue.submit([encoder.finish()]);
    };
    observe(false);
    const radial = await optics.inspect();
    expect(radial.kind).toBe("singularity");
    expect(radial.points.at(-1)).toMatchObject({
      radius: 0,
      angularMomentum: 0,
      polarMomentum: 0,
      block: "interior",
      universe: -1,
    });
    const grazing = await optics.inspect([0.5, 0.95]);
    observe(true);
    const plasma = await optics.inspect();
    for (const ray of [grazing, plasma]) {
      expect(ray.kind).toBe("infinity");
      expect(ray.points.at(-1)).toMatchObject({
        radius: Infinity,
        block: "exterior",
        universe: -1,
      });
      // Both turn below r₋ by far less than one ulp. Its leading term
      // q²/2 suffices here even though the time includes the chart flip.
      const closest = Math.min(...ray.points.map((point) => point.radius));
      expect(closest / (charge ** 2 / 2)).toBeCloseTo(1, 6);
    }
    // Independent quadrature on each leg with r = r_turn + u².
    // Angle integrates J/√R, delay integrates r²D / [(Er² + √R)√R].
    // Subtract both delays from 2r*(r_turn). D = J² + f_r.
    expect(grazing.points.at(-1)?.inclination).toBeCloseTo(2.03374743, 4);
    expect(grazing.points.at(-1)?.time).toBeCloseTo(2.77044798, 4);
    expect(plasma.points.at(-1)?.inclination).toBeCloseTo(1.1, 6);
    expect(plasma.points.at(-1)?.time).toBeCloseTo(2.77134576, 4);
  },
);

gpuTest(
  "equatorial counts include the Schwarzschild arc below the final recorded point",
  async ({ device }) => {
    using owned = new DisposableStack();
    const optics = owned.adopt(await createOptics(device), (value) => value.dispose());

    // Static north pole at 3 M, tan(ψ) = 20(y−½). Direct integration of
    // J dr / √(E²r⁴ + r(2−r)(J²+fᵣ)) from 0 to 3 with r = 3s² gives
    // the sweeps in units of π below. The first equator lies at ½π,
    // the next at 1½π.
    async function measure(plasma: typeof initialPlasma | null) {
      const scene = createScene({
        ...initialScene,
        space: { spin: 0, charge: 0 },
        plasma,
        observer: {
          radius: 3,
          inclination: 0,
          azimuth: 0,
          chart: "outgoing",
          fieldOfView: 2 * Math.atan(10),
          motion: { kind: "static" },
        },
        camera: { forward: [-1, 0, 0], up: [0, -1, 0] },
      });
      if (!scene.ok) {
        throw new Error(scene.error);
      }
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, scene.value, 1, 101, {
        appearance: initialAppearance,
        time: 0,
        view: "order",
      });
      device.queue.submit([encoder.finish()]);
      const rows = [50, 51, 52, 99];
      const pixels = await readPixels(device, image.stokes);
      const sweeps = plasma ? [0, 0.443621, 0.590892, 1.003649] : [0, 0.668896, 0.81559, 1.700467];
      // Each ray borrows the same frame and path buffer. Serialize inspections.
      const counts = await Array.fromAsync(rows, async (row, i) => {
        const ray = await optics.inspect([0.5, (row + 0.5) / 101]);
        expect(ray.kind).toBe("singularity");
        // The projected arc ends at the limiting angle, which can lie
        // on the far side of a pole. It carries no event or emitter data.
        const end = ray.captureArc.at(-1) ?? ray.points.at(-1);
        expect(end?.radius).toBe(0);
        const theta = Math.acos(Math.cos(Math.PI * (sweeps[i] ?? NaN)));
        expect(end?.inclination).toBeCloseTo(theta, 4);
        return ray.equatorialCrossings;
      });
      const levels = rows.map((row) => pixels[4 * row + 1] ?? NaN);
      const scale = [...new Set(levels)].toSorted((a, b) => a - b);
      expect(levels.map((value) => scale.indexOf(value))).toEqual(counts);
      return counts;
    }
    expect(await measure(null)).toEqual([0, 1, 1, 2]);
    expect(await measure(initialPlasma)).toEqual([0, 0, 1, 1]);
  },
);

test("a zero-energy GPU orbit traverses both bifurcation spheres into the next universe", async () => {
  const result = await computeReadback(
    `${geodesics}
    @group(0) @binding(0) var<storage, read> input: array<vec4f>;
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @compute @workgroup_size(1) fn main() {
      var path: KerrOrbit;
      path.space = input[0].xy;
      path.constants = vec4f(0, 0, 1, 0);
      path.plasma = vec2f(0, 1);
      path.chart = -1;
      path.state.radial = vec4f(1, sqrt(kerr_roots().discriminant), 0, 0);
      path.state.direction = vec3f(1, 0, 0);
      path.state.angular = vec3f(0, 1, 0);
      var block = vec3i(3, 0, 0);
      let h = 6.283185307179586 / 1024;
      for (var i = 0u; i < 1024u; i++) {
        path = kerr_condition(path);
        let step = kerr_step(path, h, 1e-5);
        if (!step.valid) { output[0] = vec4f(-100); return; }
        let turn = path.bifurcation.z != 0 && sign(path.state.radial.y) != sign(step.state.radial.y);
        block = kerr_continue_block(path, step.state, h, block);
        path.state = kerr_oriented(step.state);
        if (turn) { path = kerr_bifurcation_flip(path); }
      }
      path = kerr_regular(path);
      output[0] = path.state.radial;
      output[1] = vec4f(path.state.direction, 0);
      output[2] = vec4f(vec3f(block), 0);
    }`,
    orbitInput({ spin: 0.5, charge: 0.25 }, [0, 0]),
    12,
    1,
  );
  expect(result[0]).toBeCloseTo(1, 4);
  expect(result[1]).toBeCloseTo(Math.sqrt(0.6875), 4);
  expect(result[2]).toBeCloseTo(0, 4);
  expect(result[4]).toBeCloseTo(1, 4);
  expect(result[5]).toBeCloseTo(0, 4);
  expect(result[6]).toBeCloseTo(0, 4);
  expect(Array.from(result.slice(8, 11))).toEqual([3, 1, 0]);
});
