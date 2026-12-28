import { expect } from "vitest";

import { createOptics } from "../../src/gpu/optics/engine.ts";
import type { Optics } from "../../src/gpu/optics/engine.ts";
import { opticalFrameLanes, writeOpticalFrame } from "../../src/gpu/optics/frame.ts";
import { starsSource } from "../../src/gpu/optics/shaders.ts";
import { inner } from "../../src/physics/geometry.ts";
import { measuredFrequency, observerPhoton, staticObserver } from "../../src/physics/observer.ts";
import { blackbodyXYZ, xyzToLinearRGB } from "../../src/physics/radiation.ts";
import type { Star } from "../../src/physics/sky.ts";
import { dot } from "../../src/physics/vector.ts";
import type { Vec3 } from "../../src/physics/vector.ts";
import { initialAppearance } from "../../src/scene/appearance.ts";
import type { Camera } from "../../src/scene/camera.ts";
import { initialCamera, projectDirection } from "../../src/scene/camera.ts";
import { presets } from "../../src/scene/presets.ts";
import { createScene } from "../../src/scene/scene.ts";
import type { SavedView } from "../../src/scene/view.ts";
import { flareImage, ringResponse, schwarzschildImage } from "../reference/lensing.ts";
import { readPixels, test, computeReadback } from "./compute.ts";

const temperature = 6500;
const starAzimuth = 1.988;
const direction = [-Math.cos(starAzimuth), -Math.sin(starAzimuth), 0] as const;

/** Trace a vertical offset in detector heights. Read linear green and retain the ray for inspection. */
async function greenAt(
  device: GPUDevice,
  optics: Optics,
  { scene, appearance, time }: Pick<SavedView, "scene" | "appearance" | "time">,
  y: number,
) {
  const encoder = device.createCommandEncoder();
  const image = optics.encode(encoder, scene, 1, 1, {
    appearance,
    time,
    view: "image",
    batch: { side: 1, first: 0, offsets: [0, y] },
  });
  device.queue.submit([encoder.finish()]);
  const pixel = await readPixels(device, image.stokes);
  expect(pixel[3]).toBe(1);
  return pixel[1] ?? NaN;
}

test("the plunging surface intercepts a ray through the gap inside the Schwarzschild ISCO", async ({
  device,
  optics,
}) => {
  const radius = 65,
    inclination = (7 * Math.PI) / 18,
    fieldOfView = 0.36;
  const { angle } = flareImage(5, radius, Math.PI / 2 + inclination);
  const y = -Math.tan(angle) / (2 * Math.tan(fieldOfView / 2));
  const appearance = {
    ...initialAppearance,
    skyBrightness: 0,
    diskThickness: 0,
    diskStructure: 0,
    diskTemperature: 8500,
  };
  const circular = createScene({
    space: { spin: 0, charge: 0 },
    observer: { radius, inclination, azimuth: 0, fieldOfView, motion: { kind: "static" } },
    disk: { model: "prescribed", inner: "isco", outer: 14 },
  });
  expect.assert(circular.ok);
  const plunge = createScene(
    { ...circular.value, disk: { ...circular.value.disk, model: "plunge" } },
    circular.value,
  );
  expect.assert(plunge.ok);
  expect(await greenAt(device, optics, { time: 0, scene: circular.value, appearance }, y)).toBe(0);
  const gap = await optics.inspect([0.5, 0.5 + y]);
  expect(gap.kind).toBe("infinity");
  expect(
    await greenAt(device, optics, { time: 0, scene: plunge.value, appearance }, y),
  ).toBeGreaterThan(0);
  const hit = await optics.inspect([0.5, 0.5 + y]);
  expect(hit.kind).toBe("surface");
  expect.assert(hit.frequency?.source === "surface");
  expect(hit.frequency.radius).toBeCloseTo(5, 4);
});

test("four images of one flare reach the detector at the independent null travel times", async ({
  device,
  optics,
}) => {
  const view = presets.echo.view;
  const verify = async (sweep: number, index: number) => {
    const { angle, epoch } = flareImage(8, view.scene.observer.radius, sweep);
    const y =
      ((index % 2 === 0 ? -1 : 1) * Math.tan(angle)) /
      (2 * Math.tan(view.scene.observer.fieldOfView / 2));
    const before = await greenAt(device, optics, { ...view, time: epoch - 4 }, y);
    const peak = await greenAt(device, optics, { ...view, time: epoch }, y);
    const path = await optics.inspect([0.5, 0.5 + y]);
    expect(path.kind).toBe("surface");
    expect(path.equatorialCrossings).toBe(index + 1);
    const event = path.points.at(-1);
    expect.assert(event?.chart === "ingoing");
    // The late rays spend an extra turn close to the critical impact.
    expect(Math.abs(event.time)).toBeLessThan(index < 2 ? 0.0001 : 0.003);
    expect(Math.abs(event.radius - 8)).toBeLessThan(index < 2 ? 0.0001 : 0.01);
    expect(peak).toBeGreaterThan(0.9);
    expect(before).toBeLessThan(peak / 1000);
  };
  for (const [i, degrees] of [160, 200, 520, 560].entries()) {
    // oxlint-disable-next-line no-await-in-loop
    await verify((degrees * Math.PI) / 180, i);
  }
});

/** Measure the catalogue contribution in an aperture and undo its static frequency transfer. */
async function starDetector(device: GPUDevice, owned: DisposableStack, stars: readonly Star[]) {
  const lit = owned.adopt(await createOptics(device, { catalogue: stars }), (value) =>
    value.dispose(),
  );
  const dark = owned.adopt(await createOptics(device, { catalogue: [] }), (value) =>
    value.dispose(),
  );
  return async ({
    radius,
    azimuth,
    fieldOfView,
    width,
    height,
    contains,
    camera = initialCamera,
  }: {
    radius: number;
    azimuth: number;
    fieldOfView: number;
    width: number;
    height: number;
    contains: (x: number, y: number) => boolean;
    camera?: Camera;
  }) => {
    const green =
      xyzToLinearRGB(blackbodyXYZ(temperature / Math.sqrt(1 - 2 / radius)))[1] /
      blackbodyXYZ(temperature)[1];
    const scene = createScene({
      space: { spin: 0, charge: 0 },
      disk: { inner: 24, outer: 32, model: "prescribed" },
      observer: {
        radius,
        inclination: Math.PI / 2,
        azimuth,
        chart: "outgoing",
        motion: { kind: "static" },
        fieldOfView,
      },
      camera,
    });
    if (!scene.ok) {
      throw new Error(scene.error);
    }
    const frame = scene.value;
    async function aperture(optics: Optics) {
      const encoder = device.createCommandEncoder();
      const image = optics.encode(encoder, frame, width, height, {
        appearance: { ...initialAppearance, skyBrightness: 1 },
        time: 0,
        view: "vacuum",
      });
      device.queue.submit([encoder.finish()]);
      const rgba = await readPixels(device, image.stokes);
      let sum = 0;
      let moment = 0;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          if (contains(x + 0.5 - width / 2, y + 0.5 - height / 2)) {
            const i = 4 * (y * width + x);
            const alpha = rgba[i + 3] ?? 0;
            if (!alpha) {
              throw new Error("Missing sample in the measured aperture.");
            }
            const light = (rgba[i + 1] ?? NaN) * 2 ** (alpha - 1);
            sum += light;
            moment += (x + 0.5 - width / 2) * light;
          }
        }
      }
      return { sum, moment };
    }
    // Subtract the same diffuse sky to isolate just the star in the
    // production index, Doppler table and f16 detector.
    const [withStar, background] = await Promise.all([aperture(lit), aperture(dark)]);
    return {
      flux: (withStar.sum - background.sum) / green,
      moment: (withStar.moment - background.moment) / green,
    };
  };
}

test("a finite star on and near the Schwarzschild axis produces the predicted primary ring flux", async ({
  device,
}) => {
  const width = 64,
    height = 47;
  const flux = 1e-8;
  using owned = new DisposableStack();
  // The azimuth is chosen so both sky directions need low bits.
  // Exercise cooperative accumulation with an incomplete final group.
  // Give that star half the flux so a skipped tail is easy to detect.
  const copies = 4096;
  const stars = Array.from({ length: copies + 1 }, (_, i) => ({
    direction,
    temperature,
    flux: i === copies ? flux / 2 : flux / (2 * copies),
  }));
  const detect = await starDetector(device, owned, stars);
  async function measure(radius: number, fieldOfView: number, offset: number) {
    const ring = schwarzschildImage(radius, (2 * Math.fround(Math.tan(fieldOfView / 2))) / height);
    const observed = await detect({
      radius,
      azimuth: starAzimuth + offset,
      fieldOfView,
      width,
      height,
      contains: (x, y) => Math.abs(Math.hypot(x, y) - ring.pixels) < 5,
    });
    const expected = flux * ringResponse(ring, offset, 1e-6);
    expect(Math.abs(observed.flux / expected - 1)).toBeLessThan(0.007);
  }
  // Broadly resolved primary at 9.94 px, from exact alignment to two arcs.
  const fov = Math.fround(1.16);
  await measure(65, fov, 0);
  await measure(65, fov, 1e-6);
  await measure(65, fov, 4e-6);
  await measure(65, fov, 64e-6);

  // On a 5.5 px ring the short-chord fallback lost 56% of the flux.
  // Unwrapped slopes alone still lost 3.6% without radial curvature.
  const wide = 2 * Math.atan((schwarzschildImage(35, 1).pixels * height) / 11);
  await measure(35, wide, 64e-6);

  // The innermost beams here span more than the old spherical cap.
  // Their contributing source is still close to the optical axis.
  const near = 2 * Math.atan((schwarzschildImage(20, 1).pixels * height) / 10);
  await measure(20, near, 0);
  await measure(20, near, 64e-6);
});

test("an off-axis pair retains its flux and centroid across the shadow limb", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const flux = 4e-4;
  const detect = await starDetector(device, owned, [{ direction, temperature, flux }]);
  // Near the join of the two sweep tables, the old local filter could
  // put several times the expected light into one unresolved image.
  async function measure(radius: number, size: number, factor: number) {
    const sweep = factor * Math.PI;
    const separation = 2 * Math.PI - sweep;
    const height = 96;
    const limb = Math.asin(Math.sqrt(27 * (1 - 2 / radius)) / radius);
    const fieldOfView = 2 * Math.atan((Math.tan(limb) * height) / (2 * size));
    const scale = (2 * Math.fround(Math.tan(fieldOfView / 2))) / height;
    const observed = await detect({
      radius,
      azimuth: starAzimuth - Math.PI - separation,
      fieldOfView,
      width: height,
      height,
      contains: (x) => x < 0,
    });
    // The opposite azimuth falls on the other side. Both sweeps in
    // this half-plane have the same sin ζ factor in the source area.
    const first = schwarzschildImage(radius, scale, sweep);
    const next = schwarzschildImage(radius, scale, sweep + 2 * Math.PI);
    const a = first.pixels / first.slope;
    const b = next.pixels / next.slope;
    const expected = (flux * (a + b)) / Math.sin(separation);
    // Truncating the detector PSF at the shadow shifts the centroid
    // outwards even if the sum of the remaining light is normalized.
    const center = -(a * first.pixels + b * next.pixels) / (a + b);
    expect(Math.abs(observed.flux / expected - 1)).toBeLessThan(0.005);
    expect(Math.abs(observed.moment / observed.flux - center)).toBeLessThan(0.01);
  }
  await measure(35, 16, 1.35);
  await measure(6, 6, 1.24);

  // This direction is 1.02 µrad beyond the tangential sweep at 200 M.
  // A screen-space linearization put a streak across the entire frame.
  // The other three images lie within six pixels of the shadow center.
  const outside = await detect({
    radius: 200,
    azimuth: starAzimuth - Math.PI - 1.5808956906783243,
    fieldOfView: 0.85,
    width: 96,
    height: 96,
    contains: (x) => x > 12,
  });
  expect(outside.flux).toBe(0);
});

test("a moving detector preserves the position, solid angle and frequency of winding images", async () => {
  const radius = 200;
  const fieldOfView = 2.5;
  const height = 4096;
  const trial = createScene({
    space: { spin: 0, charge: 0 },
    observer: {
      radius,
      inclination: 0.62,
      azimuth: 0.199,
      fieldOfView,
      chart: "outgoing",
      motion: {
        kind: "freefall",
        orientation: "local",
        velocity: [-0.36, 0.62, -0.32],
        properTime: 0,
      },
    },
    camera: { forward: [-1, 0, 0], up: [0, -0.8, -0.6], right: [0, -0.6, 0.8] },
  });
  if (!trial.ok) {
    throw new Error(trial.error);
  }
  const { geometry, frame } = trial.value.prepared;
  const stationary = staticObserver(geometry);
  if (!stationary) {
    throw new Error("The reference frame must be timelike.");
  }
  const values = new Float32Array(opticalFrameLanes);
  writeOpticalFrame(
    values,
    new Int32Array(values.buffer),
    trial.value,
    {
      appearance: initialAppearance,
      time: 0,
      view: "vacuum",
    },
    height,
    height,
  );
  // The old cubic strong-deflection series missed the outer slope by 17%.
  const sweeps = new Float32Array([0.9, 1, 1.24, 1.25, 1.36, 2, 3, 4.2].map((v) => Math.PI * v));
  const result = await computeReadback(
    `${Object.values(starsSource).join("\n")}
    @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
    @group(0) @binding(2) var<storage, read> sweeps: array<f32>;
    @compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) id: vec3u) {
      let alpha = sweeps[id.x];
      let angle = arrival_angle(alpha, alpha - 0.5 * full_turn);
      let image = project_arrival(image_plane(vec2f(0.6, 0.8), angle));
      output[id.x] = vec4f(image.center, detector_jacobian(image), image.energy);
    }`,
    values,
    4 * sweeps.length,
    sweeps.length,
    [sweeps],
    "probe",
  );
  const focal = height / (2 * Math.tan(fieldOfView / 2));
  for (const [i, sweep] of sweeps.entries()) {
    // Independent periapsis quadrature and Lorentz aberration. A frequency
    // increase by f contracts a solid angle by f² before detector projection.
    const { pixels, slope } = schwarzschildImage(radius, 1, sweep);
    const cosine = 1 / Math.hypot(1, pixels);
    const sine = pixels * cosine;
    const k = observerPhoton(stationary, [-cosine, -0.6 * sine, -0.8 * sine]);
    const f = measuredFrequency(geometry, k, frame.velocity);
    const apparent: Vec3 = [
      -inner(geometry, frame.radial, k) / f,
      -inner(geometry, frame.polar, k) / f,
      -inner(geometry, frame.azimuthal, k) / f,
    ];
    const screen = projectDirection(trial.value.camera, fieldOfView, apparent);
    if (!screen) {
      throw new Error("The reference image must face the detector.");
    }
    const depth = dot(apparent, trial.value.camera.forward);
    const solidAngle = (pixels * cosine ** 3) / (slope * f ** 2);
    const area = (solidAngle * focal ** 2) / depth ** 3;
    const energy = Math.sqrt(1 - 2 / radius) / f;
    const offset = 4 * i;
    expect(
      Math.hypot(
        (result[offset] ?? NaN) - height * screen[0],
        (result[offset + 1] ?? NaN) - height * screen[1],
      ),
    ).toBeLessThan(0.003);
    expect(Math.abs((result[offset + 2] ?? NaN) / area - 1)).toBeLessThan(0.0001);
    expect(Math.abs((result[offset + 3] ?? NaN) / energy - 1)).toBeLessThan(1e-6);
  }
});

test("Schwarzschild ring and arc flux at 2π and 3π keeps the outward image separate", async ({
  device,
}) => {
  using owned = new DisposableStack();
  const flux = 1e-5;
  const detect = await starDetector(device, owned, [{ direction, temperature, flux }]);
  const radius = 65;
  // Looking away from the hole, a star at ζ = 0 makes a regular image
  // in addition to the rings seen in the opposite direction. Its
  // slope is √f radians per sky radian in both detector dimensions.
  async function measureOutward() {
    const height = 64;
    const fieldOfView = 1.25;
    const pixel = (2 * Math.fround(Math.tan(fieldOfView / 2))) / height;
    const outward = await detect({
      radius,
      azimuth: starAzimuth - Math.PI,
      fieldOfView,
      width: height,
      height,
      camera: { forward: [1, 0, 0], up: [0, -1, 0], right: [0, 0, -1] },
      contains: (x, y) => Math.hypot(x, y) < 4,
    });
    expect(Math.abs((outward.flux * pixel ** 2) / (flux * (1 - 2 / radius)) - 1)).toBeLessThan(
      0.003,
    );
  }
  await measureOutward();

  async function measure(order: 2 | 3, size: number, offset: number) {
    const sweep = order * Math.PI;
    const height = 2 * size + 16;
    const fieldOfView =
      2 * Math.atan((schwarzschildImage(radius, 1, sweep).pixels * height) / (2 * size));
    const scale = (2 * Math.fround(Math.tan(fieldOfView / 2))) / height;
    const ring = schwarzschildImage(radius, scale, sweep);
    const azimuth = starAzimuth - (order === 2 ? Math.PI : 0);
    const observed = await detect({
      radius,
      azimuth: azimuth + offset,
      fieldOfView,
      width: height,
      height,
      contains: (x, y) => Math.abs(Math.hypot(x, y) - ring.pixels) < 5,
    });
    // Far from the axis the two point images have different bending slopes.
    // Each image subtends ρ dρ dφ on the detector for sin(offset) dα dφ on the sky.
    const response = (angle: number) => {
      const image = schwarzschildImage(radius, scale, angle);
      return image.pixels / (image.slope * Math.sin(offset));
    };
    const expected =
      offset < 1e-3
        ? ringResponse(ring, offset, 1e-6)
        : response(sweep - offset) + response(sweep + offset);
    const error = observed.flux / (flux * expected) - 1;
    expect(Math.abs(error), `${order}π at ${size} px, ${offset} rad from alignment`).toBeLessThan(
      0.015,
    );
  }

  // Exact alignment, a narrow pair of arcs, then separate images
  // outside the polar bin. The 110 px ring resolves the local slope.
  await Promise.all([
    measure(2, 34, 0),
    measure(2, 34, 64e-6),
    measure(2, 34, 0.08),
    measure(3, 34, 0),
    measure(3, 34, 0.08),
    measure(2, 110, 64e-6),
  ]);
});
