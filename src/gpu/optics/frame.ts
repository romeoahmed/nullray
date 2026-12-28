import type { SpacetimeBlock } from "../../physics/atlas.ts";
import { chartSign } from "../../physics/geometry.ts";
import type { FourVector, Horizons } from "../../physics/geometry.ts";
import { jetConeCosine } from "../../physics/jet.ts";
import { latticeSize } from "../../physics/lattice.ts";
import { detectorDispersion } from "../../physics/plasma.ts";
import { inflowFraction } from "../../physics/plunge.ts";
import { directSegments, windingSegments } from "../../physics/stellar-lens.ts";
import { jetTableSize } from "../../physics/synchrotron.ts";
import { dot } from "../../physics/vector.ts";
import type { Vec3 } from "../../physics/vector.ts";
import type { SourceAppearance } from "../../scene/appearance.ts";
import { hasDiskStructure } from "../../scene/disk.ts";
import type { Disk } from "../../scene/disk.ts";
import { isReference } from "../../scene/presentation.ts";
import type { Presentation } from "../../scene/presentation.ts";
import type { Scene } from "../../scene/scene.ts";
import { centerSample } from "../imaging/sampling.ts";
import type { SampleBatch } from "../imaging/sampling.ts";
import type { DetectorTile } from "../imaging/tiles.ts";

/**
 * Inputs for direct detector samples after scene/appearance validation.
 *
 * @remarks
 * `time` is the detector epoch in M before the observer offset is added.
 * Offsets are in detector pixels. Omitting the batch traces each pixel center.
 */
export interface OpticalSettings {
  readonly appearance: SourceAppearance;
  readonly time: number;
  readonly view: Exclude<Presentation["diagnostic"], "polarization" | "angle">;
  /** Approximate the unsampled pixel extent for live material shading. */
  readonly preview?: boolean;
  readonly batch?: SampleBatch;
  readonly tile?: DetectorTile;
}

/** Shared limit for separated and heated steps, including rejected attempts. */
export const rayAttempts = 2048;

/** First lane of the detector dimensions and tile origin, in pixels. */
export const opticalRaster = 76;

// The inspector always uses slot zero. A 4 × 4 batch adds at most sixteen times.
const clocksOffset = 92;
const launchOffset = clocksOffset + 17 * 8;

/** Start of the sample offsets. Inspection uses the first pair for one image-height coordinate. */
export const opticalOffsets = launchOffset + 16;

/** Start of stellar lens parameters. A zero winding scale disables projection. */
const opticalLens = opticalOffsets + 32;

/** The detector projection is the camera-dependent part of the sky index. */
export const opticalProjection = opticalLens + 4;
const opticalRates = opticalProjection + 16 + 4 * (windingSegments + directSegments);

/** Size of the optical uniform in 32-bit lanes, including the integer block identity. */
export const opticalFrameLanes = opticalRates + 8;

/**
 * Invert the scaled Lorentz transform by transposing in the Minkowski metric.
 * Each column maps one static-sky component to (x depth, y depth, depth, 1/E).
 * The first two lanes are in centered detector pixels after the perspective divide.
 */
function writeLens(
  values: Float32Array,
  { camera, prepared }: Scene,
  height: number,
  tangent: number,
) {
  const { lens, launch } = prepared;
  if (!lens) {
    values.fill(0, opticalLens, opticalRates);
    return;
  }
  const { radius, leading, origin, scale, coefficients } = lens;
  const f = 1 - 2 / radius;
  const lapse = Math.sqrt(f);
  values.set([leading, lapse / radius, origin, scale], opticalLens);
  values.set(coefficients, opticalProjection + 16);
  const focal = height / (2 * tangent);
  const transverse = -1 / (radius * lapse);
  const scales = [1 / f, -1 / (radius * radius * f), transverse, transverse];
  for (const [i, factor] of scales.entries()) {
    const direction: Vec3 = [launch[i + 4] ?? NaN, launch[i + 8] ?? NaN, launch[i + 12] ?? NaN];
    const offset = opticalProjection + 4 * i;
    values[offset] = factor * focal * dot(camera.right, direction);
    values[offset + 1] = -factor * focal * dot(camera.up, direction);
    values[offset + 2] = factor * dot(camera.forward, direction);
    values[offset + 3] = factor * (launch[i] ?? NaN);
  }
}

const surfaceLaw = { prescribed: 0, steady: 0, flare: 1, plunge: 2 } satisfies Record<
  Disk["model"],
  number
>;

const viewCode = {
  image: 0,
  frequency: 1,
  order: 2,
  domain: 3,
  shadow: 4,
  vacuum: 5,
} satisfies Record<OpticalSettings["view"], number>;

/** Preserve topology even when the rounded f32 squares would add to exactly one. */
export function horizonParameters(roots: Horizons): FourVector {
  switch (roots.kind) {
    case "none":
      return [roots.discriminant, 0, 0, 0];
    case "single":
      return [roots.discriminant, 0, 2, 1];
    case "pair":
      return [roots.discriminant, roots.inner, roots.outer, 2];
    case "extremal":
      return [0, 1, 1, 3];
  }
}

/** Uniform block representation shared with the native horizon atlas. */
function blockWords(block: SpacetimeBlock): readonly [number, number, number] {
  switch (block.kind) {
    case "exterior":
      return [0, block.universe, block.side];
    case "black-hole":
      return [1, block.universe, 0];
    case "interior":
      return [2, block.universe, block.side];
    case "white-hole":
      return [3, block.universe, 0];
    case "naked":
      return [4, 0, 1];
    case "disconnected":
      return [5, 0, 1];
  }
}

/**
 * Write the optical uniform ABI into caller-owned storage.
 *
 * @remarks
 * Both views are mutated and must alias. Inputs are already validated; this
 * function does not upload to the GPU. Field order matches imaging/frame.wgsl.
 *
 * @param values - f32 view covering opticalFrameLanes at the start of the frame storage.
 * @param words - i32 view covering the same bytes and byte offset for block metadata.
 * @returns Binary64 time origin to restore after reading back a relative trajectory.
 */
export function writeOpticalFrame(
  values: Float32Array,
  words: Int32Array,
  scene: Scene,
  { appearance, time, view, preview = false, batch = centerSample, tile }: OpticalSettings,
  width: number,
  height: number,
): number {
  const { geometry: g, frame, block, disk, peakTemperature, timeOffset } = scene.prepared;
  const epoch = time + timeOffset;
  const reference = isReference(view);
  values.set([scene.space.spin, scene.space.charge, scene.prepared.emittingEdge, disk.outer]);
  // Round the Cartesian basis once from the same event as the tetrad.
  // Rounding angles first can collapse an entire strip onto the equator.
  const sign = chartSign(g.point.chart);
  const dx = sign * g.principal[1];
  const dy = sign * g.principal[2];
  const dz = sign * g.principal[3];
  values.set([dx, dy, dz, sign], 4);
  values.set([...frame.velocity, ...frame.radial, ...frame.polar, ...frame.azimuthal], 8);
  // The three spare camera lanes retain sub-ulp alignment with the sky.
  values.set(
    [
      ...scene.camera.right,
      dx - Math.fround(dx),
      ...scene.camera.up,
      dy - Math.fround(dy),
      ...scene.camera.forward,
      dz - Math.fround(dz),
    ],
    24,
  );
  values.set(
    [
      disk.cohortDuration,
      peakTemperature ?? appearance.diskTemperature,
      hasDiskStructure(scene.disk.model) ? appearance.diskStructure : 0,
      appearance.skyBrightness,
    ],
    36,
  );
  words.set(blockWords(block), 40);
  values[43] = g.space.roots.discriminant - Math.fround(g.space.roots.discriminant);
  const jetCone = !reference && scene.jet ? jetConeCosine(scene.jet) : 0;
  const tangent = Math.fround(Math.tan(scene.observer.fieldOfView / 2));
  values.set([batch.side, jetCone, tangent, viewCode[view]], 44);
  // f32 optical tolerance and a bounded dispatch; material quadrature uses its own physical scales.
  values.set(
    [1e-5, rayAttempts, Number(batch.times !== undefined), preview ? (2 * tangent) / height : 0],
    48,
  );
  const { spectrum } = scene.prepared;
  if (!reference && scene.jet && spectrum) {
    values.set(
      [
        scene.jet.inner,
        scene.jet.outer,
        scene.jet.outer * Math.tan(scene.jet.openingAngle),
        scene.jet.speed,
      ],
      52,
    );
    const parameter = spectrum.band === "radio" ? scene.jet.gammaMin : spectrum.logCooling;
    values.set([spectrum.logScale, spectrum.amplitude, parameter, jetTableSize], 56);
  } else {
    values.fill(0, 52, 60);
  }
  const plasma = reference ? null : scene.prepared.medium;
  if (plasma) {
    const { profile, quantumTemperature } = plasma;
    values.set([profile.amplitude, profile.scaleSquared, quantumTemperature, 0], 60);
  } else {
    values.set([0, 1, 0, 0], 60);
  }
  const heat = plasma?.heat;
  values.set(heat ? [heat.inner, heat.outer, heat.contrast, heat.frequency] : [0, 0, 0, 0], 64);
  values.set(
    [
      !reference && scene.disk.model === "prescribed" ? appearance.diskThickness : 0,
      appearance.diskOpticalDepth,
      appearance.otherUniverses,
      disk.columnNormalization,
    ],
    68,
  );
  values.set(horizonParameters(g.space.roots), 72);
  values.set([width, height, tile?.originX ?? 0, tile?.originY ?? 0], opticalRaster);
  values.set([...g.position, g.point.radius], 80);
  values.set([g.polar[1], g.polar[2], g.polar[3], g.sigma], 84);
  values.set([g.azimuthal[1], g.azimuthal[2], g.azimuthal[3], g.factor], 88);

  // Reduce each source independently before rounding to f32. The disk
  // uses z/4 and the jet's 1.5× and 5× rates share a two-lattice period.
  // The heated detector needs its own mass shell at every launch phase.
  function writeTime(t: number, slot: number) {
    const age = t / disk.cohortDuration;
    const cohort = Math.round(age);
    const jet = scene.jet ? t / (4 * scene.jet.inner) : 0;
    const phase = heat ? (t * heat.frequency) % (2 * Math.PI) : 0;
    const dispersion = plasma ? detectorDispersion(plasma.detector, plasma.profile, phase) : [1, 0];
    values.set(
      [
        age - cohort,
        cohort % (4 * latticeSize),
        jet % (2 * Math.PI),
        jet % (2 * latticeSize),
        ...dispersion,
        phase,
        t,
      ],
      clocksOffset + 8 * slot,
    );
  }
  writeTime(epoch, 0);
  if (batch.times) {
    for (const [i, offset] of batch.times.entries()) {
      writeTime(epoch + offset, i + 1);
    }
  }
  values.set(scene.prepared.launch, launchOffset);
  values.set(batch.offsets, opticalOffsets);
  // The leading part of a throat delay can exceed ten million M.
  // Round the two rates only after retaining their binary64 residuals.
  const cohorts = 1 / disk.cohortDuration;
  const flow = scene.jet ? 1 / (4 * scene.jet.inner) : 0;
  values.set(
    [cohorts, cohorts - Math.fround(cohorts), flow, flow - Math.fround(flow)],
    opticalRates,
  );
  values.set(
    [surfaceLaw[scene.disk.model], disk.inner, Math.sqrt(2 / (3 * disk.inner)), inflowFraction],
    opticalRates + 4,
  );
  writeLens(values, scene, height, tangent);
  return epoch;
}
