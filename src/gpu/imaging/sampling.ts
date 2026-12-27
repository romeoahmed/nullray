/** Live frames have no temporal history; settled views and photographs freeze their epoch. */
export type SamplingMode = "live" | "settle" | "photograph";

/** Sample budgets per unchanged epoch/raster; spatial resolution is a separate policy. */
export const sampleCounts = { live: 1, settle: 16, photograph: 64 } as const;

function radicalInverse(base: number, index: number): number {
  let value = 0;
  let fraction = 1 / base;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    value += (i % base) * fraction;
    fraction /= base;
  }
  return value;
}

function meanInverse(base: number): number {
  let total = 0;
  for (let i = 0; i < sampleCounts.photograph; i++) {
    total += radicalInverse(base, i);
  }
  return total / sampleCounts.photograph;
}

/** Subtract this finite sequence's centroid before adding jitter to the detector pixel center. */
export const photographSequence = {
  name: "Halton",
  bases: [2, 3],
  first: 0,
  center: [meanInverse(2), meanInverse(3)],
} as const;

/**
 * Select deterministic pixel-box quadrature for the current image sequence.
 *
 * @remarks
 * Live uses the center, settling uses 4×4 stratum centers, and photography
 * centers the first 64 base-2/base-3 Halton points (including zero). No random state or reprojection
 * is involved; finite quadrature does not guarantee every subpixel image is sampled.
 *
 * @param index - Zero-based integer below the mode's sample count.
 * @returns Horizontal/vertical offsets in pixel units relative to the pixel center.
 */
export function sampleOffset(mode: SamplingMode, index: number): readonly [number, number] {
  if (mode === "live") {
    return [0, 0];
  }
  if (mode === "settle") {
    // Interleave quadrants so early partial means cover the pixel before filling each cell.
    const x = ((index & 1) << 1) | ((index >> 2) & 1);
    const y = (((index >> 1) & 1) << 1) | ((index >> 3) & 1);
    return [(x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5];
  }
  const { bases, center } = photographSequence;
  return [radicalInverse(bases[0], index) - center[0], radicalInverse(bases[1], index) - center[1]];
}

/** One, four or sixteen consecutive offsets interleaved per detector pixel, in row-major order. */
export interface SampleBatch {
  /** Zero-based position of the first sample in the retained sequence. */
  readonly first: number;
  readonly side: 1 | 2 | 4;
  readonly offsets: readonly number[];
}

/** One unjittered ray, shared by live rendering and direct optical probes. */
export const centerSample: SampleBatch = { first: 0, side: 1, offsets: [0, 0] };

/**
 * Keep the first paused updates responsive. Later batches trade a slower
 * presentation cadence for more coherent rays within each workgroup.
 * Start only at a boundary returned by the preceding batch.
 */
export function sampleBatch(mode: SamplingMode, first: number): SampleBatch {
  if (mode === "live") {
    return centerSample;
  }
  const side = mode === "settle" && first < 4 ? 1 : first < 16 ? 2 : 4;
  const offsets: number[] = [];
  for (let i = 0; i < side * side; i++) {
    offsets.push(...sampleOffset(mode, first + i));
  }
  return { first, side, offsets };
}
