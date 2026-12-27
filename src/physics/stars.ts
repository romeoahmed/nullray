import { blackbodyXYZ } from "./radiation.ts";
import type { Star } from "./sky.ts";
import { normalize } from "./vector.ts";
import type { Vec3 } from "./vector.ts";

// A 30-bit Morton code and an 18-bit source index fit exactly in binary64.
// Sorting these keys numerically preserves catalogue order at equal codes.
const keyStride = 2 ** 18;
// One consecutive range per workgroup in passes/stars.wgsl.
const groupSize = 64;

const integratedY = (temperature: number) => blackbodyXYZ(temperature)[1];

/**
 * Express the direction rounding residual in a tangent basis. A Householder
 * reflection sends the unit vector to a signed pole, so its tangent plane
 * needs only two coordinates. The discarded normal component affects length.
 */
function directionTail([x, y, z]: Vec3): readonly [number, number] {
  const dx = x - Math.fround(x);
  const dy = y - Math.fround(y);
  const dz = z - Math.fround(z);
  const projection = (x * dx + y * dy + (z < 0 ? z - 1 : z + 1) * dz) / (1 + Math.abs(z));
  return [dx - x * projection, dy - y * projection];
}

/** Spread ten spatial-order bits into every third integer bit. Coordinates themselves stay f32. */
function spread(value: number): number {
  let bits = Math.min(1023, Math.floor((value + 1) * 512));
  bits = (bits | (bits << 16)) & 0x030000ff;
  bits = (bits | (bits << 8)) & 0x0300f00f;
  bits = (bits | (bits << 4)) & 0x030c30c3;
  return (bits | (bits << 2)) & 0x09249249;
}

/**
 * Write a radix subtree to caller-owned storage and return its root index.
 * Branches precede the contiguous leaf array. Set the right child's escape
 * first so the left child can link to it, preserving depth-first traversal.
 */
function writeSubtree(
  nodes: Float32Array,
  leaves: Float32Array,
  order: Float64Array,
  start: number,
  end: number,
  index: number,
  escape: number,
): number {
  const first = order[start],
    last = order[end - 1];
  if (first === undefined || last === undefined) {
    throw new Error("A stellar subtree must contain a source.");
  }
  if (end - start === 1) {
    const offset = 8 * (first & (keyStride - 1));
    const leaf = order.length - 1 + start;
    for (let lane = 0; lane < 8; lane++) {
      nodes[8 * leaf + lane] = leaves[offset + lane] ?? NaN;
    }
    nodes[8 * leaf + 3] = -escape;
    return leaf;
  }
  // A common Morton prefix defines one spatial cell. Identical codes split evenly, retaining every source.
  let middle = (start + end) >>> 1;
  const code = Math.floor(first / keyStride),
    high = Math.floor(last / keyStride);
  if (code !== high) {
    const prefix = Math.clz32(code ^ high);
    let left = start + 1,
      right = end - 1;
    while (left < right) {
      const trial = (left + right) >>> 1;
      const candidate = order[trial];
      if (candidate === undefined) {
        throw new Error("Missing stellar ordering key.");
      }
      if (Math.clz32(code ^ Math.floor(candidate / keyStride)) > prefix) {
        left = trial + 1;
      } else {
        right = trial;
      }
    }
    middle = left;
  }
  // The left subtree contains middle − start − 1 internal nodes.
  const right = writeSubtree(nodes, leaves, order, middle, end, index + middle - start, escape);
  const left = writeSubtree(nodes, leaves, order, start, middle, index + 1, right);
  for (let axis = 0; axis < 3; axis++) {
    const lowLeft = nodes[left * 8 + axis] ?? NaN;
    const lowRight = nodes[right * 8 + axis] ?? NaN;
    const highLeft = middle - start === 1 ? lowLeft : (nodes[left * 8 + 4 + axis] ?? NaN);
    const highRight = end - middle === 1 ? lowRight : (nodes[right * 8 + 4 + axis] ?? NaN);
    nodes[index * 8 + axis] = Math.min(lowLeft, lowRight);
    nodes[index * 8 + 4 + axis] = Math.max(highLeft, highRight);
  }
  nodes[index * 8 + 3] = escape;
  nodes[index * 8 + 7] = left;
  return index;
}

/** Append one box for each group of leaves, including the short final group. */
function writeGroupBounds(nodes: Float32Array, count: number): void {
  const end = 2 * count - 1;
  let box = 8 * end;
  for (let first = count - 1; first < end; first += groupSize) {
    const stop = Math.min(end, first + groupSize);
    for (let axis = 0; axis < 3; axis++) {
      let lower = Infinity;
      let upper = -Infinity;
      for (let i = first; i < stop; i++) {
        const component = nodes[8 * i + axis] ?? NaN;
        lower = Math.min(lower, component);
        upper = Math.max(upper, component);
      }
      nodes[box + axis] = lower;
      nodes[box + 4 + axis] = upper;
    }
    box += 8;
  }
}

/**
 * Build one stellar index for both scalar and cooperative GPU queries.
 *
 * @remarks
 * Each 32-byte branch packs lower/escape and upper/child. A negative
 * escape identifies a leaf holding direction, spectral coefficient,
 * temperature and a tangent-plane residual. The absolute root escape is
 * the offset of the group bounds. Morton ordering leaves directions intact.
 *
 * @param stars - At most 200,000 sources; finite nonzero directions are normalized.
 * @returns Caller-owned f32 storage, including a dark leaf for an empty catalogue.
 * @throws RangeError - If the catalogue is too large or its total spectral coefficient exceeds 1e6.
 */
export function createStarTree(stars: readonly Star[]): Float32Array<ArrayBuffer> {
  if (stars.length > 200_000) {
    throw new RangeError("The point-source catalogue supports at most 200,000 stars.");
  }
  // A zero-flux leaf keeps the storage binding valid for an empty catalogue.
  const sources: readonly Star[] = stars.length
    ? stars
    : [{ direction: [0, 0, 1], flux: 0, temperature: 6500 }];
  const reference = integratedY(6500);
  // Repeated catalogue temperatures share the same local spectral quadrature.
  // Cache by the supplied temperature without additional quantization or persistent state.
  const luminance = new Map<number, number>([[6500, reference]]);

  const order = new Float64Array(sources.length);
  let total = 0;
  const leaves = new Float32Array(8 * sources.length);
  for (const [i, star] of sources.entries()) {
    const direction = normalize(star.direction);
    const [x, y, z] = direction;
    const brightness = luminance.getOrInsertComputed(star.temperature, integratedY);
    const coefficient = star.flux / (brightness / reference);
    const code = spread(x) | (spread(y) << 1) | (spread(z) << 2);
    order[i] = code * keyStride + i;
    total += coefficient;
    const [dx, dy] = directionTail(direction);
    const j = i * 8;
    leaves[j] = x;
    leaves[j + 1] = y;
    leaves[j + 2] = z;
    leaves[j + 4] = coefficient;
    leaves[j + 5] = star.temperature;
    leaves[j + 6] = dx;
    leaves[j + 7] = dy;
  }
  // Together with finite source variance, this bounds spectral arithmetic in f32.
  if (total > 1e6) {
    throw new RangeError("The catalogue's total spectral coefficient exceeds 1e6.");
  }
  const end = 2 * sources.length - 1;
  const nodes = new Float32Array((end + Math.ceil(sources.length / groupSize)) * 8);
  writeSubtree(nodes, leaves, order.toSorted(), 0, order.length, 0, end);
  writeGroupBounds(nodes, sources.length);
  return nodes;
}

/** Read the number of leaves from the root escape index of a prepared catalogue. */
export function starCount(tree: Float32Array): number {
  return (Math.abs(tree[3] ?? NaN) + 1) / 2;
}
