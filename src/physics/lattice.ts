/** Power-of-two period of the material and sky lattice in each dimension. */
export const latticeSize = 64;

/**
 * Deterministic scalar at one site of the x-fastest lattice. The byte maps
 * linearly to [-1, 1]. Keep the integer avalanche independent of frame time.
 */
export function latticeByte(index: number): number {
  let value = Math.imul(index ^ 0x6a09e667, 0x9e3779b1);
  value = Math.imul(value ^ (value >>> 16), 0x85ebca6b);
  value = Math.imul(value ^ (value >>> 13), 0xc2b2ae35);
  return (value ^ (value >>> 16)) >>> 24;
}
