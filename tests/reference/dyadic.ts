/** Exact integer in units of 2^-149 for a finite binary32 value. */
export function dyadic(value: number): bigint {
  return BigInt(Math.fround(value) * 2 ** 149);
}
