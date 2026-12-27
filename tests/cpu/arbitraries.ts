import * as fc from "fast-check";

/** Spread samples across [−limit, limit]. A double range spanning zero favors tiny magnitudes. */
export const symmetric = (limit: number) =>
  fc.maxSafeInteger().map((n) => (n / Number.MAX_SAFE_INTEGER) * limit);

export const signedAngle = symmetric(Math.PI);
