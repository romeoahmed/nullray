/** Prescribed bipolar outflow; radii in M, angle in radians, speed in units c. */
export interface Jet {
  readonly inner: number;
  readonly outer: number;
  /** Outer half-width angle in radians; the inner width scales approximately as |z|^0.6. */
  readonly openingAngle: number;
  /** Core speed relative to the local circular ZAMO, in units of c. */
  readonly speed: number;
  /** Launch electron-density scale in cm⁻³. */
  readonly density: number;
  /** RMS isotropically tangled magnetic-field scale in gauss. */
  readonly field: number;
  /** Low-energy cutoff of the power-law electron distribution, gamma >= gammaMin. */
  readonly gammaMin: number;
}

/**
 * Lower bound on |cos θ| inside the jet support in oblate coordinates.
 * The ratio w(z)/|z| decreases with |z|. At the launch height it gives
 * the widest cone, including the 1.5-width cutoff for the displaced axis.
 */
export function jetConeCosine({ inner, outer, openingAngle }: Jet): number {
  const slope = Math.tan(openingAngle) * (((outer / inner) ** 2 + 16) / 17) ** 0.2;
  return 1 / Math.hypot(1, 1.5 * slope);
}
