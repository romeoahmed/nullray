/** Lower and higher sweeps use different sampling coordinates in the same table. */
export const directSegments = 64;
export const windingSegments = 32;

/** Vacuum lens map for a Schwarzschild detector outside the photon orbit. */
export interface StellarLens {
  /** Radius in M after quantizing the detector event. */
  readonly radius: number;
  /** Leading exponential at the join between the two sweep intervals. */
  readonly leading: number;
  /** Origin and scale of the log term in the direct-image coordinate. */
  readonly origin: number;
  readonly scale: number;
  /** Ascending cubic coefficients. The winding segments precede the direct segments. */
  readonly coefficients: Float32Array<ArrayBuffer>;
}

const join = 1.25 * Math.PI;

interface Knot {
  readonly value: number;
  /** Derivative in units of one table interval. */
  readonly tangent: number;
}

/** Write one cubic Hermite segment, differentiated again on the GPU for the image area. */
function writeSegment(table: Float32Array, index: number, left: Knot, right: Knot): void {
  const change = right.value - left.value;
  const offset = 4 * index;
  table[offset] = left.value;
  table[offset + 1] = left.tangent;
  table[offset + 2] = 3 * change - 2 * left.tangent - right.tangent;
  table[offset + 3] = left.tangent + right.tangent - 2 * change;
}

// Positive nodes and weights of the 16-point Gauss–Legendre rule.
const quadrature = [
  [0.09501250983763744, 0.1894506104550685],
  [0.2816035507792589, 0.18260341504492358],
  [0.45801677765722737, 0.16915651939500254],
  [0.6178762444026438, 0.14959598881657674],
  [0.755404408355003, 0.12462897125553388],
  [0.8656312023878318, 0.09515851168249279],
  [0.9445750230732326, 0.062253523938647894],
  [0.9894009349916499, 0.027152459411754096],
] as const;

/**
 * Write the periapsis as 3 + y and integrate both legs in t² = 1 − (3 + y)/r.
 * Differentiate under the integral and include the moving detector endpoint.
 * The returned slope is −dα/dy. Both terms stay positive near the photon orbit.
 */
function bending(radius: number, y: number) {
  const periapsis = 3 + y;
  const zEnd = periapsis / radius;
  const end = Math.sqrt(1 - zEnd);
  let sweep = 0;
  let slope = 1 / (radius * Math.sqrt(1 - 2 / periapsis - zEnd * zEnd * (1 - 2 / radius)));
  function sample(t: number, weight: number): void {
    const z = 1 - t * t;
    const g = t * t * (1 + 2 * z) + y * (1 + z);
    const term = weight * Math.sqrt(periapsis / g);
    sweep += term;
    slope += (term * (1 + z + z * z)) / (periapsis * g);
  }
  for (const [x, weight] of quadrature) {
    const a = 0.5 * (1 - x);
    const b = 0.5 * (1 + x);
    sample(a, weight);
    sample(b, weight);
    sample(end * a, end * weight);
    sample(end * b, end * weight);
  }
  return { sweep, slope };
}

/**
 * Tabulate log(b/√27) divided by the leading exponential q. That ratio
 * tends to one at the photon orbit. In u = √(q/q₀) its derivative tends
 * to zero, so even the first segment retains exponentially narrow images.
 */
function writeWindings(table: Float32Array, radius: number): number {
  const root = Math.sqrt(3);
  const leg = 2 * (Math.atanh(Math.sqrt((1 + 6 / radius) / 3)) - Math.atanh(1 / root));
  const leading = 216 * (7 - 4 * root) * Math.exp(-leg - join);
  let previous = { value: 1, tangent: 0 };
  for (let i = 1; i <= windingSegments; i++) {
    const u = i / windingSegments;
    const target = join - 2 * Math.log(u);
    const q = leading * u * u;
    // Newton in log y. Near r = 3 the slope in this coordinate tends to −2.
    let y = Math.sqrt(6 * q);
    for (let j = 0; j < 5; j++) {
      const { sweep, slope } = bending(radius, y);
      y *= Math.exp((sweep - target) / (slope * y));
    }
    const { slope } = bending(radius, y);
    // b²/27 − 1 has a double root at y = 0.
    const w = 0.5 * Math.log1p((y * y * (9 + y)) / (27 * (1 + y)));
    const derivative = y / ((3 + y) * (1 + y) * slope);
    const next = { value: w / q, tangent: (2 * (derivative - w)) / (i * q) };
    writeSegment(table, i - 1, previous, next);
    previous = next;
  }
  return leading;
}

/**
 * Integrate the scaled Binet equation from infinity over a fraction t of
 * the target sweep α. With λ = α/b, v = 1/(λr) obeys v″ = α² v(3λv − 1).
 * Split off the flat solution sin(αt)/α to resolve small bending near π.
 * Scratch arrays belong to this table build and are reused for every shot.
 */
function createShooter() {
  const degree = 14;
  const steps = 6;
  const h = 1 / steps;
  const v = new Float64Array(degree + 1);
  const g = new Float64Array(degree + 1); // v = sin(αt)/α + λg
  const d = new Float64Array(degree + 1); // ∂v/∂λ at fixed α
  return (angle: number, lambda: number) => {
    const h2 = (angle * h) ** 2;
    let value = 0;
    let speed = 0;
    let sensitivity = 0;
    let rate = 0;
    for (let i = 0; i < steps; i++) {
      const phase = i * h * angle;
      g[0] = value;
      g[1] = speed;
      d[0] = sensitivity;
      d[1] = rate;
      v[0] = Math.sin(phase) / angle + lambda * value;
      v[1] = h * Math.cos(phase) + lambda * speed;
      // Taylor coefficients in units of one step. The products are
      // convolutions of lower orders, shared by the orbit and variation.
      value += speed;
      sensitivity += rate;
      for (let j = 0; j < degree - 1; j++) {
        let square = 0;
        let product = 0;
        for (let k = 0; k <= j; k++) {
          const x = v[k] ?? NaN;
          square += x * (v[j - k] ?? NaN);
          product += x * (d[j - k] ?? NaN);
        }
        const scale = h2 / ((j + 1) * (j + 2));
        const source = 3 * scale * square;
        v[j + 2] = lambda * source - scale * (v[j] ?? NaN);
        const a = source - scale * (g[j] ?? NaN);
        const b = source + scale * (6 * lambda * product - (d[j] ?? NaN));
        g[j + 2] = a;
        d[j + 2] = b;
        value += a;
        speed += (j + 2) * a;
        sensitivity += b;
        rate += (j + 2) * b;
      }
    }
    return { value, speed: speed / h, sensitivity };
  };
}

/**
 * Solve λv(1) = 1/R for a source at a known angular separation.
 * Return p = α tan(β/2) and dp/dα. The scaled half-angle stays regular
 * through tangential launch and all the way to the outward axis.
 */
function directImage(
  shoot: ReturnType<typeof createShooter>,
  radius: number,
  angle: number,
  delta: number,
) {
  const lapse = Math.sqrt(1 - 2 / radius);
  // The first perturbation of the straight line is (1 − cos α)²/b.
  // Use its positive quadratic root, bounded on the scattering branch.
  const line = (angle < Math.PI / 2 ? Math.sin(angle) : -Math.sin(delta)) / angle;
  const term = ((2 * Math.sin(angle / 2) ** 2) / angle) ** 2;
  const root = Math.sqrt(line * line + (4 * term) / radius);
  let lambda = line >= 0 ? 2 / radius / (root + line) : (root - line) / (2 * term);
  if (angle >= Math.PI / 2) {
    lambda = Math.min(lambda, angle / Math.sqrt(27));
  }
  for (let i = 0; i < 6; i++) {
    const { value, sensitivity } = shoot(angle, lambda);
    const v = line + lambda * value;
    lambda -= (lambda * v - 1 / radius) / (v + lambda * sensitivity);
  }
  const { value, speed, sensitivity } = shoot(angle, lambda);
  const sine = (lapse * angle) / (radius * lambda);
  const cosine = -Math.cos(angle) - lambda * speed;
  const p = cosine < 0 ? (angle * (1 - cosine)) / sine : (angle * sine) / (1 + cosine);
  const slope = lapse / (radius * lambda * (line + lambda * (value + sensitivity)));
  return { p, derivative: p * (1 / angle - slope / sine) };
}

/**
 * Create the lens map for a vacuum Schwarzschild sky at one radius.
 *
 * @remarks
 * The weak-field image scale y solves y² + (α − π)y = 4/R. Sample
 * α and −log y with equal total weight so the Einstein ring remains
 * resolved as R grows. The GPU reconstructs p/y and its derivative
 * from the same coefficients. See docs/numerics/sky.md.
 *
 * @param radius - Positive f32 detector radius in M, at least 6.
 */
export function stellarLens(radius: number): StellarLens {
  const coefficients = new Float32Array(4 * (directSegments + windingSegments));
  const leading = writeWindings(coefficients, radius);
  const shoot = createShooter();
  const k = 4 / radius;
  const y0 = Math.PI / 2 + Math.sqrt(Math.PI ** 2 / 4 + k);
  const offset = (join - Math.PI) / 2;
  const y1 = k / (offset + Math.sqrt(offset * offset + k));
  const origin = Math.log(y0);
  const span = Math.log(y0 / y1);
  const scale = join / span;
  const step = (2 * join) / directSegments;
  // At α = 0 the outward limit is p = 2/√f, with p′ = 0.
  const first = 2 / (Math.sqrt(1 - 2 / radius) * y0);
  let left = { value: first, tangent: (first * step) / (scale + y0 + k / y0) };
  for (let i = 1; i <= directSegments; i++) {
    // α = π + k/y − y increases strictly with t = log(y₀/y).
    let low = 0;
    let high = span;
    for (let j = 0; j < 40; j++) {
      const t = 0.5 * (low + high);
      const y = y0 * Math.exp(-t);
      if (Math.PI + k / y - y + t * scale < i * step) {
        low = t;
      } else {
        high = t;
      }
    }
    const y = y0 * Math.exp(-0.5 * (low + high));
    const delta = k / y - y;
    const z = k / y + y;
    const { p, derivative } = directImage(shoot, radius, Math.PI + delta, delta);
    const right = {
      value: p / y,
      tangent: ((p + z * derivative) * step) / (y * (scale + z)),
    };
    writeSegment(coefficients, windingSegments + i - 1, left, right);
    left = right;
  }
  return { radius, leading, origin, scale, coefficients };
}
