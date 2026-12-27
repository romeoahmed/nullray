/** Outward f32 enclosures for source-exclusion proofs on bounded inputs. */
fn radial_enclosure(bounds: vec2f) -> vec2f {
  var lower = -1.17549435e-38;
  var upper = 1.17549435e-38;
  // Include possible flush-to-zero results. Normal values widen by one representable neighbour.
  if (abs(bounds.x) >= 1.17549435e-38) {
    lower = bitcast<f32>(bitcast<u32>(bounds.x) + select(1u, 0xffffffffu, bounds.x > 0));
  }
  if (abs(bounds.y) >= 1.17549435e-38) {
    upper = bitcast<f32>(bitcast<u32>(bounds.y) + select(0xffffffffu, 1u, bounds.y > 0));
  }
  if (abs(lower) < 1.17549435e-38) { lower = -1.17549435e-38; }
  if (abs(upper) < 1.17549435e-38) { upper = 1.17549435e-38; }
  return vec2f(lower, upper);
}

/**
 * When P² nearly cancels ΔK, carry a 12-bit head and an interval for the
 * remainder. All heads are zero or ≥ 2⁻³² in magnitude. Their products
 * are exact, as are differences from the rounded heads (Sterbenz).
 */
fn radial_split(value: f32, rest: vec2f) -> vec3f {
  let head = select(0.0, shell_lead(value), abs(value) >= 0x1p-32);
  // Keep the small residual separate from the widened interval sum.
  let residual = shell_round(value - head);
  return vec3f(head, radial_enclosure(rest + vec2f(residual)));
}

fn radial_sum(x: vec3f, y: vec3f) -> vec3f {
  let exchange = abs(x.x) < abs(y.x);
  let a = select(x.x, y.x, exchange);
  let b = select(y.x, x.x, exchange);
  // An exponent gap ≤ 11 leaves room for the carry in 24 bits.
  let separate = abs(a) > 2048 * abs(b);
  var rest = radial_enclosure(x.yz + y.yz);
  if (separate) { rest = radial_enclosure(rest + vec2f(b)); }
  return radial_split(a + select(b, 0, separate), rest);
}

fn radial_product(x: vec3f, y: vec3f) -> vec3f {
  // (h + u)(g + v) = hg + hv + u(g + v), with hg exact.
  let first = radial_enclosure(x.x * select(y.yz, y.zy, x.x < 0));
  let right = radial_enclosure(vec2f(y.x) + y.yz);
  let products = x.yyzz * right.xyxy;
  let second = radial_enclosure(vec2f(min(min(products.x, products.y), min(products.z, products.w)),
    max(max(products.x, products.y), max(products.z, products.w))));
  return radial_split(x.x * y.x, radial_enclosure(first + second));
}

/** Keep the degree-eight plasma polynomial below 2^120, even before cancellation. */
fn radial_bounded(path: KerrOrbit, radius: f32) -> bool {
  return all(abs(vec4f(path.space, radius, path.carter_tail)) <= vec4f(0x1p14))
    && all(abs(path.constants.xyz) <= vec3f(0x1p14))
    && (!plasma_enabled(path.plasma.x) || (path.plasma.y > 0 && all(abs(path.plasma) <= vec2f(0x1p14))));
}

/**
 * At P(1) = 0 in extremal Kerr, R = ρ²[E²(2+ρ)²−K] and K = E²+C.
 * A strict upper bound on 3E²−C below zero proves a unique simple
 * exterior turn. Include the detector residual in C before deciding.
 */
fn exterior_throat_turn(path: KerrOrbit) -> bool {
  if (!radial_bounded(path, 1)) { return false; }
  let e = radial_split(path.constants.x, vec2f(0));
  let square = radial_product(e, e);
  let c = radial_sum(radial_split(path.constants.z, vec2f(0)), radial_split(path.carter_tail, vec2f(0)));
  let gap = radial_sum(radial_sum(2 * square, square), -c.xzy);
  return gap.x < -gap.z;
}

/**
 * Direct vacuum mask for inward launches near the extremal Kerr branch.
 * Return −1 to use ordinary tracing, or 0/1/6 for an asymptote, escape
 * or horizon. No path or source can be reconstructed from this sign.
 */
fn extremal_mask(ray: KerrOrbit) -> i32 {
  let a = ray.space.x;
  let e = ray.constants.x;
  let l = a * ray.constants.y;
  let c = ray.constants.z;
  let tail = ray.carter_tail;
  // At r ≥ 4 this range puts the observer outside any forbidden band.
  // With E ≤ aL ≤ 2E, p is exact. Keep all scaled inputs normal.
  if (abs(a) != 1 || ray.space.y != 0 || !ray.inverse
      || !(ray.state.radial.x > 0 && ray.state.radial.x <= 0.25 && ray.state.radial.y < 0)
      || !(e >= 0x1p-30 && e <= 0x1p30 && l >= e && l <= 2 * e)) { return -1; }
  let bound = e * e;
  if (!(c >= bound && c <= 20 * bound && abs(tail) <= bound / 2)
      || (tail != 0 && abs(tail) < 0x1p-64 * bound)) { return -1; }

  // Normalize E to [1,2) with a power of two. Four base-256 digits
  // represent E and p. Allow eight fractional digits for the Carter
  // residual and leave any longer input to the integrator.
  let p = shell_round(2 * e - l);
  let scale = ldexp(1.0f, 1 - frexp(e).exp);
  var value = vec4f(e, p, c, tail) * vec4f(scale, scale, scale * scale, scale * scale);
  var factors: array<vec2f, 4>;
  var terms: array<vec3f, 9>;
  for (var i = 0u; i < 9u; i++) {
    let digit = trunc(value);
    value = (value - digit) * 256;
    if (i < 4u) { factors[i] = digit.xy; }
    terms[i].x = digit.z + digit.w;
  }
  if (value.w != 0) { return -1; }

  // Convolve (H, 8E², 8Ep), H = K − 4E(E+p) = C − 3E² − 6Ep + p².
  // Every integer subtotal stays below 2²² in magnitude.
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let pair = factors[i].x * factors[j];
      let h = factors[i].y * factors[j].y - 3 * pair.x - 6 * pair.y;
      terms[i+j] += vec3f(h, 8 * pair);
    }
  }
  for (var i = 8u; i > 0u; i--) {
    let carry = floor(terms[i] * 0x1p-8);
    terms[i] -= carry * 256;
    terms[i-1u] += carry;
  }
  // Compare H² with 64E³p. Carry toward the most significant digit.
  // A zero leading carry can conceal a strictly positive remainder.
  var carry = 0.0;
  var rest = false;
  for (var k = 16; k >= 0; k--) {
    var sum = carry;
    for (var j = max(0, k - 8); j <= min(k, 8); j++) {
      let left = terms[j];
      let right = terms[k-j];
      sum += left.x * right.x - left.y * right.z;
    }
    carry = floor(sum * 0x1p-8);
    rest = rest || sum != carry * 256;
  }
  if (terms[0].x >= 0 && (carry > 0 || (carry == 0 && rest))) { return 1; }
  if (p > 0 && (terms[0].x < 0 || carry < 0)) { return 6; }
  return 0;
}

/** Prove forbidden radii ±r for a massless ray within radial_bounded. */
fn radial_forbidden(path: KerrOrbit, radius: f32) -> bool {
  let a = radial_split(path.space.x, vec2f(0));
  let q = radial_split(path.space.y, vec2f(0));
  let r = radial_split(abs(radius), vec2f(0));
  let e = radial_split(path.constants.x, vec2f(0));
  let l = radial_split(path.constants.y, vec2f(0));
  let c = radial_sum(radial_split(path.constants.z, vec2f(0)), radial_split(path.carter_tail, vec2f(0)));
  let r2 = radial_product(r, r);
  let sum = radial_sum(radial_product(a, a), r2);
  let p = radial_sum(radial_product(e, sum), -radial_product(a, l).xzy);
  let gap = radial_sum(l, -radial_product(a, e).xzy);
  let delta = radial_sum(radial_sum(sum, -2 * r.xzy), radial_product(q, q));
  var first = radial_product(p, p);
  var k = radial_sum(radial_product(gap, gap), c);
  if (plasma_enabled(path.plasma.x)) {
    // Clear the strictly positive denominator of the even profile f_r.
    let d = radial_sum(r2, radial_split(path.plasma.y, vec2f(0)));
    first = radial_product(first, d);
    k = radial_sum(radial_product(k, d), radial_product(radial_split(path.plasma.x, vec2f(0)), r2));
  }
  // R(−r) = R(r) − 4r(K + f_r). One strict upper bound closes both sides.
  if (k.x < -k.y) { return false; }
  let result = radial_sum(first, -radial_product(delta, k).xzy);
  return result.x < -result.z;
}

/** A minimum of the vacuum quartic supplies a candidate, never a proof. */
fn radial_candidate(path: KerrOrbit, limit: f32) -> f32 {
  let a = path.space.x;
  let e = path.constants.x;
  // Guard the scale quotient and the cubic denominator separately.
  // Tiny values skip this candidate. The source edge remains available.
  if (abs(e) < 0x1p-30) { return limit; }
  let gap = path.constants.y - a * e;
  let k = gap * gap + path.constants.z + path.carter_tail;
  let quadratic = 2 * a * e * gap + k;
  if (quadratic <= 0) { return limit; }
  let scale = sqrt(quadratic / (6 * e * e));
  if (scale >= limit || scale < 0x1p-20) { return limit; }
  let d = 4 * e * e * scale * scale * scale;
  if (abs(k) > d) { return limit; }
  return min(limit, 2 * scale * cos(acos(clamp(-k / d, -1, 1)) / 3));
}

/** Enclose both the uploaded event and its rounded reciprocal-chart representative. */
fn radial_contains(path: KerrOrbit, launch: f32, radius: f32) -> bool {
  return abs(launch) < radius && (!path.inverse || abs(path.state.radial.x) * radius > 1);
}

/** A negative potential at both ends excludes all sources in this radial band. */
fn source_free_radial_band(path: KerrOrbit, launch: f32, source_radius: f32) -> bool {
  let limit = min(source_radius, 0x1p14);
  if (path.constants.w != 0 || !radial_contains(path, launch, limit) || !radial_bounded(path, limit)) {
    return false;
  }
  let radius = radial_candidate(path, limit);
  if (radial_contains(path, launch, radius) && radial_forbidden(path, radius)) { return true; }
  return radius < limit && radial_forbidden(path, limit);
}

/**
 * Recognize selected exactly represented vacuum horizon generators below all sources.
 * All reduced Killing/Carter and radial/angular data must vanish. The reduced
 * state omits the generator's affine scale; nearby rays keep ordinary tracing.
 */
fn source_free_horizon_generator(path: KerrOrbit, source_radius: f32) -> bool {
  if (any(path.constants != vec4f(0)) || path.state.radial.y != 0 || any(path.state.angular != vec3f(0)) || plasma_enabled(path.plasma.x)) {
    return false;
  }
  let a = path.space.x;
  let q = path.space.y;
  let schwarzschild = a == 0 && q == 0 && path.state.radial.x == select(2.0, 0.5, path.inverse);
  let extremal = ((abs(a) == 1 && q == 0) || (a == 0 && abs(q) == 1)) && path.state.radial.x == 1;
  return (schwarzschild && source_radius > 2) || (extremal && source_radius > 1);
}
