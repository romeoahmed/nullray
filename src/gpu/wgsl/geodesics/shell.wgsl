// Switch before cancellation makes a normal projection too large for one step.
const shell_cancellation = 0.004;

/**
 * Materialize an f32 result before recovering its rounding error. The
 * exponent test makes the intermediate bits observable and explicitly
 * flushes subnormals, which WGSL permits a device to drop anyway.
 */
fn shell_round(x: f32) -> f32 {
  return select(0.0, x, (bitcast<u32>(x) & 0x7f800000u) != 0u);
}

fn shell_normalize(head: f32, tail: f32) -> vec2f {
  let high = shell_round(head + tail);
  return vec2f(high, shell_round(shell_round(head - high) + tail));
}

fn shell_lead(x: f32) -> f32 {
  return bitcast<f32>((bitcast<u32>(x) + 0x800u) & 0xfffff000u);
}

fn shell_product(a: vec2f, b: vec2f) -> vec2f {
  // Split each 24-bit head into two 12-bit parts. Their pairwise
  // products are exact for normal values. Keep the small differences
  // distinct even when a driver can contract or reassociate sums.
  let head = shell_round(a.x * b.x);
  let hi = vec2f(shell_lead(a.x), shell_lead(b.x));
  let lo = vec2f(shell_round(a.x - hi.x), shell_round(b.x - hi.y));
  let diff = shell_round(hi.x * hi.y - head);
  let first = shell_round(diff + lo.x * hi.y);
  let second = shell_round(first + hi.x * lo.y);
  let residual = shell_round(second + lo.x * lo.y);
  let tail = residual + a.x * b.y + a.y * b.x + a.y * b.y;
  return shell_normalize(head, shell_round(tail));
}

/** Keep the remainder in 1/r for a finite nonzero radius at launch or a disk edge. */
fn shell_reciprocal(radius: f32) -> vec2f {
  let x = shell_round(1 / radius);
  let product = shell_product(vec2f(radius, 0), vec2f(x, 0));
  return vec2f(x, (shell_round(1 - product.x) - product.y) / radius);
}

fn shell_sum(a: vec2f, b: vec2f) -> vec2f {
  let head = shell_round(a.x + b.x);
  let large = select(a.x, b.x, abs(a.x) < abs(b.x));
  let small = select(b.x, a.x, abs(a.x) < abs(b.x));
  let difference = shell_round(large - head);
  return shell_normalize(head, shell_round(shell_round(difference + small) + (a.y + b.y)));
}

/** Divide by a pair with nonzero leading term and recover the quotient residual. */
fn shell_quotient(numerator: vec2f, denominator: vec2f) -> vec2f {
  let q = shell_round(numerator.x / denominator.x);
  let remainder = shell_sum(numerator, -shell_product(vec2f(q, 0), denominator));
  return shell_normalize(q, (remainder.x + remainder.y) / denominator.x);
}

/**
 * Bring a chart or material angle back to the interval of the WGSL
 * sin/cos accuracy guarantee. A large turn count times one rounded 2π
 * can move a direction by radians. Split the count and the first two
 * pieces of 2π into 12-bit factors for exact normal products.
 */
fn principal_angle(angle: f32) -> f32 {
  if (abs(angle) < 3.141592653589793) { return angle; }
  let turns = round(angle * 0.1591549430918953);
  let high = shell_lead(turns);
  let low = turns - high;
  // 2π = 3217·2⁻⁹ − 2391·2⁻²⁷ − 3.4822062782·10⁻⁹.
  var r = shell_round(angle - high * 6.283203125);
  r = shell_round(r - low * 6.283203125);
  r = shell_round(r + high * 0.000017814338207244873);
  r = shell_round(r + low * 0.000017814338207244873);
  r += turns * 3.4822062782e-9;
  if (abs(r) < 3.141592653589793) { return r; }
  // Rounding a large quotient can leave more than half a turn.
  let cycles = r * 0.1591549430918953;
  return (cycles - round(cycles)) * 6.283185307179586;
}

/** Remove whole turns from a two-term angle before rounding at unit scale. */
fn shell_angle(angle: vec2f) -> f32 {
  let tau = vec2f(6.2831854820251465, -1.7484555314695172e-7);
  let turns = round(angle.x / tau.x);
  let small = shell_sum(angle, -shell_product(tau, vec2f(turns, 0)));
  return small.x + small.y;
}

// Resolve the small residual in P(1) once on entering the throat.
fn shell_center(path: KerrOrbit) -> f32 {
  let a = vec2f(path.space.x, 0);
  let e = vec2f(path.constants.x, 0);
  let gap = shell_sum(shell_product(a, e), -vec2f(path.constants.y, 0));
  let result = shell_sum(e, shell_product(a, gap));
  return result.x + result.y;
}

/** Separated null radial potential at the two-term coordinate x. */
fn shell_potential(path: KerrOrbit, x: vec2f) -> f32 {
  let a = vec2f(path.space.x, 0);
  let e = vec2f(path.constants.x, 0);
  let gap = shell_sum(shell_product(a, e), -vec2f(path.constants.y, 0));
  let b = shell_product(a, gap);
  let k = shell_sum(shell_product(gap, gap), vec2f(path.constants.z, path.carter_tail));
  let x2 = shell_product(x, x);
  let unit = vec2f(1, 0);
  let roots = kerr_roots();
  let d = vec2f(roots.discriminant, roots.tail);
  var p: vec2f;
  var delta: vec2f;
  // Evaluate Δ in the best conditioned form for the chart. In r−1,
  // also recompute P(1) to retain the small gap at an almost double root.
  if (path.center.x != 0) {
    p = shell_sum(shell_sum(e, b), shell_product(e, shell_sum(2 * x, x2)));
    delta = shell_sum(x2, -d);
  } else if (path.inverse) {
    p = shell_sum(e, shell_product(b, x2));
    let offset = shell_sum(unit, -x);
    delta = shell_sum(shell_product(offset, offset), -shell_product(d, x2));
  } else {
    let q = vec2f(path.space.y, 0);
    p = shell_sum(shell_product(e, x2), b);
    let s = shell_sum(shell_product(a, a), shell_product(q, q));
    delta = shell_sum(shell_sum(x2, -2 * x), s);
  }
  let coefficient = shell_product(delta, select(unit, x2, path.inverse));
  var separation = k;
  if (plasma_enabled(path.plasma.x)) {
    // f_r = A r²/(r²+s) or A/(1+s x²) with x = 1/r. A rounded quotient
    // can exceed the entire residual at a plasma turn. Recover its low
    // term from the remainder before adding it to K.
    let scale = vec2f(path.plasma.y, 0);
    var numerator = vec2f(path.plasma.x, 0);
    var denominator: vec2f;
    if (path.inverse) {
      denominator = shell_sum(unit, shell_product(scale, x2));
    } else {
      var r2 = x2;
      if (path.center.x != 0) { r2 = shell_sum(unit, shell_sum(2 * x, x2)); }
      numerator = shell_product(numerator, r2);
      denominator = shell_sum(r2, scale);
    }
    separation = shell_sum(k, shell_quotient(numerator, denominator));
  }
  let residual = shell_product(p, p) - shell_product(coefficient, separation);
  return shell_round(residual.x) + shell_round(residual.y);
}

/**
 * When launching almost tangentially, determine the last bits of K from
 * P² − v² = Δ(K + f_r) in the launch chart. Angular roundoff alone can
 * exceed v². Keep the measured velocity and position. Limit the change
 * relative to K alone so a large plasma term cannot create angular momentum.
 */
fn shell_launch(path: KerrOrbit) -> f32 {
  let x = path.state.radial.x;
  let shell = kerr_radial(path, x);
  let v2 = path.state.radial.y * path.state.radial.y;
  let product = shell.delta * shell.mass;
  if (!(product > 0 && v2 < shell_cancellation * product)) { return 0; }
  let coefficient = shell.delta * select(1.0, x * x, path.inverse);
  if (!(coefficient >= 1.17549435e-38)) { return 0; }
  // Detector and heated exits both start with kerr_initial. The throat
  // expansion belongs only to projection after a chart change.
  let residual = shell_potential(path, vec2f(x, path.state.coordinate_tail)) - v2;
  let gap = path.space.x * path.constants.x - path.constants.y;
  let angular = coefficient * (gap * gap + path.constants.z);
  if (!(abs(residual) <= 1e-5 * angular)) { return 0; }
  return residual / coefficient;
}

/** Half of the second derivative of the separated potential in the active chart. */
fn shell_curvature(path: KerrOrbit, x: f32) -> f32 {
  let a = path.space.x;
  let q = path.space.y;
  let e = path.constants.x;
  let gap = a * e - path.constants.y;
  let k = gap * gap + path.constants.z + path.carter_tail;
  let b = a * gap;
  let c2 = 2 * b * e - k;
  let r = x + path.center.x;
  var curvature = c2 + 6 * e * e * r * r;
  if (path.inverse) {
    let c4 = b * b - (a * a + q * q) * k;
    curvature = c2 + 6 * x * (k + c4 * x);
  }
  if (plasma_enabled(path.plasma.x)) {
    // Both charts add −Δ A z²/(b + c z²), with z = r or 1/r.
    // The first derivative of A z²/(b + c z²) is 2 z times slope.
    let z2 = r * r;
    let constant_term = select(path.plasma.y, 1.0, path.inverse);
    let quadratic = select(1.0, path.plasma.y, path.inverse);
    let delta2 = select(1.0, a * a + q * q, path.inverse);
    let denominator = constant_term + quadratic * z2;
    let density = path.plasma.x / denominator;
    let slope = density * (constant_term / denominator);
    curvature -= delta2 * (density * z2)
      + (4 * r * (delta2 * r - 1) + kerr_delta(r, path.inverse) * (1 - 4 * (quadratic * z2 / denominator))) * slope;
  }
  return curvature;
}
