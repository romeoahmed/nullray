/**
 * Photon coordinates regular at an inner turn arbitrarily close to r₋.
 * The transformed angle and clock agree on both null charts. See the
 * derivation and overlap conditions in docs/numerics/geodesics.md.
 */
const INNER_PATCH = 0.0;

fn in_inner_patch(path: KerrOrbit) -> bool {
  return !schwarzschild_mode && !capture_only && path.chart == INNER_PATCH;
}

/** Keep the integrated displacement when 1 + ρ would round to one. */
fn inner_offset(path: KerrOrbit, x: f32) -> f32 {
  return select(x - 1, x, path.center.x != 0);
}

/** Resolve the sign of E(r² + a²) − aL near a horizon generator. */
fn inner_p(path: KerrOrbit, r: vec2f) -> f32 {
  let a = vec2f(path.space.x, 0);
  let scale = shell_sum(shell_product(r, r), shell_product(a, a));
  let energy = shell_product(scale, vec2f(path.constants.x, 0));
  return shell_sum(energy, -shell_product(a, vec2f(path.constants.y, 0))).x;
}

/**
 * On entry the ordinary chart satisfies σPv ≤ 0. On exit choose that
 * sign afresh, so |P−σv| is always a sum of magnitudes. Recovering a
 * sample for inspection needs only (rotation, time shift, chart sign).
 */
fn inner_shift(input: KerrOrbit, leaving: bool) -> vec3f {
  let roots = kerr_roots();
  let d = sqrt(roots.discriminant);
  let x = input.state.radial.x;
  let r = x + input.center.x;
  let far = d - inner_offset(input, x);
  let shell = kerr_radial(input, x);
  let a = input.space.x;
  let v = input.state.radial.y;
  var p = shell.p;
  if (v == 0) {
    // At a turn the entire logarithm can depend on the low coordinate.
    p = inner_p(input, shell_sum(vec2f(input.center.x, 0), vec2f(x, input.state.coordinate_tail)));
  }
  let speed = abs(p) + abs(v);
  if (!(speed > 0 && shell.mass > 0 && far > 0)) { return vec3f(0); }
  var sign_chart = input.chart;
  if (leaving) { sign_chart = select(1.0, -1.0, (p < 0) != (v > 0)); }
  let side = select(-sign_chart, sign_chart, leaving);
  let shift = -side * log((speed / sqrt(shell.mass)) / far) / d;
  let angle = a * shift;
  let clock = side * (r + 2 * log(far)) + (roots.inner * roots.inner + a * a) * shift;
  return vec3f(angle, clock, sign_chart);
}

/** Apply the full change only at the boundary of the overlap. */
fn inner_overlap(input: KerrOrbit, leaving: bool) -> KerrOrbit {
  let shift = inner_shift(input, leaving);
  if (shift.z == 0) { return input; }
  var path = input;
  path.state.direction = kerr_rotate(path.state.direction, shift.x);
  path.state.angular = kerr_rotate(path.state.angular, shift.x);
  path.state.radial = vec4f(path.state.radial.xy, advance_clock(input, vec2f(shift.y, 0)));
  path.chart = select(INNER_PATCH, shift.z, leaving);
  return path;
}

/**
 * Switch only in the direct, source-free region 0 < r < 1. Compare
 * P(r₋) to the radial scale d√B across half the horizon separation.
 */
fn inner_entry(path: KerrOrbit) -> KerrOrbit {
  let roots = kerr_roots();
  let a = path.space.x;
  if (path.inverse || roots.kind != HORIZON_PAIR || a == 0 || path.bifurcation.z != 0
      || path.constants.w != 0) { return path; }
  let x = path.state.radial.x;
  let y = inner_offset(path, x);
  let r = x + path.center.x;
  let d = sqrt(roots.discriminant);
  if (!(y < -d / 3 && y > -1.5 * d && r > roots.inner / 4)) { return path; }
  let e = path.constants.x;
  let p = a * (a * e - path.constants.y) + e * roots.inner * roots.inner;
  let shell = kerr_radial(path, x);
  if (!(shell.mass > 0) || path.chart * sign(shell.p) * sign(path.state.radial.y) > 0) { return path; }
  if (abs(p) >= 0.25 * d * sqrt(shell.mass)) { return path; }
  return inner_overlap(path, false);
}

/** Leave on the accepted endpoint. A wider interval prevents immediate reentry. */
fn inner_exit(path: KerrOrbit) -> KerrOrbit {
  let x = path.state.radial.x;
  let y = inner_offset(path, x);
  let roots = kerr_roots();
  let d = sqrt(roots.discriminant);
  if (y < -d / 6 && y > -1.75 * d && x + path.center.x > roots.inner / 8) { return path; }
  return inner_overlap(path, true);
}

/**
 * Sign of P(r₋) selects the stationary side. Recover the low part of
 * the horizon radius with one Newton correction. For close horizons,
 * correct √(1−a²−q²) before subtracting it from one.
 */
fn inner_momentum(path: KerrOrbit) -> f32 {
  let roots = kerr_roots();
  let d = shell_round(sqrt(roots.discriminant));
  let a = vec2f(path.space.x, 0);
  let a2 = shell_product(a, a);
  var r = vec2f(roots.inner, 0);
  if (d > 0.25) {
    let q = vec2f(path.space.y, 0);
    let delta = shell_sum(shell_sum(shell_product(r, r), -2 * r), shell_sum(a2, shell_product(q, q)));
    r.y = delta.x / (2 * d);
  } else {
    let square = shell_product(vec2f(d, 0), vec2f(d, 0));
    let residual = shell_sum(square, -vec2f(roots.discriminant, roots.tail));
    r = shell_sum(vec2f(1, 0), vec2f(-d, residual.x / (2 * d)));
  }
  return inner_p(path, r);
}
