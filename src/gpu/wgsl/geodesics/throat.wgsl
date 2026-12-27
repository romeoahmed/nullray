/**
 * Vacuum chart for a near-critical passage through the extremal Kerr throat.
 * With ρ = r−1, p = P(1), g² = E²(2+ρ)²−K+2pσ and chart sign ε, carry
 * ψ + aB and w + 2B. The change B = [(v+εp)/ρ + εg]/p cancels the
 * rapidly winding phase even on the inner leg. See docs/numerics/geodesics.md.
 */
override extremal_mode: bool = true;

// Keep the centered radial polynomial even on paths that can use the
// ordinary null angle. Only a positive base denotes rotated coordinates.
struct KerrThroat {
  gap: vec2f,  // A = 4E² − K
  base: vec2f, // g²(0) = A + 2pσ
  shift: f32,  // σ
  centered: bool,
}

fn in_throat(path: KerrOrbit) -> bool {
  return extremal_mode && path.throat.base.x > 0;
}

/**
 * (R, R′/2) near an extremal horizon. Subtracting ρ²K from P² can
 * bury the small root separation even with two-term products. Expand
 * around ρ = 0 using the saved A = 4E² − K and exact p = 2E − aL.
 */
fn throat_polynomial(path: KerrOrbit, rho: vec2f) -> vec2f {
  let e = vec2f(path.constants.x, 0);
  let p = vec2f(path.center.y, 0);
  let ep = shell_product(e, p);
  let e2 = shell_product(e, e);
  let x2 = shell_product(rho, rho);
  let middle = shell_sum(path.throat.gap, 2 * ep);
  let high = shell_sum(middle, shell_product(e2, shell_sum(4 * rho, x2)));
  let linear = shell_sum(4 * ep, shell_product(rho, high));
  let value = shell_sum(shell_product(p, p), shell_product(rho, linear));
  let slope = shell_sum(middle, shell_product(e2, shell_sum(6 * rho, 2 * x2)));
  let acceleration = shell_sum(2 * ep, shell_product(rho, slope));
  return vec2f(value.x, acceleration.x);
}

/** g² in the shifted coordinate. Keep the small difference at ρ = 0. */
fn throat_square(path: KerrOrbit, rho: f32) -> f32 {
  let e = path.constants.x;
  return path.throat.base.x + e * e * rho * (4 + rho);
}

/** The ratio (ρ + εv/g)/p loses precision outside the turn. Rationalize on ρ > 0. */
fn throat_rate(path: KerrOrbit, rho: f32, v: f32) -> vec2f {
  let e = path.constants.x;
  let p = path.center.y;
  let y = 2 + rho;
  let square = throat_square(path, rho);
  if (!(square > 0)) { return vec2f(0); }
  let g = sqrt(square);
  var ratio: f32;
  if (rho > 0) {
    let denominator = g * (rho * g - path.chart * v);
    if (!(denominator > 0)) { return vec2f(0); }
    ratio = -(p + 2 * rho * (e * y - path.throat.shift * rho)) / denominator;
  } else {
    ratio = (rho + path.chart * v / g) / p;
  }
  return vec2f(e * e * y * ratio, 1);
}

/** Change coordinates on the outer overlap. The sign of v is −ε. */
fn throat_overlap(input: KerrOrbit, direction: f32) -> KerrOrbit {
  var path = input;
  let rho = path.state.radial.x;
  let g = sqrt(throat_square(path, rho));
  let b = direction * path.chart * 2 * (g - path.constants.x * (2 + rho) + path.throat.shift * rho)
    / (path.center.y + rho * g + abs(path.state.radial.y));
  path.state.direction = kerr_rotate(path.state.direction, path.space.x * b);
  path.state.angular = kerr_rotate(path.state.angular, path.space.x * b);
  var clock = shell_sum(path.state.radial.zw, vec2f(2 * b, 0));
  if (direction < 0) {
    // Return the elapsed whole part to the source clocks. Even the
    // regularized time can exceed a million M near the triple root.
    path.throat.base = vec2f(0);
    let sum = shell_sum(vec2f(path.delay, 0), clock);
    path.delay = sum.x;
    clock = vec2f(sum.y, 0);
  }
  path.state.radial.z = clock.x;
  path.state.radial.w = clock.y;
  return path;
}

/**
 * A capture step need not resolve the polar period near a triple root.
 * Bound |R″/2| in the local ρ polynomial by adding absolute terms.
 */
fn capture_rate(path: KerrOrbit, angular_rate: f32) -> f32 {
  let e = abs(path.constants.x);
  if (!path.throat.centered) { return max(e, angular_rate); }
  let rho = abs(path.state.radial.x);
  return sqrt(abs(path.throat.gap.x) + 2 * e * abs(path.center.y) + 6 * e * e * rho * (2 + rho));
}

/** Resolve 4E²−K once on entering the centered extremal Kerr chart. */
fn throat_coefficients(path: KerrOrbit) -> KerrThroat {
  let e = path.constants.x;
  if (!(abs(path.center.y) < e / 128) || path.constants.w != 0 || plasma_enabled(path.plasma.x)) {
    return KerrThroat();
  }
  let twice = vec2f(2 * e, 0);
  let gap = shell_sum(vec2f(e, 0), -vec2f(path.space.x * path.constants.y, 0));
  let k = shell_sum(shell_product(gap, gap), vec2f(path.constants.z, path.carter_tail));
  let square = shell_sum(shell_product(twice, twice), -k);
  return KerrThroat(square, vec2f(0), 0, true);
}

/**
 * Enter and leave only in a source-free overlap. For A < 0 the factor
 * Eρ² + (2E−√K)ρ + p may have a positive turn outside the throat.
 * Use its discriminant to avoid subtracting large phases on that branch.
 */
fn throat_condition(input: KerrOrbit, source_radius: f32) -> KerrOrbit {
  let rho = input.state.radial.x;
  if (in_throat(input)) {
    if (input.chart > 0 && rho >= 0.125) { return throat_overlap(input, -1); }
    return input;
  }
  let p = input.center.y;
  if (!(p != 0 && rho > 0.03125 && rho < 0.15625 &&
        input.state.radial.y > 0 && input.chart < 0 && source_radius >= 1.5)) {
    return input;
  }
  let e = input.constants.x;
  let gap = input.throat.gap;
  if (gap.x < 0 && (p < 0 || gap.x <= -4 * e * (2 * sqrt(e * p) + p))) { return input; }

  // G must stay real at the small negative-ρ turn. Near the triple
  // root, balance ρ² against p/E when choosing the scale of the lift.
  // Use the same rounded σ in G² and in the rationalized rate.
  var path = input;
  var shift = e * sign(p);
  if (p > 0 && gap.x < e * e / 8) { shift = 0.5 * e * sqrt(e / p); }
  shift -= 0.5 * min(gap.x, 0) / p;
  path.throat.shift = shift;
  path.throat.base = shell_sum(gap, shell_product(vec2f(2 * shift, 0), vec2f(p, 0)));
  return throat_overlap(path, 1);
}

/**
 * Keep 2G(ρ)/p as a pair through reduction. Both the constant and the
 * ρ-dependent part of the angle can exceed a million radians at a turn.
 */
fn throat_turn(input: KerrOrbit) -> KerrOrbit {
  var path = input;
  let rho = vec2f(path.state.radial.x, path.state.coordinate_tail);
  let e = vec2f(path.constants.x, 0);
  let radial = shell_sum(4 * rho, shell_product(rho, rho));
  let square = shell_sum(path.throat.base, shell_product(shell_product(e, e), radial));
  // A failed jump leaves the outgoing chart in place. The caller
  // then classifies the ray as unresolved.
  if (rho.x == 0 || !(square.x > 0)) { return input; }
  let g = shell_round(sqrt(square.x));
  let residual = shell_sum(square, -shell_product(vec2f(g, 0), vec2f(g, 0)));
  let root = vec2f(g, (residual.x + residual.y) / (2 * g));
  let jump = shell_product(2 * root, shell_reciprocal(path.center.y));
  let angle = path.space.x * shell_angle(jump);
  path.state.direction = kerr_rotate(path.state.direction, angle);
  path.state.angular = kerr_rotate(path.state.angular, angle);
  path.delay = 2 * jump.x;
  let dt = 2 * (1 + rho.x + 2 * log(abs(rho.x)) + jump.y);
  let clock = shell_sum(path.state.radial.zw, vec2f(dt, 0));
  path.state.radial.z = clock.x;
  path.state.radial.w = clock.y;
  path.chart = 1;
  return path;
}
