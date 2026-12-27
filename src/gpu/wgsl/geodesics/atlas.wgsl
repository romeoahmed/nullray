fn kerr_rotate(v: vec3f, phase: f32) -> vec3f {
  let angle = principal_angle(phase);
  let c = cos(angle);
  let s = sin(angle);
  return vec3f(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}

/** Restore physical chart orientation once, before accepting a step or sampling a source. */
fn kerr_oriented(state: KerrOrbitState) -> KerrOrbitState {
  if (state.phase == 0) { return state; }
  return KerrOrbitState(state.radial, kerr_rotate(state.direction, state.phase),
    kerr_rotate(state.angular, state.phase), 0, state.coordinate_tail);
}

/** atanh(x) / x, |x| ≤ 1/8. The omitted x^10/11 is smaller than f32 roundoff. */
fn kerr_atanh_ratio(x: f32) -> f32 {
  let y = x * x;
  return 1 + y * (1.0/3 + y * (1.0/5 + y * (1.0/7 + y/9)));
}

/**
 * Return (a I, r*, valid), whose radial derivatives are a/Δ and (r²+a²)/Δ.
 * The final lane is zero at a horizon pole; transition only in a regular overlap.
 */
fn kerr_chart_primitives(space: vec2f, radius: f32) -> vec3f {
  return kerr_primitives_at(space, radius, radius - 1, kerr_delta(radius, false));
}

fn kerr_primitives_at(space: vec2f, radius: f32, shifted: f32, delta: f32) -> vec3f {
  let a = space.x;
  let roots = kerr_roots();
  let d = roots.discriminant;
  if (delta == 0) { return vec3f(0); }
  var integral: f32;
  if (roots.kind == HORIZONLESS) {
    if (!(d < 0)) { return vec3f(0); }
    let root = sqrt(-d);
    integral = -atan2(root, shifted) / root;
  } else if (roots.kind == EXTREMAL_HORIZON) {
    integral = -1 / shifted;
  } else {
    let root = sqrt(d);
    // Series on both sides avoid subtracting nearly equal logarithms.
    if (abs(shifted) > 8 * root) {
      integral = -kerr_atanh_ratio(root / shifted) / shifted;
    } else if (8 * abs(shifted) < root) {
      integral = -kerr_atanh_ratio(shifted / root) * shifted / d;
    } else if (d <= 0.25) {
      let far = abs(shifted) + root;
      integral = sign(shifted) * log(abs(delta) / (far * far)) / (2 * root);
    } else {
      integral = (log(abs(radius - roots.outer)) - log(abs(radius - roots.inner))) / (2 * root);
    }
  }
  return vec3f(a * integral, radius + log(abs(delta)) + (2 - space.y * space.y) * integral, 1);
}

struct IngoingEvent {
  direction: vec3f,
  time: f32,
}

/** All emitting structures use ingoing longitude and null time in the exterior. */
fn ingoing_event(space: vec2f, g: KerrGeometry, time: f32) -> IngoingEvent {
  if (g.chart > 0) { return IngoingEvent(g.direction, time); }
  let primitive = kerr_chart_primitives(space, g.radius);
  let angle = 2 * primitive.x;
  return IngoingEvent(kerr_rotate(g.direction, angle), time + 2 * primitive.y);
}

/**
 * Recover ordinary null-chart state from a bifurcation patch away from its sphere.
 * Requires nonzero radial velocity; exact bifurcation placement has no finite w here.
 */
fn kerr_regular(input: KerrOrbit) -> KerrOrbit {
  var path = input;
  let chart_data = path.bifurcation;
  if (chart_data.z == 0 || path.state.radial.y == 0) { return path; }
  let time = (path.state.radial.z + log(abs(path.state.radial.y))) / (path.chart * chart_data.z);
  path.state.direction = kerr_rotate(path.state.direction, chart_data.w * time);
  path.state.angular = kerr_rotate(path.state.angular, chart_data.w * time);
  path.state.radial.z = time;
  path.bifurcation = vec4f(0);
  return path;
}

/** Finite chart transition at a zero-energy radial turn on the bifurcation sphere. */
fn kerr_bifurcation_flip(input: KerrOrbit) -> KerrOrbit {
  var path = input;
  let chart_data = path.bifurcation;
  let r = path.state.radial.x;
  let a = path.space.x;
  let difference = path.constants.y - a * path.constants.x;
  let fr = path.plasma.x * r * r / (r * r + path.plasma.y);
  let mass = difference * difference + path.constants.z + path.carter_tail + path.constants.w * r * r + fr;
  let logarithm = log(abs(r - chart_data.y));
  let horizon_scale = chart_data.x * chart_data.x + a * a;
  let other_scale = chart_data.y * chart_data.y + a * a;
  path.state.radial.z = -path.state.radial.z + 2 * chart_data.z * r - (1 + other_scale / horizon_scale) * logarithm - log(mass);
  let angle = 2 * path.chart * chart_data.w * (r + 2 * logarithm);
  path.state.direction = kerr_rotate(path.state.direction, angle);
  path.state.angular = kerr_rotate(path.state.angular, angle);
  path.chart = -path.chart;
  return path;
}

/** Switch coordinate overlaps before their poles. Infinity is not a chart overlap. */
fn kerr_condition(input: KerrOrbit) -> KerrOrbit {
  var path = input;
  var x = path.state.radial.x;
  let roots = kerr_roots();
  if (scaled_radial_flow(path) && abs(x) >= 0.5) {
    path.state.radial.y *= abs(x);
    path.radial_medium = false;
  }
  if (!capture_only && path.constants.x == 0 && (path.space.x == 0 || path.constants.y == 0) && roots.discriminant > 0 && x != 0) {
    var r = x;
    if (path.inverse) { r = 1 / x; }
    let outer = roots.outer;
    let inner = roots.inner;
    let is_outer = r >= 1 || roots.kind == SINGLE_HORIZON;
    let radius = select(inner, outer, is_outer);
    let other = select(outer, inner, is_outer);
    if (path.bifurcation.z != 0 && path.bifurcation.x == radius) { return path; }
    path = kerr_regular(path);
    var velocity = path.state.radial.y;
    if (path.inverse) { velocity = -velocity * r * r; }
    if (velocity != 0) {
      let scale = radius * radius + path.space.x * path.space.x;
      if (!(scale > 0) || radius == 1) { return path; }
      let kappa = (radius - 1) / scale;
      let omega = path.space.x / scale;
      let time = path.state.radial.z;
      path.state.direction = kerr_rotate(path.state.direction, -omega * time);
      path.state.angular = kerr_rotate(path.state.angular, -omega * time);
      path.state.coordinate_tail = 0;
      path.state.radial = vec4f(r, velocity, path.chart * kappa * time - log(abs(velocity)), path.state.radial.w);
      path.bifurcation = vec4f(radius, other, kappa, omega);
      path.inverse = false;
      return path;
    }
    return path;
  }
  // The two overlaps have different entry and exit radii. Keep ρ as
  // the integrated coordinate across r = 1: steps can be smaller than
  // the spacing of f32 values near one while still resolving the throat.
  if (path.center.x != 0) {
    if (abs(x) > 0.5) {
      x += 1;
      path.state.radial.x = x;
      path.state.coordinate_tail = 0;
      if (compensated_clock(path)) {
        // Leave only the low part in the local integrator. Shift the
        // source clocks by the high part, including after an outer turn.
        let time = shell_sum(path.state.radial.zw, vec2f(path.delay, 0));
        path.delay = time.x;
        path.state.radial.z = time.y;
        path.state.radial.w = 0;
      }
      if (extremal_mode) { path.throat = KerrThroat(); }
      path.center = vec2f(0);
    }
  } else if (abs(roots.discriminant) <= 0.0625 && x > 0.75 && x < 1.25) {
    // Near one, losing the low part of 1/r at launch can perturb the
    // local dragging rate even when converting back gives the same r.
    var offset = shell_round(shell_round(x - 1) + path.state.coordinate_tail);
    if (path.inverse) {
      offset = -offset / x;
      path.state.radial.y = -path.state.radial.y / (x * x);
      path.inverse = false;
    }
    path.state.radial.x = offset;
    path.state.coordinate_tail = 0;
    path.center = vec2f(1, shell_center(path));
    if (extremal_mode && roots.kind == EXTREMAL_HORIZON && abs(path.space.x) == 1) {
      path.throat = throat_coefficients(path);
    }
    x = offset;
  }
  if (path.center.x == 0 && abs(x) > 1) {
    path.state.radial.x = 1 / x;
    path.state.coordinate_tail = 0;
    path.state.radial.y = -path.state.radial.y / (x * x);
    path.inverse = !path.inverse;
    x = path.state.radial.x;
  }
  if (capture_only) { return path; }
  // K = 0 in a spherical plasma gives R = r²[E²r² − Δ A_p/(r²+r₀²)].
  // Change parameter only below the exterior source region. The distinct
  // exit radius avoids repeated conversions at the overlap.
  if (!scaled_radial_flow(path) && abs(x) < 0.25 && x != 0 && plasma_enabled(path.plasma.x) &&
      roots.kind != HORIZONLESS && spherical_core(path) && path.constants.x != 0 &&
      all(path.constants.yz == vec2f(0)) && all(path.state.angular == vec3f(0))) {
    path.state.radial.y /= abs(x);
    path.radial_medium = true;
  }
  let a = path.space.x;
  let b = a * (a * path.constants.x - path.constants.y);
  var p = kerr_p(path.constants.x, b, x, path.inverse);
  if (path.center.x != 0) { p = path.center.y + path.constants.x * x * (2 + x); }
  let v = select(path.state.radial.y, -path.state.radial.y, path.inverse);
  if (path.chart * sign(p) * sign(v) <= 0) { return path; }
  if (path.inverse && x == 0) { return path; }
  var primitive: vec3f;
  if (path.center.x != 0) {
    primitive = kerr_primitives_at(path.space, 1 + x, x, x * x - roots.discriminant);
  } else {
    var radius = x;
    if (path.inverse) { radius = 1 / x; }
    primitive = kerr_chart_primitives(path.space, radius);
  }
  if (primitive.z == 0) { return path; }
  let angle = -2 * path.chart * primitive.x;
  path.state.direction = kerr_rotate(path.state.direction, angle);
  path.state.angular = kerr_rotate(path.state.angular, angle);
  let clock = advance_clock(path, vec2f(-2 * path.chart * primitive.y, 0));
  path.state.radial = vec4f(path.state.radial.xy, clock);
  path.chart = -path.chart;
  return path;
}

/**
 * Switch null time at a spherical pericenter close to a small inner horizon.
 * The gap to r₋ can be much smaller than one ulp of r. At the turn Δ = P²/D
 * gives its logarithm without subtracting two nearly equal radii.
 */
fn spherical_turn_chart(input: KerrOrbit) -> KerrOrbit {
  let roots = kerr_roots();
  let r = input.state.radial.x;
  if (roots.discriminant <= 0.25 || r <= 0 || r > roots.inner) { return input; }
  let shell = kerr_radial(input, r);
  if (input.chart * sign(input.constants.x) >= 0 || !(shell.mass > 0)) { return input; }
  let far = log(roots.outer - r);
  let log_delta = 2 * log(abs(input.constants.x)) + select(4.0, 2.0, scaled_radial_flow(input)) * log(r) - log(shell.mass);
  let integral = (2 * far - log_delta) / (2 * sqrt(roots.discriminant));
  let tortoise = r + 2 * far + roots.inner * roots.inner * integral;
  var path = input;
  path.state.radial.z -= 2 * path.chart * tortoise;
  path.chart = -path.chart;
  return path;
}

/**
 * Keep the local rates used to construct the affine momentum. Recovering
 * small radial or polar components from large Cartesian terms can erase
 * them near a turn or a rapidly rotating horizon.
 */
struct MaterialTangent {
  affine: vec4f,
  chart: vec3f, // r′, (cos θ)′, w′ in the active chart
  angular: vec3f, // canonical J in this chart
}

fn material_tangent(
  a: f32, chart: f32, r: f32, n: vec3f, j: vec3f, v: f32, rate: vec3f, clock: f32, scale: f32
) -> MaterialTangent {
  let spatial = v * n + r * rate + chart * a * cross(vec3f(0, 0, 1), rate);
  let affine = vec4f(clock - chart * v, spatial) / scale;
  return MaterialTangent(affine, vec3f(v, rate.z, clock), j);
}

/**
 * Future affine tangent at a finite event in an ordinary null chart.
 * Sources and the heated annulus lie outside the horizons. A bifurcation
 * orbit has E = aL = 0 and R = −Δ(K + fᵣ), so cannot reach this region.
 * The throat chart is confined below the innermost source.
 */
fn kerr_tangent(path: KerrOrbit) -> MaterialTangent {
  var r = path.state.radial.x + path.center.x;
  var v = path.state.radial.y;
  if (path.inverse) { r = 1 / r; v = -v * r * r; }
  let derivative = kerr_derivative(path, path.state).state;
  let sigma = r * r + path.space.x * path.space.x * path.state.direction.z * path.state.direction.z;
  let axial = vec3f(0, 0, 1);
  let rate = derivative.direction + derivative.phase * cross(axial, path.state.direction);
  return material_tangent(path.space.x, path.chart, r, path.state.direction, path.state.angular, v, rate,
    derivative.radial.z, select(sigma, abs(r), scaled_radial_flow(path)));
}

/**
 * Update one valid adjoining block: lanes are (kind, universe, stationary side).
 * Kinds 0–5 are exterior, black hole, interior, white hole, naked, disconnected.
 * radial_sign is future-oriented even when the numerical step traces backward.
 */
fn kerr_cross_block(block: vec3i, outer: bool, radial_sign: f32, side: i32, extremal: bool) -> vec3i {
  if (extremal) {
    if (block.x == 0) { return vec3i(2, block.y - i32(radial_sign > 0), side); }
    if (block.x != 2) { return vec3i(-1); }
    return vec3i(0, block.y + i32(radial_sign > 0), side);
  }
  if (outer) {
    if (block.x == 0) { return vec3i(select(3, 1, radial_sign < 0), block.y, 0); }
    if (block.x != 1 && block.x != 3) { return vec3i(-1); }
    return vec3i(0, block.y, side);
  }
  if (block.x == 1) { return vec3i(2, block.y, side); }
  if (block.x == 3) { return vec3i(2, block.y - 1, side); }
  if (block.x != 2) { return vec3i(-1); }
  return vec3i(select(3, 1, radial_sign < 0), block.y + i32(radial_sign > 0), 0);
}

/** Scaled radial offset, positive on the greater-r side for positive inverse radii. */
fn kerr_root_distance(path: KerrOrbit, x: f32, outer: bool) -> f32 {
  let inverse = path.inverse;
  let roots = kerr_roots();
  if (roots.discriminant <= 0.25) {
    let offset = sqrt(roots.discriminant);
    let gap = select(-offset, offset, outer);
    if (path.center.x != 0) { return x - gap; }
    if (inverse) { return (1 - x) - gap * x; }
    return (x - 1) - gap;
  }
  let radius = select(roots.inner, roots.outer, outer);
  if (inverse) { return 1 - radius * x; }
  return x - radius;
}

fn kerr_continue_block(path: KerrOrbit, end: KerrOrbitState, h: f32, initial: vec3i) -> vec3i {
  let roots = kerr_roots();
  if (roots.kind == HORIZONLESS || initial.x >= 4) { return initial; }
  if (in_inner_patch(path)) {
    // A turn can round onto r₋. With B > 0 the sign of P²−v²
    // distinguishes the two blocks even within one radial ulp.
    let inner = end.radial.y == 0 || abs(end.radial.y) < abs(kerr_radial(path, end.radial.x).p);
    if (inner == (initial.x == 2)) { return initial; }
    let momentum = inner_momentum(path);
    if (momentum == 0) { return vec3i(-1); }
    return kerr_cross_block(initial, false, select(-1.0, 1.0, inner), select(-1, 1, momentum > 0), false);
  }
  if (path.bifurcation.z != 0) {
    if (path.state.radial.y == 0 || sign(path.state.radial.y) == sign(end.radial.y)) { return initial; }
    let outer = path.bifurcation.x > path.bifurcation.y;
    let increment = select(select(-1, 1, initial.x == 1), 0, outer);
    return vec3i(select(1, 3, initial.x == 1), initial.y + increment, 0);
  }
  let outer = roots.outer;
  let inner = roots.inner;
  let travel = (end.radial.x - path.state.radial.x) * select(1.0, -1.0, path.inverse);
  let radial_sign = sign(travel) * sign(h);
  let inward = travel < 0;
  var block = initial;
  for (var i = 0u; i < 2u; i++) {
    let is_outer = (i == 0u) == inward;
    if (!is_outer && roots.kind != HORIZON_PAIR) { continue; }
    // A subnormal inner radius may flush to zero. Do not cross a lost boundary.
    if (!is_outer && inner < 1.17549435e-38) {
      if (!path.inverse && min(path.state.radial.x, end.radial.x) <= 1.17549435e-38 && max(path.state.radial.x, end.radial.x) >= 0) { return vec3i(-1); }
      continue;
    }
    let radius = select(inner, outer, is_outer);
    let before = kerr_root_distance(path, path.state.radial.x, is_outer);
    let after = kerr_root_distance(path, end.radial.x, is_outer);
    if (before == 0) {
      if (after == 0) { continue; }
      let stationary = is_outer == (after > 0);
      let current_stationary = select(block.x == 2, block.x == 0, is_outer);
      if (stationary == current_stationary) { continue; }
    } else if (sign(before) == sign(after)) { continue; }
    var p = kerr_p(path.constants.x, path.space.x * (path.space.x * path.constants.x - path.constants.y), radius, false);
    if (path.center.x != 0) {
      let gap = select(-1.0, 1.0, is_outer) * sqrt(roots.discriminant);
      p = path.center.y + path.constants.x * gap * (2 + gap);
    }
    block = kerr_cross_block(block, is_outer, radial_sign, select(-1, 1, p >= 0), roots.kind == EXTREMAL_HORIZON);
  }
  return block;
}
