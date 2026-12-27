fn kerr_offset(y: KerrOrbitState, d: KerrOrbitState, h: f32) -> KerrOrbitState {
  return KerrOrbitState(y.radial + h * d.radial, y.direction + h * d.direction, y.angular + h * d.angular, y.phase + h * d.phase, 0);
}

/** Weights for the two endpoint values followed by the two step-scaled rates. */
fn hermite_weights(t: f32) -> vec4f {
  let u = 1 - t;
  return vec4f((1 + 2 * t) * u * u, t * t * (3 - 2 * t), t * u * u, t * t * (t - 1));
}

fn quartic_weight(t: f32) -> f32 {
  let u = t * (1 - t);
  return u * u;
}

struct KerrStep {
  state: KerrOrbitState,
  first: KerrOrbitState,
  last: KerrOrbitState,
  quartic: vec4f, // t²(1−t)² corrections to coordinate, velocity, chart time and phase
  error: f32,
  valid: bool,
}

/**
 * Interpolate an accepted step at t in [0,1]. Events and material use
 * the same segment. Keep the local phase and normalize the direction.
 */
fn kerr_interpolate(start: KerrOrbitState, step: KerrStep, h: f32, t: f32) -> KerrOrbitState {
  let w = hermite_weights(t);
  let end = step.state;
  let first = step.first;
  let last = step.last;
  let correction = quartic_weight(t) * step.quartic;
  let radial = w.x * start.radial + w.y * end.radial + h * (w.z * first.radial + w.w * last.radial);
  return KerrOrbitState(
    radial + vec4f(correction.xyz, 0),
    normalize(w.x * start.direction + w.y * end.direction + h * (w.z * first.direction + w.w * last.direction)),
    w.x * start.angular + w.y * end.angular + h * (w.z * first.angular + w.w * last.angular),
    w.y * end.phase + h * (w.z * first.phase + w.w * last.phase) + correction.w, 0);
}

/** Use the shifted polynomial only once its coefficients have been prepared. */
fn projection_potential(path: KerrOrbit, x: vec2f) -> f32 {
  if (extremal_mode && !capture_only && path.throat.centered) {
    return throat_polynomial(path, x).x;
  }
  return shell_potential(path, x);
}

struct RadialProjection {
  state: KerrOrbitState,
  valid: bool,
}

/**
 * Project the radial endpoint onto its conserved first integral. Newton corrections follow the
 * scaled normal in (coordinate, velocity), so velocity carries the correction on radial legs
 * while coordinate carries it at a simple turn. An uncorrectable gradient rejects the trial;
 * exhausting subsequent work remains unresolved.
 */
fn kerr_project_radial(path: KerrOrbit, input: KerrOrbitState, h: f32, tolerance: f32) -> RadialProjection {
  if (path.bifurcation.z != 0) { return RadialProjection(input, true); }
  var state = input;
  for (var iteration = 0u; iteration < 3u; iteration++) {
    var scale = 1 + abs(input.radial.xy);
    let shell = kerr_radial(path, state.radial.x);
    // In the spherical core, D can be tiny even when Δ is well resolved.
    // Divide the constraint and its normal by D together before squaring.
    var pv = vec2f(shell.p, state.radial.y);
    var normal = vec2f(shell.acceleration, -state.radial.y);
    let rescale = spherical_core(path) && shell.mass >= 1.17549435e-38 && shell.mass < 1
      && all(abs(pv) <= vec2f(sqrt(shell.mass)));
    if (rescale) {
      let root = sqrt(shell.mass);
      pv = vec2f(shell_round(pv.x / root), shell_round(pv.y / root));
      normal /= shell.mass;
    }
    let square = pv.x * pv.x;
    let product = shell.delta * select(shell.mass, 1.0, rescale);
    let velocity2 = pv.y * pv.y;
    let height = max(square, abs(product));
    var residual = (square - product) - velocity2;
    var roundoff = 9.5367431640625e-7 * height;
    // The same relative loss in F can exceed the absolute velocity
    // tolerance for a boosted observer. Keep the estimated uncertainty
    // δF / (2 |v|) below half the speed budget before changing precision.
    // Between close horizons a small speed error can accumulate over
    // thousands of turns even when P² and ΔB have opposite signs.
    let sensitive = (extremal_mode && path.throat.centered)
      || (!capture_only && path.center.x != 0 && kerr_roots().kind == HORIZON_PAIR)
      || velocity2 < shell_cancellation * height || roundoff > tolerance * abs(pv.y) * scale.y;
    let compensate = sensitive && !rescale && !scaled_radial_flow(path) && path.constants.w == 0;
    if (compensate) {
      let potential = projection_potential(path, vec2f(state.radial.x, state.coordinate_tail));
      residual = potential - velocity2;
      let radius2 = select(state.radial.x * state.radial.x, 1.0, path.inverse || path.center.x != 0);
      // At a = ±1, P(1) = 2E − aL is exact near the horizon branch.
      // The compensated centered potential has no unit-radius error floor.
      let terms = select(height + abs(shell.p * (path.constants.x * radius2)), height,
        extremal_mode && path.throat.centered);
      roundoff = 1e-14 * terms + 1.2e-7 * velocity2;
      let noise = 1e-13 * terms;
      // In the extremal throat a small speed bias accumulates over many
      // windings. On a resolved leg well away from a turn, keep the
      // integrated sign and take the magnitude from the first integral.
      let speed_floor = tolerance * tolerance * height;
      if (extremal_mode && !capture_only && path.throat.centered
          && velocity2 > speed_floor && potential > speed_floor
          && abs(h * shell.acceleration) < 0.5 * abs(state.radial.y)) {
        state.radial.y = sign(state.radial.y) * sqrt(potential);
        return RadialProjection(state, true);
      }
      let curvature = shell_curvature(path, state.radial.x);
      if (curvature > 0) {
        // F − (F′/2)²/(F″/2) estimates the minimum. Compare square
        // roots to avoid losing both sides to underflow near r = 0.
        let speed = abs(shell.acceleration) / sqrt(curvature);
        if (abs(potential) <= noise && speed <= sqrt(noise)) {
          return RadialProjection(input, false);
        }
        // Near the minimum a velocity correction δv moves x by about
        // h δv / 2. A simple turn still needs the full coordinate scale.
        if (speed <= 2 * abs(state.radial.y)) {
          scale.x = min(scale.x, abs(h) * scale.y / 2);
        }
      }
    }
    // Close to a double root, correcting roundoff in the subtraction along an
    // almost flat normal can move the endpoint farther than the entire step.
    // Stop iterating at the f32 noise scale. Never assign a sign to the potential.
    if (!(abs(residual) < 3.4e38)) { return RadialProjection(input, false); }
    if (abs(residual) <= roundoff) { break; }
    let gradient = 2 * normal * scale;
    if (!all(abs(gradient) < vec2f(3.4e38))) { return RadialProjection(input, false); }
    let magnitude = max(abs(gradient.x), abs(gradient.y));
    if (!(magnitude > 0)) { return RadialProjection(input, false); }
    let normalized = gradient / magnitude;
    let change = (residual / magnitude) / dot(normalized, normalized) * normalized * scale;
    var next = state.radial.xy - change;
    if (compensate) {
      let x = shell_sum(vec2f(state.radial.x, state.coordinate_tail), vec2f(-change.x, 0));
      next.x = x.x;
      state.coordinate_tail = x.y;
    } else {
      state.coordinate_tail = 0;
    }
    if (!all(abs(next) < vec2f(3.4e38))) { return RadialProjection(input, false); }
    if (all(next == state.radial.xy)) { break; }
    state.radial = vec4f(next, state.radial.zw);
  }
  return RadialProjection(state, true);
}

/**
 * The spherical singular boundary is inaccessible from a charged or
 * negative-radius sheet with nonzero angular momentum. Radial vacuum
 * solutions aimed at zero terminate analytically before this scale.
 */
fn spherical_core(path: KerrOrbit) -> bool {
  return path.space.x == 0 && !path.inverse && path.center.x == 0 && path.bifurcation.z == 0
    && path.constants.w == 0 && (path.space.y != 0 || path.state.radial.x < 0);
}

/**
 * Restore R = 0 at a simple spherical turn. A dense radius alone can
 * fall outside the inner horizon. Divide the Newton ratio by D before
 * forming products. Return zero if the trial needs a shorter step.
 */
fn spherical_turn(path: KerrOrbit, candidate: f32) -> f32 {
  let roots = kerr_roots();
  var r = candidate;
  for (var i = 0u; i < 4u; i++) {
    let shell = kerr_radial(path, r);
    if (shell.acceleration == 0 || !(shell.mass > 0)) { return 0; }
    let scaled = shell_round(shell.p / sqrt(shell.mass));
    let correction = (shell.delta - scaled * scaled) * shell_round(shell.mass / (2 * shell.acceleration));
    let next = r + correction;
    if (abs(correction) <= 4e-7 * abs(r)) {
      // At tiny charge even r − r₋ may flush to zero. Recover the
      // nearby root from Δ = (r₊ − r)(r₋ − r) = P²/D instead.
      if (roots.kind == HORIZON_PAIR && r > roots.inner / 2 && r < 1) {
        return roots.inner - scaled * scaled / (roots.outer - r);
      }
      return next;
    }
    r = next;
  }
  return 0;
}

/**
 * Clip to a simple radial turn. Dense output locates v = 0 but its
 * interpolated radius can lie on the wrong side of an emitting edge.
 * A normal correction here is just −R/R′. Retain its low term for edge
 * comparisons and reject any correction larger than the local tolerance.
 */
fn project_turn(path: KerrOrbit, input: KerrOrbitState, tolerance: f32) -> RadialProjection {
  var state = input;
  state.radial.y = 0;
  let x = state.radial.x;
  if (spherical_core(path) && x < 1) {
    let r = spherical_turn(path, x);
    let start = path.state.radial.x;
    state.radial.x = r;
    return RadialProjection(state, sign(r) == sign(start) && abs(r - x) <= tolerance * abs(start));
  }
  if (path.bifurcation.z == 0) {
    let rate = kerr_radial(path, x).acceleration;
    let residual = projection_potential(path, vec2f(x, 0));
    if (rate == 0 || !(abs(residual) <= 2 * tolerance * (1 + abs(x)) * abs(rate))) {
      return RadialProjection(input, false);
    }
    let turn = shell_sum(vec2f(x, 0), vec2f(-0.5 * residual / rate, 0));
    state.radial.x = turn.x;
    state.coordinate_tail = turn.y;
  }
  return RadialProjection(state, true);
}

/**
 * Add the completed increment once. Keep sub-ulp radial motion near
 * spherical orbits and the low part of time on long vacuum legs.
 */
fn kerr_advance(path: KerrOrbit, increment: KerrOrbitState) -> KerrOrbitState {
  var next = kerr_offset(path.state, increment, 1);
  if (path.constants.w == 0 && path.bifurcation.z == 0) {
    let x = shell_sum(vec2f(path.state.radial.x, path.state.coordinate_tail), vec2f(increment.radial.x, 0));
    next.radial.x = x.x;
    next.coordinate_tail = x.y;
  }
  next.radial = vec4f(next.radial.xy, advance_clock(path, increment.radial.zw));
  return next;
}

/**
 * Classical RK4 with a third-order embedded estimate. Substituting the
 * endpoint derivative for the fourth stage preserves all order-three
 * conditions. Their difference times h/6 estimates local error. Reuse
 * the endpoint derivative for dense output after radial projection.
 */
fn kerr_step(path: KerrOrbit, h: f32, tolerance: f32) -> KerrStep {
  let invalid = KerrStep();
  let k1 = kerr_derivative(path, path.state);
  if (!k1.valid) { return invalid; }
  let k2 = kerr_derivative(path, kerr_offset(path.state, k1.state, h / 2));
  if (!k2.valid) { return invalid; }
  let k3 = kerr_derivative(path, kerr_offset(path.state, k2.state, h / 2));
  if (!k3.valid) { return invalid; }
  let k4 = kerr_derivative(path, kerr_offset(path.state, k3.state, h));
  if (!k4.valid) { return invalid; }
  // Form the increment before adding it. Near a spherical photon orbit,
  // even the full increment can be less than one ulp for many steps.
  let increment = kerr_offset(kerr_offset(kerr_offset(kerr_offset(KerrOrbitState(),
    k1.state, h / 6), k2.state, h / 3), k3.state, h / 3), k4.state, h / 6);
  let unprojected = kerr_advance(path, increment);
  if (in_throat(path) && abs(unprojected.radial.x) >= 0.5) { return invalid; }
  let projection = kerr_project_radial(path, unprojected, h, tolerance);
  if (!projection.valid) { return invalid; }
  let state = projection.state;
  let last = kerr_derivative(path, state);
  if (!last.valid) { return invalid; }
  let difference = kerr_offset(kerr_offset(KerrOrbitState(), k4.state, h / 6), last.state, -h / 6);
  var scale = 1 + abs(state.radial);
  if (spherical_core(path)) {
    // A unit absolute floor would dwarf an entire small inner region.
    if (sign(path.state.radial.x) != sign(state.radial.x)) { return invalid; }
    // Leave the scaled parameter before a segment can reach an exterior source.
    if (scaled_radial_flow(path) && abs(state.radial.x) > 1) { return invalid; }
    scale.x = max(abs(path.state.radial.x), abs(state.radial.x));
  }
  let r = max(abs(difference.radial), abs(state.radial - unprojected.radial)) / scale;
  let n = abs(difference.direction);
  let j = abs(difference.angular) / (1 + abs(state.angular));
  let error = max(max(max(r.x, r.y), max(r.z, r.w)), max(max(n.x, max(n.y, n.z)), max(j.x, max(j.y, j.z))));
  return KerrStep(state, k1.state, last.state, vec4f(0), max(error, abs(difference.phase)), true);
}

/** Step controller. The exponent follows the leading power of h in each embedded estimate. */
fn kerr_step_scale(valid: bool, error: f32, tolerance: f32, exponent: f32) -> f32 {
  if (!valid) { return 0.25; }
  if (error <= tolerance / 32) { return 2; }
  return clamp(0.9 * pow(tolerance / error, exponent), 0.1, 2.0);
}
