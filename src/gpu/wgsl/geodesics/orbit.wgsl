// The host's single-horizon classification implies a = q = 0 exactly.
// Specialize the constants while sharing all dynamics and event rules.
override schwarzschild_mode: bool = false;

// Color pipelines specialize propagation. Maps, the inspector and
// standalone geodesics resolve the same switch from the supplied data.
override plasma_mode: u32 = 2u;
// Only the unrecorded vacuum capture pass has no angular observable.
override capture_only: bool = false;

fn plasma_enabled(amplitude: f32) -> bool {
  return plasma_mode == 1u || (plasma_mode == 2u && amplitude > 0);
}

/** All rays share the roots prepared for the uploaded spin and charge. */
struct KerrRoots {
  discriminant: f32,
  tail: f32,
  inner: f32,
  outer: f32,
  kind: f32,
}

const HORIZONLESS = 0.0;
const SINGLE_HORIZON = 1.0;
const HORIZON_PAIR = 2.0;
const EXTREMAL_HORIZON = 3.0;

/** Δ in r or x²Δ(1/x) in the reciprocal chart. The naked minimum retains its sign. */
fn kerr_delta(x: f32, inverse: bool) -> f32 {
  let roots = kerr_roots();
  // Center close roots at one. Rounding each radius before multiplying its
  // distance would lose the gap in the throat. Farther apart, factor at the
  // stored roots to retain the small inner radius.
  if (roots.discriminant <= 0.25) {
    let offset = 1 - x;
    if (inverse) { return offset * offset - roots.discriminant * x * x; }
    return offset * offset - roots.discriminant;
  }
  if (inverse) { return (1 - roots.outer * x) * (1 - roots.inner * x); }
  return (x - roots.outer) * (x - roots.inner);
}

/**
 * Reduced state: (active radial coordinate, future radial rate, null time/log amplitude, τ).
 * Direction n and canonical vector J avoid polar-coordinate denominators.
 * The fourth lane accumulates proper time for massive motion. Inside the
 * centered vacuum flow near coincident horizons it carries the clock rounding remainder.
 */
struct KerrOrbitState {
  radial: vec4f,
  direction: vec3f,
  angular: vec3f,
  // Local axial rotation since the beginning of a step. Zero at each restart.
  phase: f32,
  // Carry sub-ulp radial motion across accepted separated steps within a chart.
  coordinate_tail: f32,
}

/**
 * Separated flow with independent radial and spacetime chart choices.
 * Constants pack (E,L,C,mass²); space packs (a,q); plasma packs (A_p,r₀²).
 * Bifurcation packs (selected root, other root, κ_h, Ω_h); κ_h = 0 disables the patch.
 */
struct KerrOrbit {
  state: KerrOrbitState,
  constants: vec4f,
  space: vec2f,
  chart: f32, // ±1 for ordinary null charts, INNER_PATCH for the regular inner flow.
  inverse: bool,
  // In the throat store ρ = r − 1, with (1, P(1)) here. Otherwise
  // store r or 1/r and leave both lanes zero.
  center: vec2f,
  // Low term in the Carter constant for nearly tangent launches.
  carter_tail: f32,
  plasma: vec2f,
  bifurcation: vec4f,
  // Only strictly radial plasma in the source-free spherical core uses
  // dη = |r| dγ. Elsewhere all rates use Mino time γ.
  radial_medium: bool,
  throat: KerrThroat,
  // Constant high part of the vacuum chart time after leaving the throat, in M.
  delay: f32,
}

/** A long vacuum transit can accumulate tens of thousands of M in the centered chart. */
fn compensated_clock(path: KerrOrbit) -> bool {
  if (!extremal_mode || capture_only) { return false; }
  return path.throat.centered || (path.center.x != 0 && kerr_roots().kind == HORIZON_PAIR
    && path.constants.w == 0 && path.constants.x > 0 && !plasma_enabled(path.plasma.x));
}

/** Accumulate (null time, remainder) or the ordinary (chart time, proper time). */
fn advance_clock(path: KerrOrbit, increment: vec2f) -> vec2f {
  if (compensated_clock(path)) { return shell_sum(path.state.radial.zw, increment); }
  return path.state.radial.zw + increment;
}

fn scaled_radial_flow(path: KerrOrbit) -> bool {
  return plasma_mode != 0u && path.radial_medium;
}

struct KerrDerivative {
  state: KerrOrbitState,
  valid: bool,
}

fn kerr_orbit(g: KerrGeometry, charge: f32, p: vec4f, mass_squared: f32) -> KerrOrbit {
  return kerr_initial(g, charge, kerr_motion(g, p, mass_squared));
}

fn kerr_initial(g: KerrGeometry, charge: f32, motion: KerrMotion) -> KerrOrbit {
  var radial = vec4f(g.radius, motion.radial, 0, 0);
  let inverse = abs(g.radius) > 1;
  var tail = 0.0;
  if (inverse) {
    let x = shell_reciprocal(g.radius);
    radial = vec4f(x.x, -motion.radial / (g.radius * g.radius), 0, 0);
    tail = x.y;
  }
  return KerrOrbit(KerrOrbitState(radial, g.direction, motion.angular, 0, tail), motion.constants,
    vec2f(g.spin, charge), g.chart, inverse, vec2f(0), 0, vec2f(0, 1), vec4f(0), false, KerrThroat(), 0);
}

// Map a positive-radius annulus to ordered bounds in the active chart.
fn kerr_span(path: KerrOrbit, radii: vec2f) -> vec2f {
  if (path.inverse) { return 1 / radii.yx; }
  return radii - path.center.x;
}

struct KerrRadial {
  p: f32,
  delta: f32,
  mass: f32,
  acceleration: f32,
  half_mass: f32, // Half the derivative of the radial mass term in the ordinary charts.
  // K + f_r needed separately in reciprocal time, including at infinity.
  separation: f32,
}

/** P or x²P(1/x). Center the cancellation at |x|=1 in both charts. */
fn kerr_p(e: f32, b: f32, x: f32, inverse: bool) -> f32 {
  let coefficient = select(e, b, inverse);
  if (abs(x) > 0.75) { return (e + b) + coefficient * (x - 1) * (x + 1); }
  return select(b, e, inverse) + coefficient * x * x;
}

/** Keep P² − ΔD in factored form for both projection and the half derivative. */
fn kerr_radial(path: KerrOrbit, coordinate: f32) -> KerrRadial {
  let x = coordinate + path.center.x;
  let e = path.constants.x;
  let m = path.constants.w;
  let gap = path.space.x * e - path.constants.y;
  let b = path.space.x * gap;
  let k = gap * gap + path.constants.z + path.carter_tail;
  var p = kerr_p(e, b, x, path.inverse);
  var delta = kerr_delta(x, path.inverse);
  if (scaled_radial_flow(path)) {
    // Divide R by r² before forming the vanishing plasma term.
    let denominator = x * x + path.plasma.y;
    let density = path.plasma.x / denominator;
    let acceleration = e * e * x + density * ((1 - x) + delta * (x / denominator));
    return KerrRadial(e * abs(x), delta, density, acceleration, 0, density);
  }
  var separation = k;
  var mass = k + m * x * x;
  var half_mass = m * x;
  var half_delta = x - 1;
  if (path.center.x != 0) {
    p = path.center.y + e * coordinate * (2 + coordinate);
    delta = coordinate * coordinate - kerr_roots().discriminant;
    half_delta = coordinate;
  }
  if (path.inverse) {
    half_delta -= kerr_roots().discriminant * x;
    half_mass = k * x;
    if (plasma_enabled(path.plasma.x)) {
      let denominator = 1 + path.plasma.y * x * x;
      let fr = path.plasma.x / denominator;
      separation += fr;
      half_mass += fr * x / denominator;
    }
    mass = separation * x * x + m;
  } else if (plasma_enabled(path.plasma.x)) {
    let denominator = x * x + path.plasma.y;
    let fr = path.plasma.x / denominator;
    mass += fr * x * x;
    half_mass += fr * x * path.plasma.y / denominator;
  }
  var slope = 2 * p * select(e, b, path.inverse) * x - half_delta * mass - delta * half_mass;
  if (extremal_mode && path.throat.centered) {
    // Differentiate the shifted quartic. The leading terms of 2P E r
    // and ρK can nearly cancel even when the turn remains simple.
    slope = 2 * e * path.center.y * (1 + coordinate)
      + coordinate * (path.throat.gap.x + 2 * e * e * coordinate * (3 + coordinate));
  }
  return KerrRadial(p, delta, mass, slope, half_mass, separation);
}

/**
 * Split off rigid axial rotation. Its generator commutes with the residual
 * angular flow. Integrating a scalar angle avoids resolving each Cartesian
 * oscillation near a rapidly rotating horizon, including during a radial turn.
 */
fn kerr_derivative(path: KerrOrbit, state: KerrOrbitState) -> KerrDerivative {
  let e = path.constants.x;
  let l = path.constants.y;
  let c = path.constants.z;
  let m = path.constants.w;
  let a = path.space.x;
  let x = state.radial.x + path.center.x;
  let v = state.radial.y;
  let k = (l - a * e) * (l - a * e) + c + path.carter_tail;
  var drag: f32;
  var null_time: f32;
  var proper = 0.0;
  let invalid = KerrDerivative(KerrOrbitState(), false);
  if (path.bifurcation.z != 0) {
    let chart_data = path.bifurcation;
    let profile_denominator = x * x + path.plasma.y;
    let fr = path.plasma.x * x * x / profile_denominator;
    let profile_derivative = 2 * path.plasma.x * x * path.plasma.y / (profile_denominator * profile_denominator);
    let radial_mass = k + m * x * x + fr;
    if (!(radial_mass > 0) || x == chart_data.y) { return invalid; }
    let mass_derivative = 2 * m * x + profile_derivative;
    let delta = (x - chart_data.x) * (x - chart_data.y);
    let acceleration = -(x - 1) * radial_mass - delta * mass_derivative / 2;
    let rotation = -chart_data.w * path.chart * (x + chart_data.x) * v / (x - chart_data.y);
    let amplitude_rate = -v * ((1 - chart_data.z * (x + chart_data.x)) / (x - chart_data.y) + mass_derivative / (2 * radial_mass));
    let n = state.direction;
    let axial = vec3f(0, 0, 1);
    return KerrDerivative(KerrOrbitState(
      vec4f(v, acceleration, amplitude_rate, select(0.0, x * x + a * a * n.z * n.z, m != 0)),
      cross(state.angular, n),
      -a * a * m * n.z * cross(n, axial), rotation, 0), true);
  }
  let shell = kerr_radial(path, state.radial.x);
  if (capture_only) {
    let radial = vec4f(v, shell.acceleration, 0, 0);
    return KerrDerivative(KerrOrbitState(radial, vec3f(0), vec3f(0), 0, 0),
      all(abs(radial.xy) < vec2f(3.4e38)));
  }
  if (in_inner_patch(path)) {
    let roots = kerr_roots();
    let d = sqrt(roots.discriminant);
    let y = inner_offset(path, state.radial.x);
    if (!(x > 0 && y < 0 && shell.mass > 0)) { return invalid; }
    // Differentiate log |P−σv|. The pole at r₋ cancels, leaving only
    // P/(r−r₊) and half the logarithmic derivative of B = K + f_r.
    let ratio = shell.p / (y - d);
    drag = (ratio + shell.p * shell.half_mass / shell.mass - 2 * e * x) / d;
    null_time = (roots.inner * roots.inner + a * a) * drag + (x + roots.inner) * ratio;
  } else if (path.inverse) {
    let denominator = shell.p + path.chart * v;
    if (denominator == 0 || (m != 0 && x == 0)) { return invalid; }
    drag = shell.mass / denominator;
    var mass_term = 0.0;
    if (m != 0) { mass_term = m / (x * x); proper = 1 / (x * x) + a * a * state.direction.z * state.direction.z; }
    null_time = (1 + a * a * x * x) * (shell.separation + mass_term) / denominator;
  } else if (a == 0 && v == 0 && e != 0) {
    // At a spherical turn the r² in P cancels, even if P itself
    // would underflow at the inner horizon of a weakly charged hole.
    drag = 0;
    null_time = select(1.0, abs(x), scaled_radial_flow(path)) * shell.mass / e;
    if (m != 0) { proper = x * x; }
  } else {
    let denominator = shell.p - path.chart * v;
    if (denominator == 0 && shell.delta == 0) { return invalid; }
    if (denominator == 0) { drag = (shell.p + path.chart * v) / shell.delta; }
    else { drag = shell.mass / denominator; }
    null_time = (x * x + a * a) * drag;
    if (m != 0) { proper = x * x + a * a * state.direction.z * state.direction.z; }
  }
  null_time += a * (l - a * e * (1 - state.direction.z * state.direction.z));
  var rotation = a * (drag - e);
  if (in_throat(path)) {
    let rho = state.radial.x;
    let slow = throat_rate(path, rho, v);
    if (slow.y == 0) { return invalid; }
    rotation = a * slow.x;
    null_time = 2 * (e + slow.x) + rho * (2 + rho) * drag
      + a * (l - a * e * (1 - state.direction.z * state.direction.z));
  }
  let z = vec3f(0, 0, 1);
  let radial = vec4f(v, shell.acceleration, null_time, proper);
  let direction = cross(state.angular, state.direction);
  let angular = a * a * (e * e - m) * state.direction.z * cross(state.direction, z);
  return KerrDerivative(KerrOrbitState(radial, direction, angular, rotation, 0),
    abs(rotation) < 3.4e38 && all(abs(radial) < vec4f(3.4e38)) && all(abs(direction) < vec3f(3.4e38)) && all(abs(angular) < vec3f(3.4e38)));
}
