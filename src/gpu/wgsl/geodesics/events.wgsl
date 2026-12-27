/** Count the arrival at a zero, never departure from it. Products can underflow. */
fn crosses_zero(a: f32, b: f32) -> bool {
  return (a > 0 && b <= 0) || (a < 0 && b >= 0);
}

/**
 * Remaining great-circle angle for a Schwarzschild ray heading to r = 0.
 * Integrate in x = sqrt(r/radius). The symmetric fifth-power substitution
 * clusters midpoint nodes at the narrow radial core and the horizon.
 * A negative value signals loss of a positive radial denominator.
 */
fn schwarzschild_sweep(radius: f32, angular: f32, energy: f32, plasma: vec2f) -> f32 {
  // Scale all momenta together, including the plasma frequency. E may
  // vanish and the residual angular momentum can be arbitrarily small.
  let plasma_rate = sqrt(plasma.x);
  let scale = max(angular, max(abs(energy), plasma_rate));
  let j = angular / scale;
  let e = energy / scale;
  let frequency = plasma_rate / scale;
  var total = 0.0;
  for (var i = 0u; i < 96u; i++) {
    let t = (f32(i) + 0.5) / 96;
    let u = 1 - t;
    let t4 = t * t * t * t;
    let u4 = u * u * u * u;
    let weight = 1 / (t4 * t + u4 * u);
    let x = t4 * t * weight;
    let dx = 5 * t4 * u4 * weight * weight;
    let r = radius * x * x;
    let r2 = r * r;
    // Evaluate 2 − r without subtracting a node rounded up to the horizon.
    let gap = (2 - radius) + radius * u4 * u * weight * (1 + x);
    let medium = frequency * frequency * (r2 / (r2 + plasma.y));
    let potential = e * e * r2 * r + gap * (j * j + medium);
    if (!(potential > 0 && potential < 3.4e38)) { return -1; }
    total += dx * (j * inverseSqrt(potential));
  }
  return 2 * sqrt(radius) * (total / 96);
}

/**
 * Split if a Bernstein control polygon permits multiple crossings.
 * With opposite endpoint signs a reversal in the interior permits
 * three zeros. With equal signs, also split on a possible excursion.
 * Ignore interior zero coefficients. Count endpoints separately.
 */
fn multiple_events(start: f32, end: f32, b: f32, c: f32, d: f32) -> bool {
  if (start > 0 && end < 0) { return (b < 0 && (c > 0 || d > 0)) || (c < 0 && d > 0); }
  if (start < 0 && end > 0) { return (b > 0 && (c < 0 || d < 0)) || (c > 0 && d < 0); }
  if (start == 0 && end == 0) { return b != 0 || c != 0 || d != 0; }
  if (start > 0 || end > 0) { return b < 0 || c < 0 || d < 0; }
  return b > 0 || c > 0 || d > 0;
}

/**
 * Degree-elevate the Hermite cubic if the quartic adds Q/6 to
 * the middle control. For a cubic alone use the two interior
 * controls directly. A zero between them preserves sign variations.
 */
fn event_ambiguous(start: f32, end: f32, first: f32, last: f32, h: f32, q: f32) -> bool {
  if (q == 0) {
    return multiple_events(start, end, start + (h / 3) * first, 0, end - (h / 3) * last);
  }
  let middle = 0.5 * (start + end) + (h * (first - last) + q) / 6;
  return multiple_events(start, end, start + (h / 4) * first, middle, end - (h / 4) * last);
}

/** Keep the control polygon within an open hemisphere before normalizing dense output. */
fn direction_regular(a: vec3f, b: vec3f, first: vec3f, last: vec3f, h: f32) -> bool {
  let t = h / 3;
  return dot(a, a) > 0 && dot(a, b) > 0 && dot(a, a + t * first) > 0 && dot(a, b - t * last) > 0;
}

/** Split before locating radial turns and equatorial events. */
fn orbit_events_isolated(start: KerrOrbitState, trial: KerrStep, h: f32) -> bool {
  let end = trial.state;
  return direction_regular(start.direction, end.direction, trial.first.direction, trial.last.direction, h)
    && !event_ambiguous(start.radial.y, end.radial.y, trial.first.radial.y, trial.last.radial.y, h, trial.quartic.y)
    && !event_ambiguous(start.direction.z, end.direction.z, trial.first.direction.z, trial.last.direction.z, h, 0);
}

struct KerrSurface {
  state: KerrOrbitState,
  fraction: f32,
}

/**
 * Bisect one isolated scalar zero. Work relative to the boundary throughout
 * so a coordinate spanning a few ulps does not round to the boundary early.
 * Normalizing the interpolated direction does not change its latitude sign.
 */
fn crossing_fraction(a: f32, b: f32, first: f32, last: f32, h: f32, quartic: f32) -> f32 {
  var left = 0.0;
  var right = 1.0;
  for (var i = 0u; i < 24u; i++) {
    let t = (left + right) / 2;
    let w = hermite_weights(t);
    let value = w.x * a + w.y * b + h * (w.z * first + w.w * last) + quartic_weight(t) * quartic;
    if (sign(a) == sign(value)) { left = t; }
    else { right = t; }
  }
  return right;
}

/**
 * A ray can turn within one ulp of a physical disk radius.
 * Retain the error of 1/r alongside the radial coordinate's low term.
 */
fn disk_edge_coordinate(path: KerrOrbit, radius: f32) -> vec2f {
  if (!path.inverse) { return shell_sum(vec2f(radius, 0), vec2f(-path.center.x, 0)); }
  return shell_reciprocal(radius);
}

/**
 * Measure from the edge before interpolating. Reassociating the sums can
 * round both coordinates independently and erase the sign of a close miss.
 */
fn disk_distance(state: KerrOrbitState, edge: vec2f) -> f32 {
  return shell_round(state.radial.x - edge.x) + shell_round(state.coordinate_tail - edge.y);
}

/** Interpolate signed distances to the lower and upper bounds in the active chart. */
fn inside_annulus(a: vec2f, b: vec2f, first: f32, last: f32, h: f32, t: f32, quartic: f32) -> bool {
  let w = hermite_weights(t);
  let offset = w.x * a + w.y * b + h * (w.z * first + w.w * last) + quartic_weight(t) * quartic;
  return offset.x >= 0 && offset.y <= 0;
}

/**
 * Bisect an already bracketed equator or active radial-coordinate boundary.
 * The fraction refers to the accepted backward segment; Hermite samples avoid
 * reintegrating each trial. Endpoint rates belong to this segment.
 */
fn kerr_surface(
  path: KerrOrbit,
  step: KerrStep,
  h: f32,
  equator: bool,
  boundary_coordinate: f32
) -> KerrSurface {
  let start = path.state;
  let end = step.state;
  let t = crossing_fraction(
    select(start.radial.x - boundary_coordinate, start.direction.z, equator),
    select(end.radial.x - boundary_coordinate, end.direction.z, equator),
    select(step.first.radial.x, step.first.direction.z, equator),
    select(step.last.radial.x, step.last.direction.z, equator), h,
    select(step.quartic.x, 0, equator));
  var endpoint = kerr_interpolate(start, step, h, t);
  if (equator) { endpoint.direction.z = 0; }
  else { endpoint.radial.x = boundary_coordinate; }
  return KerrSurface(endpoint, t);
}

fn heat_direction_regular(a: vec3f, b: vec3f, first: vec3f, last: vec3f, h: f32, q: vec3f) -> bool {
  let middle = 0.5 * (a + b) + (h * (first - last) + q) / 6;
  return dot(a, b) > 0 && dot(a, middle) > 0 && dot(a, a + (h / 4) * first) > 0 && dot(a, b - (h / 4) * last) > 0;
}

struct HeatSurface {
  state: HeatState,
  fraction: f32,
}

/**
 * Bisect a bracketed equator or radial boundary using heated dense output.
 * Compare candidate fractions only after the multiple-crossing screen.
 */
fn heat_surface(
  state: HeatState,
  first: HeatState,
  step: HeatStep,
  h: f32,
  equator: bool,
  coordinate: f32
) -> HeatSurface {
  let start = state.position;
  let end = step.state.position;
  let t = crossing_fraction(
    select(start.x - coordinate, start.w, equator),
    select(end.x - coordinate, end.w, equator),
    select(first.position.x, first.position.w, equator),
    select(step.last.position.x, step.last.position.w, equator), h,
    select(step.quartic.position.x, step.quartic.position.w, equator));
  var endpoint = heat_interpolate(state, first, step, h, t);
  if (equator) { endpoint.position.w = 0; }
  else { endpoint.position.x = coordinate; }
  return HeatSurface(endpoint, t);
}
