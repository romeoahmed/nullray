fn has_volume() -> bool {
  return optical_frame.material.x > 0 || has_jet();
}

/** Union bound for positive-radius volume support. Caller has at least one source. */
fn volume_span() -> vec2f {
  let disk = optical_frame.space.zw;
  let jet = optical_frame.jet.xy;
  if (optical_frame.material.x == 0) { return jet; }
  if (!has_jet()) { return disk; }
  return vec2f(min(disk.x, jet.x), max(disk.y, jet.y));
}

/**
 * Approach one radial support interval. Taking only the union would let
 * a long jet hide both radial edges of a thin disk from the step controller.
 * The smaller gap in the reciprocal chart is conservative in either chart.
 */
fn approach_material(r: f32, span: vec2f, speed: f32, limit: f32) -> f32 {
  if (speed == 0) { return limit; }
  let nearest = clamp(r, span.x, span.y);
  let width = min(nearest, span.y - span.x);
  var gap = abs(r - nearest);
  if (r > 0 && r < nearest) { gap *= r / nearest; }
  return min(limit, max(0.0005 * width, gap) / speed);
}

/** Estimate disk support, edge and shear scales within the emitting annulus. */
fn disk_limit(r: f32, direction: vec3f, radial_speed: f32, direction_rate: vec3f,
  chart_rate: f32, time_speed: f32, limit: f32) -> f32 {
  var step_length = limit;
  let height = optical_frame.material.x;
  let extent = disk_extent();
  let z = abs(direction.z);
  let slope = abs(direction_rate.z);
  if (z > extent + height) {
    if (slope > 0) { return min(limit, (z - extent) / slope); }
    return limit;
  }

  let inner = optical_frame.space.z;
  let span = optical_frame.space.w - inner;
  let envelope = disk_envelope(r);
  let local = extent * envelope;
  let margin = 0.3 * height * max(0.15, envelope);
  if (z > local + margin) {
    // Approach the actual envelope e(x) before resolving its structure.
    // At the inner edge e′ diverges, but (e²)′ ≤ 27/4. Past the maximum
    // at x = 1/3, |e′| ≤ √(27/4). Include reciprocal-radius curvature.
    var gap = z - local;
    var rate = slope + 2.598076211353316 * extent * (radial_speed / span);
    if (r - inner < span / 3) {
      gap *= z + local;
      rate = 2 * z * slope + 6.75 * extent * extent * (radial_speed / span);
    }
    rate += gap * radial_speed / r;
    if (rate > 0) { return min(limit, gap / rate); }
    return limit;
  }

  // The column edge requires finer radial resolution near its photosphere.
  // Above three scale heights relax only the radial and angular caps, never
  // the vertical or advected texture scales. Keep thick columns well resolved.
  if (slope > 0) { step_length = min(step_length, margin / slope); }
  let vertical = (z / height) / max(0.15, envelope);
  let stretch = 1 + 2 * smoothstep(3.0, 5.0, vertical) / max(1.0, optical_frame.material.y);
  if (radial_speed > 0) {
    let width = min(r, span);
    let edge = min(r - inner, optical_frame.space.w - r);
    let radial_limit = min(0.025 * width, 0.0005 * width + 0.1 * edge);
    step_length = min(step_length, stretch * radial_limit / radial_speed);
  }
  let angular_speed = length(direction_rate);
  if (angular_speed > 0) { step_length = min(step_length, stretch * 0.04 / angular_speed); }
  if (optical_frame.appearance.z > 0) {
    let space = optical_space();
    let root = sqrt(r - space.y * space.y);
    let denominator = r * r + space.x * root;
    let omega = root / denominator;
    // A phase-independent bound for the RMS radial gradient across both
    // cohorts keeps the material grid stationary as the pattern advances.
    let shear = disk_log_shear(space, r, omega, optical_frame.appearance.x);
    let winding_squared = cloud_pitch * cloud_pitch * (inner / r);
    let gradient = sqrt(1.125 * winding_squared + 0.25 * shear * shear) / r;
    // Ingoing longitude and null time share a chart correction in φ − Ωw.
    let shift = disk_shift(r, space.x, root, denominator, optical_frame.horizons.x);
    // The slow pattern has shift ((r² + a²)Ω − 2a)/2 in the outgoing chart.
    let drift = max(abs(shift), 0.5 * abs(shift - space.x)) * chart_rate;
    let phase_speed = angular_speed + gradient * radial_speed + omega * time_speed + drift;
    let lattice_speed = length(vec2f(cloud_radial_scale * radial_speed / r, cloud_radius(inner, r) * phase_speed));
    // Schedule two midpoint cells against the estimated sheared base-lattice rate.
    if (lattice_speed > 0) { step_length = min(step_length, 0.25 / lattice_speed); }
  }
  return step_length;
}

/**
 * Limit a backward Mino interval by prescribed material and pattern scales.
 * Rates refer to physical radius, direction and null time in the active chart.
 * This sampling estimate is separate from geodesic error control and is not a pixel-beam bound.
 */
fn matter_limit(
  r: f32,
  direction: vec3f,
  radial_speed: f32,
  direction_rate: vec3f,
  time_speed: f32,
  chart: f32,
  h: f32
) -> f32 {
  var step_length = abs(h);
  var chart_rate = 0.0;
  if (chart < 0) {
    let delta = kerr_delta(r, false);
    if (delta > 0) { chart_rate = 2 * radial_speed / delta; }
  }
  if (optical_frame.material.x > 0) {
    if (r < optical_frame.space.z || r > optical_frame.space.w) {
      step_length = approach_material(r, optical_frame.space.zw, radial_speed, step_length);
    } else {
      step_length = disk_limit(r, direction, radial_speed, direction_rate, chart_rate, time_speed, step_length);
    }
  }
  if (has_jet()) {
    if (r < optical_frame.jet.x || r > optical_frame.jet.y) {
      step_length = approach_material(r, optical_frame.jet.xy, radial_speed, step_length);
    } else {
      step_length = jet_limit(r, direction, radial_speed, direction_rate, chart_rate, time_speed, step_length);
    }
  }
  return -step_length;
}

/**
 * Bound the full step, even when the step ends at an earlier event.
 * Its unnormalized direction u stays in the Bézier hull. The longest
 * control vector bounds |u|. Rotation about the axis preserves |u| and z.
 */
fn outside_material(path: KerrOrbit, trial: KerrStep, h: f32) -> bool {
  // Allow for f32 Bernstein conversion, Hermite evaluation and normalization.
  const margin = 0.000032;
  let p = path.state.direction;
  let q = trial.state.direction;
  let a = p + (h / 3) * trial.first.direction;
  let b = q - (h / 3) * trial.last.direction;
  let z = vec4f(p.z, a.z, b.z, q.z);
  let upper = sqrt(max(max(dot(p, p), dot(q, q)), max(dot(a, a), dot(b, b))));
  if (has_jet()) {
    // min(p·u) ≤ |p||u| ≤ upper |u|. Keep the whole segment if a jet
    // is possible, including when this projection gives no positive bound.
    let lower = min(min(dot(p, p), dot(p, q)), min(dot(p, a), dot(p, b)));
    let threshold = lower * optical_frame.sampling.y - margin * upper * upper;
    if (any(abs(z) * upper >= vec4f(threshold))) { return false; }
    if (optical_frame.material.x == 0) { return true; }

    // The jet may extend far beyond the disk. Bound the disk separately
    // in the active radial coordinate. Include the shift back from r − 1.
    let start = path.state.radial.x;
    let end = trial.state.radial.x;
    let r = vec4f(start, start + (h / 3) * trial.first.radial.x, end - (h / 3) * trial.last.radial.x, end);
    // The quartic can leave the cubic hull by at most |Q|/16.
    let pad = margin * max(abs(r), vec4f(path.center.x)) + abs(trial.quartic.x) / 16;
    let span = kerr_span(path, optical_frame.space.zw);
    if (all(r + pad < vec4f(span.x)) || all(r - pad > vec4f(span.y))) { return true; }
  }
  let width = vec4f(upper * (disk_extent() + margin));
  return all(z > width) || all(z < -width);
}

/**
 * March a turn-clipped geometric segment with two ordered midpoint cells per interval.
 * Preserve foreground light when leaving material. Stagnation or the 4096-interval
 * budget sets valid = false. Reuse the same dense polynomial as event location.
 */
fn transfer_segment(
  input: Transfer,
  path: KerrOrbit,
  trial: KerrStep,
  boundary: KerrSurface,
  h: f32,
  block: vec3i,
  screen: PolarizationScreen
) -> Transfer {
  if (!has_volume() || h == 0) { return input; }
  let end = boundary.state;
  let span = volume_span();
  let lo = min(path.state.radial.x, end.radial.x);
  let hi = max(path.state.radial.x, end.radial.x);
  let extent = kerr_span(path, span);
  // Geometry clips at radial turns, so a disjoint radial interval contains no material.
  if (hi < extent.x || lo > extent.y) { return input; }
  if (outside_material(path, trial, h)) { return input; }
  var result = input;
  let start_rate = trial.first;
  let end_rate = trial.last;
  // Use the cubic derivative hull plus |Q/h|/(3√3) rounded up
  // for the derivative of the quartic correction.
  // Renormalizing direction afterward makes its use here a local sampling estimate.
  let radial_bound = max(max(abs(start_rate.radial.x), abs(end_rate.radial.x)),
    abs(3 * (trial.state.radial.x - path.state.radial.x) / h - start_rate.radial.x - end_rate.radial.x))
    + 0.2 * abs(trial.quartic.x / h);
  let phase_bound = max(max(abs(start_rate.phase), abs(end_rate.phase)),
    abs(3 * trial.state.phase / h - start_rate.phase - end_rate.phase))
    + 0.2 * abs(trial.quartic.w / h);
  let direction_bound = vec3f(phase_bound, phase_bound, 0) + max(max(abs(start_rate.direction), abs(end_rate.direction)),
    abs(3 * (trial.state.direction - path.state.direction) / h - start_rate.direction - end_rate.direction));
  let time_bound = max(max(abs(start_rate.radial.z), abs(end_rate.radial.z)),
    abs(3 * (trial.state.radial.z - path.state.radial.z) / h - start_rate.radial.z - end_rate.radial.z))
    + 0.2 * abs(trial.quartic.z / h);
  let clock = emission_clock(path.delay);
  var fraction = 0.0;
  var state = path.state;
  for (var cell = 0u; cell < 4096u; cell++) {
    // A segment may enter material and then reach infinity. Stop sampling its empty tail.
    if (max(state.radial.x, end.radial.x) < extent.x
      || min(state.radial.x, end.radial.x) > extent.y) { return result; }
    var radius = state.radial.x + path.center.x;
    var speed = radial_bound;
    if (path.inverse) {
      if (radius == 0) { return result; }
      radius = 1 / radius;
      speed *= radius * radius;
    }
    let step = matter_limit(radius, state.direction, speed, direction_bound, time_bound, path.chart, h * (boundary.fraction - fraction));
    let next = min(boundary.fraction, fraction + abs(step / h));
    if (!(next > fraction)) { result.valid = false; return result; }
    for (var sample_index = 0u; sample_index < 2u; sample_index++) {
      var sample = path;
      let location = mix(fraction, next, (f32(sample_index) + 0.5) / 2);
      sample.state = kerr_interpolate(path.state, trial, h, location);
      var r = sample.state.radial.x + path.center.x;
      if (path.inverse) { if (r == 0) { continue; } r = 1 / r; }
      let support = material_support(path.space, r, sample.state.direction);
      if (!any(support)) { continue; }
      sample.state = kerr_oriented(sample.state);
      let geometry = kerr_geometry_from_direction(path.space, r, sample.state.direction, path.chart);
      let width = abs(h) * (next - fraction) / 2;
      result = transfer_cell(result, geometry, vec2f(sample.state.radial.z), clock, path.constants.xy,
        kerr_tangent(sample), support, width, block, screen);
      if (!result.valid) { return result; }
      if (result.transmission == 0) {
        result.stop = mix(fraction, next, (f32(sample_index) + 1) / 2);
        return result;
      }
    }
    if (next == boundary.fraction) { return result; }
    fraction = next;
    state = kerr_interpolate(path.state, trial, h, fraction);
  }
  result.valid = false;
  return result;
}
