fn optical_space() -> vec2f {
  if (schwarzschild_mode) { return vec2f(0); }
  return optical_frame.space.xy;
}

fn kerr_roots() -> KerrRoots {
  if (schwarzschild_mode) { return KerrRoots(1, 0, 0, 2, SINGLE_HORIZON); }
  let h = optical_frame.horizons;
  return KerrRoots(h.x, optical_frame.discriminant_tail, h.y, h.z, h.w);
}

/**
 * Move only the origins of the source clocks after a large chart jump.
 * Keep the local integration time small. The advected jet texture and its
 * rotating cross section repeat at different periods in the same parameter.
 */
fn emission_clock(delay: f32) -> vec4f {
  var clock = optical_frame.times[time_index].clock;
  if (extremal_mode && delay != 0) {
    let shift = vec2f(delay, 0);
    let lattice = f32(textureDimensions(structure_field).z);
    let cohorts = shell_product(shift, optical_frame.source_rates.xy);
    let count = round(cohorts.x);
    // Round before adding the fractional origin. Reassociation with the
    // unreduced clock loses the low term even for a few thousand cohorts.
    clock.x += shell_round(cohorts.x - count) + cohorts.y;
    clock.y += shell_round(count % (4 * lattice));
    if (has_jet()) {
      let flow = shell_product(shift, optical_frame.source_rates.zw);
      clock.z += shell_angle(flow);
      clock.w += shell_round(flow.x % (2 * lattice)) + flow.y;
    }
  }
  return clock;
}

fn heating_phase() -> f32 {
  return optical_frame.times[time_index].medium.z;
}

// Color pipelines specialize each source as absent (0) or present (1).
// One scalar-map pipeline and the inspector read both switches from the frame.
const color_path = 0u;
const scalar_map = 1u;
override readout_mode: u32 = 2u; // Inspection records the selected emitter in every view.
override jet_mode: u32 = 2u;

fn has_jet() -> bool {
  return jet_mode == 1u || (jet_mode == 2u && optical_frame.jet_spectrum.w > 0);
}

fn disk_surface_enabled() -> bool {
  return optical_frame.sampling.w < 4 && optical_frame.material.x == 0;
}

fn has_plasma() -> bool {
  return plasma_enabled(optical_frame.plasma.x);
}

/** Detector-normalized plasma cutoff; the separable radial profile is regular away from Σ=0. */
fn plasma_cutoff(g: KerrGeometry, time: f32) -> f32 {
  let r2 = g.radius * g.radius;
  if (!has_plasma() || optical_frame.heating.z == 0 || g.radius <= optical_frame.heating.x || g.radius >= optical_frame.heating.y) {
    return optical_frame.plasma.x * (r2 / (r2 + optical_frame.plasma.y)) / g.sigma;
  }
  let force = heat_force(optical_space(), optical_frame.plasma.xy, optical_frame.heating,
    g.chart, g.radius, g.direction, time);
  return force.value / g.sigma;
}

/**
 * E − ΩL for a circular frame. Near r = 1 use P = (r² + a²)E − aL
 * and the known small shift (r² + a²)Ω − a. Round the constant part
 * before adding the radial offset to keep its cancellation independent.
 */
fn rotating_energy(g: KerrGeometry, constants: vec2f, omega: f32, shift: f32) -> f32 {
  let e = constants.x;
  let l = constants.y;
  let r = g.radius;
  if (r <= 0.75 || r >= 2) { return e - omega * l; }
  let a = g.spin;
  let center = shell_round(e + a * (a * e - l));
  let p = center + e * (r - 1) * (r + 1);
  return (p - shift * l) / (r * r + a * a);
}

fn disk_frequency(g: KerrGeometry, orbit: DiskOrbit, constants: vec2f) -> f32 {
  return orbit.velocity.x * rotating_energy(g, constants, orbit.omega, orbit.shift);
}

/**
 * ψ′ − Ω w′ in the active chart. Eliminate the common pole analytically
 * before subtracting two large rates. The caller supplies sin²θ > 0.
 */
fn disk_drift(g: KerrGeometry, constants: vec2f, cylindrical: f32, shift: f32, clock: f32) -> f32 {
  let equator = g.radius * g.radius + g.spin * g.spin;
  let angular = constants.y / cylindrical - g.spin * constants.x;
  return (g.sigma / equator) * angular - shift * (clock / equator);
}

/**
 * Orthonormal meridional components and pφ/sin θ. The angular projections
 * stay regular on the axis. In the emitting region the integration
 * parameter is Mino time, so dr/dλ = r′/Σ.
 */
fn spatial_components(g: KerrGeometry, delta: f32, tangent: MaterialTangent) -> vec3f {
  let inverse = inverseSqrt(g.sigma);
  return vec3f(
    (tangent.chart.x * inverse) * inverseSqrt(delta),
    dot(tangent.angular, g.azimuthal) * inverse,
    -dot(tangent.angular, g.polar),
  );
}

/**
 * Near plasma cutoff ε²−χ loses the entire signal. Project p−εu in the
 * circular emitter's rest space. Only the azimuthal component changes,
 * with gφφ + uφ² = Δ sin²θ (uᵀ)². Negative denotes an invalid disk frame.
 */
fn disk_speed(g: KerrGeometry, tangent: MaterialTangent, orbit: DiskOrbit, frequency: f32) -> f32 {
  if (!has_plasma()) { return frequency; }
  let delta = kerr_delta(g.radius, false);
  if (!(delta > 0)) { return -1; }
  let spatial = spatial_components(g, delta, tangent);
  let axial = spatial.z - frequency * orbit.axial;
  return length(vec3f(spatial.xy, axial / (sqrt(delta) * orbit.velocity.x)));
}

/**
 * Evaluate a shifted thermal source in color or narrowband brightness units.
 * Plasma mode returns Planck-corrected Rayleigh–Jeans temperature / 6500 K;
 * the detector refractive factor is applied later. Input temperature already includes redshift.
 */
fn source_spectrum(temperature: f32) -> vec4f {
  if (!has_plasma()) { return blackbody_radiance(temperature); }
  if (!(temperature >= 0 && temperature <= 3.4e38)) { return vec4f(0); }
  let quantum_temperature = optical_frame.plasma.z;
  if (temperature == 0 || temperature < quantum_temperature / 80) { return vec4f(0, 0, 0, 1); }
  let x = quantum_temperature / temperature;
  var correction = 1 - x / 2 + x * x / 12;
  if (x > 0.01) { correction = x / (exp(x) - 1); }
  return vec4f(vec3f(temperature * correction / 6500), 1);
}

/**
 * Unbent radial-distance estimate for one live pixel. It filters material
 * frequencies only, with no change to ray events or the sampled source.
 */
fn disk_pixel(r: f32) -> f32 {
  if (readout_mode != color_path || optical_frame.work.w == 0) { return 0; }
  return min(1.0, optical_frame.work.w * abs(optical_frame.position.w - r) / r);
}

/** Two-point Gaussian quadrature over the unresolved logarithmic temperature. */
fn cloud_spectrum(temperature: f32, frequency: f32, variance: f32) -> vec4f {
  if (variance == 0) { return source_spectrum(observed_temperature(temperature, frequency)); }
  let ratio = exp(sqrt(0.4736 * variance)); // 0.4² + 0.56²
  let low = source_spectrum(observed_temperature(temperature / ratio, frequency));
  let high = source_spectrum(observed_temperature(temperature * ratio, frequency));
  return vec4f(0.5 * (low.rgb + high.rgb), low.a * high.a);
}

/**
 * Append an accepted state while inspection storage has capacity.
 * A full buffer stops recording only; tracing retains its independent work budget.
 */
fn record_ray(path: KerrOrbit, block: vec3i) {
  let count = inspected_ray.summary.x;
  if (u32(count) >= arrayLength(&inspected_ray.points)) { return; }
  let n = normalize(path.state.direction);
  let sine = length(n.xy);
  var polar = 0.0;
  if (sine > 0) {
    polar = dot(path.state.angular.xy, vec2f(-n.y, n.x)) / sine;
  }
  // Store all of n. Near either pole n.z rounds to ±1 long before n.xy vanishes.
  var mode = 1;
  if (path.inverse) { mode = 2; }
  else if (in_throat(path)) {
    mode = select(5, 6, path.state.radial.y == 0);
    inspected_ray.throat = vec4f(path.throat.gap, path.center.y, path.throat.shift);
  }
  else if (path.center.x != 0) { mode = 3; }
  else if (path.bifurcation.z != 0) { mode = 4; }
  // The polar momentum is invariant under a common axial rotation
  // of n and J. Only the displayed direction needs the inverse shift.
  var direction = n;
  var chart = path.chart;
  var remainder = path.state.radial.w;
  if (in_inner_patch(path)) {
    let shift = inner_shift(path, true);
    if (shift.z == 0) { return; }
    direction = kerr_rotate(n, shift.x);
    chart = shift.z;
    remainder += shift.y;
  }
  inspected_ray.points[count] = RayPathPoint(
    vec4f(path.state.radial.x, direction),
    vec4i(block, i32(chart) * mode),
    vec4f(path.constants.xy, polar, path.state.radial.z),
    vec3f(path.delay, path.state.coordinate_tail, remainder));
  inspected_ray.summary.x = count + 1;
}

/** Milne intensity and polarized intensity, normalized to preserve hemispheric thermal flux. */
fn disk_atmosphere(mu: f32) -> vec2f {
  let count = arrayLength(&atmosphere_table);
  let coordinate = clamp(mu, 0.0, 1.0) * f32(count - 1u);
  let lower = min(u32(coordinate), count - 2u);
  return mix(atmosphere_table[lower].xy, atmosphere_table[lower + 1u].xy, coordinate - f32(lower));
}

/** N circular temperatures followed by N streamline records of four scalars. */
fn disk_profile_size() -> u32 {
  return arrayLength(&disk_profile) / 5u;
}

/** Sample the prepared disk temperature profile in logarithmic radius; the table has at least two entries. */
fn disk_temperature(r: f32) -> f32 {
  let count = disk_profile_size();
  // Invert the squared log-radius grid used by the circular flux quadrature.
  let coordinate = sqrt(clamp(log(r / optical_frame.disk.y) / log(optical_frame.space.w / optical_frame.disk.y), 0.0, 1.0)) * f32(count - 1u);
  let lower = min(u32(coordinate), count - 2u);
  return mix(disk_profile[lower], disk_profile[lower + 1u], coordinate - f32(lower));
}
