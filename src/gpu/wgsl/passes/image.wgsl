/** Use one host-prepared event for the detector, ray inspector and beam footprint. */
fn detector_geometry() -> KerrGeometry {
  return KerrGeometry(
    optical_frame.position.xyz, optical_frame.direction.xyz,
    optical_frame.polar.xyz, optical_frame.azimuthal.xyz,
    optical_frame.position.w, optical_space().x,
    optical_frame.polar.w, optical_frame.azimuthal.w, optical_frame.direction.w,
  );
}

struct DetectorRay {
  orbit: KerrOrbit,
  momentum: vec4f,
}

/** One validated, phase-dependent dispersion relation for every detector direction. */
fn detector_ray(g: KerrGeometry, local: vec3f) -> DetectorRay {
  let momentum = vec4f(1, -sqrt(optical_frame.dispersion.x) * local);
  let motion = kerr_motion_data(g, optical_frame.launch * momentum, 0);
  var initial = kerr_initial(g, optical_space().y, motion);
  initial.plasma = vec2f(optical_frame.dispersion.y, optical_frame.plasma.y);
  initial.carter_tail = shell_launch(initial);
  // Null time starts at zero. Only material phases depend on the absolute epoch.
  return DetectorRay(initial, optical_frame.observer * momentum);
}

/** Surface frequency is local and independent of any supported spectral table. */
struct DiskSurface {
  geometry: KerrGeometry,
  velocity: vec4f,
  photon: vec4f,
  omega: f32,
  frequency: f32,
}

fn disk_surface(ray: RayResult) -> DiskSurface {
  if (ray.kind != 2u) { return DiskSurface(); }
  var r = ray.path.state.radial.x + ray.path.center.x;
  if (ray.path.inverse) {
    if (r == 0) { return DiskSurface(); }
    r = 1 / r;
  }
  let q = ray.path.space.y;
  if (!(r > q * q)) { return DiskSurface(); }
  let root = sqrt(r - q * q);
  let g = kerr_geometry_from_direction(ray.path.space, r, ray.path.state.direction, ray.path.chart);
  let side = select(ray.block.z, 1, ray.block.x == 4);
  let orbit = disk_orbit(g, root, optical_frame.horizons.x, side);
  let frequency = disk_frequency(g, orbit, ray.path.constants.xy);
  if (!(frequency > 0)) { return DiskSurface(); }
  let tangent = kerr_tangent(ray.path);
  if (!(disk_speed(g, tangent, orbit, frequency) > 0)) { return DiskSurface(); }
  return DiskSurface(g, orbit.velocity, tangent.affine, orbit.omega, frequency);
}

/** Point sample (emitted frequency, radius, source). A zero source means no measurement. */
fn frequency_sample(ray: RayResult, surface: DiskSurface) -> vec3f {
  if (ray.kind == 0u || optical_frame.sampling.w == 4) { return vec3f(0); }
  if (ray.transfer.frequency.z > 0) { return ray.transfer.frequency.xyz; }
  if (source_light(ray.block) == 0) { return vec3f(0); }
  if (surface.frequency > 0) { return vec3f(surface.frequency, surface.geometry.radius, 2); }
  if (ray.kind == 1u && optical_frame.appearance.w > 0) {
    let energy = f32(ray.block.z) * ray.path.constants.x;
    if (energy > 0) { return vec3f(energy, 0, 1); }
  }
  return vec3f(0);
}

/** Fixed ±2-stop scale, red below unit frequency, blue above. Gray has no emitter. */
fn frequency_color(energy: f32) -> vec3f {
  if (!(energy > 0)) { return vec3f(0.045); }
  let shift = clamp(-0.5 * log2(energy), -1.0, 1.0);
  let extreme = select(vec3f(1.0, 0.08, 0.025), vec3f(0.035, 0.32, 1.0), shift > 0);
  return mix(vec3f(0.08, 0.6, 0.25), extreme, abs(shift));
}

// Fixed linear sRGB keys match the legends. Source exclusion gives no
// terminal count. Keep these directions distinct from zero crossings.
const crossing_colors = array<vec3f, 6>(
  vec3f(0.008, 0.014, 0.032), vec3f(0.025, 0.095, 0.31),
  vec3f(0.015, 0.24, 0.40), vec3f(0.035, 0.47, 0.32),
  vec3f(0.48, 0.72, 0.11), vec3f(1.0, 0.88, 0.29),
);

fn domain_color(ray: RayResult) -> vec3f {
  if (ray.kind == 3u) { return vec3f(0.015); }
  if (ray.kind == 4u) { return vec3f(0.27, 0.32, 0.4); }
  if (ray.kind == 5u) { return vec3f(0.95, 0.28, 0.035); }
  if (ray.end_sign < 0) { return vec3f(0.15, 0.045, 0.8); }
  let primary = ray.block.y == 0 && ray.block.z == 1;
  let domain = select(vec3f(0.45, 0.9, 0.08), vec3f(0.03, 0.52, 1.0), primary);
  return domain * select(0.35, 1.0, ray.kind == 2u);
}

@compute @workgroup_size(8, 8)
fn render_image(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(stokes_image);
  if (any(id.xy >= size)) { return; }
  let pixel = vec2i(id.xy);
  textureStore(arrival_image, pixel, vec4f(0));
  textureStore(transmission_image, pixel, vec4f(0));
  let local = normalize(detector_vector(detector_coordinate(id.xy)));
  let g = detector_geometry();
  let launch = detector_ray(g, local);
  let initial = launch.orbit;
  var screen: PolarizationScreen;
  if (!capture_only && readout_mode == color_path && !has_plasma() && optical_frame.sampling.w == 0) {
    let screen_up = normalize(optical_frame.up.xyz - local * dot(optical_frame.up.xyz, local));
    let screen_right = cross(local, screen_up);
    let up = optical_frame.observer * vec4f(0, screen_up);
    let right = optical_frame.observer * vec4f(0, screen_right);
    screen = detector_screen(g, initial, launch.momentum, up, right);
  }
  let ray = trace_ray(initial, false, screen);
  textureStore(domain_image, pixel, vec4i(i32(ray.kind), ray.block.y, ray.block.z, i32(ray.end_sign)));
  if (capture_only) {
    let mask = vec4f(vec3f(f32(ray.kind == 1u)), f32(ray.kind == 1u || ray.kind == 6u));
    store_stokes(pixel, mask, vec3f(0), vec3f(0));
    return;
  }
  // Scalar maps use no polarization basis. A volume frequency still
  // depends on the spectrum through the ranking of local contributions.
  let view = optical_frame.sampling.w;
  if (readout_mode == scalar_map) {
    var map_rgb = vec3f(0);
    if (view == 1) { map_rgb = frequency_color(frequency_sample(ray, disk_surface(ray)).x); }
    if (view == 2) {
      map_rgb = select(crossing_colors[min(5u, ray.order.crossings)], vec3f(0.15), ray.kind == 4u);
    }
    if (view == 3) { map_rgb = domain_color(ray); }
    store_stokes(pixel, vec4f(map_rgb, f32(ray.kind != 0u)), vec3f(0), vec3f(0));
    return;
  }
  var color = vec4f(0);
  var stokes_q = vec3f(0);
  var stokes_u = vec3f(0);
  let surface = disk_surface(ray);
  if (ray.kind == 3u || ray.kind == 4u || ray.kind == 5u) { color.a = 1; }
  if (ray.kind == 1u) {
    let energy = f32(ray.block.z) * ray.path.constants.x;
    if (energy > 0) {
      let direction = ray.end_sign * normalize(ray.path.state.direction);
      textureStore(arrival_image, pixel, vec4f(direction, energy));
      let transmission = ray.transfer.transmission * source_light(ray.block);
      // For a spherical sky use continuous half-turns. The crossing count
      // alone jumps where a smooth branch reaches the equator at infinity.
      let order = select(f32(ray.order.crossings), ray.order.sweep / 3.141592653589793, ray.path.space.x == 0);
      textureStore(transmission_image, pixel, vec4f(transmission, order, 0, 0));
      let illuminated = transmission > 0 && optical_frame.appearance.w > 0 && optical_frame.sampling.w == 0;
      color.a = 1;
      // Vacuum background filtering uses the completed neighboring rays in the celestial pass.
      if (illuminated && has_plasma()) {
        let coefficients = textureSampleLevel(sky_spectra, sky_sampler, direction, 0).rgb / 1024;
        let temperatures = vec3f(4500, 6500, 12000);
        for (var population = 0u; population < 3u; population++) {
          let spectrum = source_spectrum(observed_temperature(temperatures[population], energy));
          color = vec4f(color.rgb + optical_frame.appearance.w * source_light(ray.block) * coefficients[population] * spectrum.rgb, color.a * spectrum.a);
        }
      }
    }
  }
  if (surface.frequency > 0) {
    let r = surface.geometry.radius;
    let frequency = surface.frequency;
    let emitter_g = surface.geometry;
    let emitter = surface.velocity;
    let omega = surface.omega;
    var cloud: DiskCloud;
    if (optical_frame.appearance.z > 0) {
      let event = ingoing_event(ray.path.space, emitter_g, ray.path.state.radial.z);
      cloud = disk_cloud(ray.path.space, optical_frame.space.z, r, event.direction.xy, 0, event.time,
        omega, optical_frame.appearance.z, vec3f(optical_frame.appearance.x, emission_clock(ray.path.delay).xy), vec3f(0));
    }
    let temperature = optical_frame.appearance.y * disk_temperature(r)
      * exp(cloud.log_temperature) * pow(source_light(ray.block), 0.25);
    let spectrum = source_spectrum(observed_temperature(temperature, frequency));
    let angular = disk_response(emitter_g, surface.photon, emitter, frequency, screen);
    color = vec4f(spectrum.rgb * angular.x, spectrum.a * f32(angular.x > 0));
    stokes_q = spectrum.rgb * angular.y;
    stokes_u = spectrum.rgb * angular.z;
  }
  if (color.a > 0) {
    color = vec4f(ray.transfer.intensity + ray.transfer.transmission * color.rgb, color.a);
    stokes_q = ray.transfer.q + ray.transfer.transmission * stokes_q;
    stokes_u = ray.transfer.u + ray.transfer.transmission * stokes_u;
  }
  if (has_plasma()) { color = vec4f(color.rgb * optical_frame.dispersion.x, color.a); }
  store_stokes(pixel, color, stokes_q, stokes_u);
}

/**
 * Project the source-free arc from a finite interior radius to the r = 0 limit.
 * Only the inspector requests these samples. Subtract the angle still to travel
 * from the whole sweep and follow the great circle in the backward direction.
 */
fn project_capture_arc(path: KerrOrbit) {
  var radius = path.state.radial.x + path.center.x;
  if (path.inverse) { radius = 1 / radius; }
  // An exact radial endpoint can already be present in the recorded states.
  if (!(radius > 0 && radius < 2)) { return; }
  let angular = length(path.state.angular);
  let n = normalize(path.state.direction);
  var tangent = vec3f(0);
  var total = 0.0;
  if (angular > 0) {
    tangent = cross(path.state.angular / angular, n);
    total = schwarzschild_sweep(radius, angular, path.constants.x, path.plasma);
    if (!(total >= 0)) { return; }
  }
  // Cluster samples near the horizon and the square-root endpoint. Fill
  // slot zero last so an incomplete projection is never presented.
  const last = capture_arc_points - 1;
  for (var i = last; i >= 0; i--) {
    let t = f32(i) / f32(last);
    let u = (1 - t) * (1 - t);
    let x = u / (u + t * t);
    let r = radius * x * x;
    var angle = total;
    if (angular > 0 && r > 0) {
      let remaining = schwarzschild_sweep(r, angular, path.constants.x, path.plasma);
      if (!(remaining >= 0)) { return; }
      angle -= remaining;
    }
    let direction = n * cos(angle) - tangent * sin(angle);
    inspected_ray.arc[i] = vec2f(r, atan2(length(direction.xy), direction.z));
  }
}

/** Inspect an unjittered detector direction using the image integrator and source ordering. */
@compute @workgroup_size(1)
fn inspect_ray() {
  inspected_ray.summary = vec4i(0);
  inspected_ray.arc[0] = vec2f(0);
  let local = normalize(detector_vector(optical_frame.offsets[0].xy));
  let g = detector_geometry();
  let launch = detector_ray(g, local);
  let initial = launch.orbit;
  let ray = trace_ray(initial, true, PolarizationScreen());
  inspected_ray.measurement = vec4f(frequency_sample(ray, disk_surface(ray)), ray.transfer.transmission);
  inspected_ray.summary.y = i32(ray.kind);
  inspected_ray.summary.z = i32(ray.end_sign);
  inspected_ray.summary.w = i32(ray.order.crossings);
  if (ray.kind == 3u && all(ray.path.space == vec2f(0))) {
    project_capture_arc(ray.path);
  }
}
