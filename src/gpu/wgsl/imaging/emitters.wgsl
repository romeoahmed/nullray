/** Compact radial envelope, with unit maximum at one third of the emitting annulus. */
fn disk_envelope(r: f32) -> f32 {
  let x = (r - optical_frame.space.z) / (optical_frame.space.w - optical_frame.space.z);
  if (x <= 0 || x >= 1) { return 0; }
  return sqrt(6.75 * x) * (1 - x);
}

/** Maximum supported |cos θ| over the full annulus, including corrugation. */
fn disk_extent() -> f32 {
  return (4.5 + 2.4 * optical_frame.appearance.z) * optical_frame.material.x;
}

/**
 * Finite prescribed support for the corrugated Gaussian disk and displaced jet.
 * The disk cutoff truncates tails; this is not the full support of an infinite Gaussian.
 */
fn material_support(space: vec2f, r: f32, n: vec3f) -> vec2<bool> {
  let disk = optical_frame.material.x > 0 && r > optical_frame.space.z && r < optical_frame.space.w
    && abs(n.z) < disk_extent() * disk_envelope(r);
  var jet = false;
  if (has_jet() && r > optical_frame.jet.x && r < optical_frame.jet.y) {
    let height = r * abs(n.z);
    if (height > optical_frame.jet.x) {
      let width = 1.5 * jet_width(height);
      jet = (r * r + space.x * space.x) * dot(n.xy, n.xy) < width * width;
    }
  }
  return vec2<bool>(disk, jet);
}

/**
 * Compare the local luminance per affine length at the cell center.
 * Both sources see the same foreground, including the near half of this cell.
 */
fn peak_sample(input: Transfer, source: vec3f, emission: vec3f, depth: f32) -> vec4f {
  let brightness = input.transmission * exp(-0.5 * depth) * dot(emission, vec3f(0.2126, 0.7152, 0.0722));
  return select(input.frequency, vec4f(source, brightness), brightness > input.frequency.w);
}

/**
 * Evaluate the supported emitting media at the same event and advance the
 * ordered transfer. Constants are pointwise (E, L) in the heated medium.
 * Times hold the full chart epoch for emitters and local periodic time for χ.
 * Width is the positive Mino interval. Convert once to the affine width dl.
 */
fn transfer_cell(
  input: Transfer, g: KerrGeometry, times: vec2f, clock: vec4f, constants: vec2f,
  tangent: MaterialTangent, support: vec2<bool>, width: f32, block: vec3i, screen: PolarizationScreen
) -> Transfer {
  var result = input;
  let epoch_in_chart = times.x;
  let space = optical_space();
  let r = g.radius;
  let n = g.direction;
  let dl = width * g.sigma;
  // Crossing and domain maps still need extinction to locate an opaque endpoint.
  let radiating = readout_mode != scalar_map || optical_frame.sampling.w == 1;
  let light = select(0.0, source_light(block), radiating);
  var emission = vec3f(0);
  var q = vec3f(0);
  var u = vec3f(0);
  var absorption = 0.0;
  if (support.x) {
    if (!(r > space.y * space.y)) { result.valid = false; return result; }
    let root = sqrt(r - space.y * space.y);
    let side = select(block.z, 1, block.x == 4);
    let orbit = disk_orbit(g, root, optical_frame.horizons.x, side);
    let omega = orbit.omega;
    let emitter = orbit.velocity;
    if (emitter.x == 0) { result.valid = false; return result; }
    let frequency = disk_frequency(g, orbit, constants);
    if (!(frequency > 0)) { result.valid = false; return result; }
    let envelope = disk_envelope(r);
    let thickness = optical_frame.material.x * envelope;
    let nominal_height = n.z / thickness;
    var cloud: DiskCloud;
    let cylindrical = dot(n.xy, n.xy);
    if (optical_frame.appearance.z > 0 && cylindrical > 0) {
      let event = ingoing_event(space, g, epoch_in_chart);
      let azimuth = event.direction.xy * inverseSqrt(cylindrical);
      let radial_span = width * tangent.chart.x;
      var phase_span = width * disk_drift(g, constants, cylindrical, orbit.shift, tangent.chart.z);
      var time_span = width * tangent.chart.z;
      if (g.chart < 0) {
        let delta = kerr_delta(r, false);
        if (!(delta > 0)) { result.valid = false; return result; }
        phase_span -= 2 * orbit.shift / delta * radial_span;
        time_span += 2 * (r * r + space.x * space.x) / delta * radial_span;
      }
      let x = (r - optical_frame.space.z) / (optical_frame.space.w - optical_frame.space.z);
      let envelope_gradient = (0.5 / x - 1 / (1 - x)) / (optical_frame.space.w - optical_frame.space.z);
      let height_span = width * tangent.chart.y / thickness - nominal_height * envelope_gradient * radial_span;
      // Very thick columns can reach the axis, where longitude is undefined.
      let strength = optical_frame.appearance.z * smoothstep(0.0, 0.25, cylindrical);
      cloud = disk_cloud(space, optical_frame.space.z, r, azimuth, nominal_height, event.time, omega, strength,
        vec3f(optical_frame.appearance.x, clock.xy),
        vec4f(radial_span, phase_span, height_span, time_span), disk_pixel(r));
    }
    let density = exp(cloud.log_density);
    let corrugation = 1 + 0.4 * cloud.corrugation;
    let height = (nominal_height - 0.6 * cloud.corrugation) / corrugation;
    let column = envelope * optical_frame.space.z / r;
    let edges = column * column * optical_frame.material.w;
    let vertical = exp(-0.5 * height * height);
    let alpha = optical_frame.material.y * vertical * density * edges
      / (2.506628274631 * thickness * corrugation * r);
    let speed = disk_speed(g, tangent, orbit, frequency);
    if (!(speed >= 0)) { result.valid = false; return result; }
    absorption = alpha * speed;
    // An unilluminated exterior still attenuates light from behind the disk.
    if (light > 0) {
      // Prescribed T⁴ falls from the local midplane into the cooler skin.
      let heating = 1 - 0.5 * optical_frame.appearance.z * (1 - vertical);
      // Weight the shared density and temperature field by opacity: 2.4 × 0.4 V.
      let temperature = optical_frame.appearance.y * disk_temperature(r)
        * exp(cloud.log_temperature + 0.96 * cloud.variance) * pow(light * heating, 0.25);
      let spectrum = cloud_spectrum(temperature, frequency, cloud.variance);
      if (spectrum.a == 0) { result.valid = false; return result; }
      let angular = disk_response(g, tangent.affine, emitter, frequency, screen);
      if (angular.x == 0) { result.valid = false; return result; }
      let thermal = absorption * spectrum.rgb;
      emission = thermal * angular.x;
      q = thermal * angular.y;
      u = thermal * angular.z;
      if (readout_mode != color_path) {
        result.frequency = peak_sample(result, vec3f(frequency, r, 3), emission, absorption * dl);
      }
    }
  }
  if (support.y && light > 0) {
    let delta = kerr_delta(r, false);
    if (!(delta > 0)) { result.valid = false; return result; }
    let height = abs(g.position.z);
    let width = jet_width(height);
    let transverse = length(g.position.xy) / width;
    let beta = jet_speed(transverse).x;
    let density = jet_density(g, epoch_in_chart, height, width, beta, clock.zw);
    if (density > 0) {
      let side = select(block.z, 1, block.x == 4);
      let cutoff = plasma_cutoff(g, times.y);
      let frequency = jet_frequency(g, delta, side, constants, tangent, jet_expansion(height), beta, cutoff);
      if (!(frequency > 0)) { result.valid = false; return result; }
      let jet_emission = light * jet_emissivity(optical_frame.jet_spectrum, frequency, density, width, cutoff, has_plasma());
      emission += jet_emission;
      if (readout_mode != color_path) {
        result.frequency = peak_sample(result, vec3f(frequency, r, 4), jet_emission, absorption * dl);
      }
    }
  }
  return propagate(result, emission, q, u, absorption, dl);
}
