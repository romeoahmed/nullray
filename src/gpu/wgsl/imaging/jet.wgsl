/** Prescribed width in M: inner |z|^0.6 collimation approaches conical growth outside. */
fn jet_width(height: f32) -> f32 {
  let relative = height / optical_frame.jet.y;
  return optical_frame.jet.z
    * pow(relative, 0.6) * pow((1 + 16 * relative * relative) / 17, 0.2);
}

/** Logarithmic width slope d(log w)/d(log |z|), used by the same material streamline. */
fn jet_expansion(height: f32) -> f32 {
  let transition = 16 * height * height / (optical_frame.jet.y * optical_frame.jet.y);
  return 0.6 + 0.4 * transition / (1 + transition);
}

/** Speed β and −d log β / dρ, with ρ measured in local jet widths. */
fn jet_speed(transverse: f32) -> vec2f {
  let core = exp(-4 * transverse * transverse);
  let factor = 0.65 + 0.35 * core;
  return vec2f(optical_frame.jet.w * factor, 2.8 * transverse * core / factor);
}

/**
 * Local frequency in an outflow moving at beta relative to the circular ZAMO.
 * The poloidal tangent keeps cylindrical radius / width fixed as |z| grows.
 * In the orthonormal (r, θ) plane its direction is (dr, √Δ dθ) up to scale.
 * Equivalently, differentiate (√(r²+a²)sin θ, r cos θ) along the streamline.
 * All inputs are pointwise, including E and L in the heated medium.
 */
fn jet_frequency(
  g: KerrGeometry, delta: f32, side: i32, constants: vec2f, tangent: MaterialTangent,
  slope: f32, beta: f32, cutoff: f32
) -> f32 {
  let r = g.radius;
  let a = g.spin;
  let c = g.direction.z;
  let s2 = dot(g.direction.xy, g.direction.xy);
  let equator = r * r + a * a;
  let azimuth_norm = equator + a * a * g.factor * s2;
  if (!(azimuth_norm > 0)) { return 0; }
  let omega = a * g.factor / azimuth_norm;
  // For a locally nonrotating observer (r² + a²) Ω − a = −a Δ / (gφφ/sin²θ).
  let energy = f32(side) * sqrt(azimuth_norm / delta)
    * rotating_energy(g, constants, omega, -a * delta / azimuth_norm);
  if (!(energy > 0)) { return 0; }
  let sine = sqrt(s2);
  let flow = normalize(vec2f(equator * (c * c + slope * s2),
    sqrt(delta) * c * sine * (slope * equator - r * r) / r));
  let components = spatial_components(g, delta, tangent);
  let meridian = components.xy;
  let along = dot(flow, meridian);
  let lorentz = inverseSqrt((1 - beta) * (1 + beta));
  if (!has_plasma() && along <= 0.5 * energy) { return lorentz * (energy - beta * along); }
  let angular = components.z;
  let across = dot(vec2f(-flow.y, flow.x), meridian);
  let transverse_mass = cutoff + across * across + angular * angular / azimuth_norm;
  var parallel = along - beta * energy;
  if (along > 0.5 * energy) {
    // Rationalize energy − p_parallel for an approaching relativistic core.
    let gap = transverse_mass / (energy + along);
    let residual = (1 - beta) * energy;
    if (!has_plasma()) { return lorentz * (residual + beta * gap); }
    parallel = residual - gap;
  }
  // At comoving cutoff p′ can vanish inside a cell. Recover the positive
  // energy on the local mass shell without subtracting nearly equal squares.
  let boosted = lorentz * parallel;
  return sqrt(transverse_mass + boosted * boosted);
}

/**
 * Advected structure on the ingoing oblate cross section, in local widths.
 * Two-dimensional material coordinates stay continuous through the jet axis.
 */
fn jet_density(g: KerrGeometry, epoch: f32, height: f32, width: f32, beta: f32, clock: vec2f) -> f32 {
  let base = optical_frame.jet.x;
  let event = ingoing_event(optical_space(), g, epoch);
  // At large |z| the ingoing time tends to t + |z|. Recover the
  // prescribed outflow speed there without a singular horizon clock.
  let flow_phase = (event.time - (height - base) * (1 + 1 / beta)) / (4 * base);
  let winding = principal_angle(clock.x + flow_phase + 1.5 * log(height / base));
  let knots_phase = clock.y + flow_phase;
  let rotation = vec2f(cos(winding), sin(winding));
  let bend = 0.13 * (1 - base / height) * rotation;
  let point = sqrt(g.radius * g.radius + g.spin * g.spin) / width * event.direction.xy;
  let shell_radius = length(point - bend);
  let core = 0.23 * exp(-10 * shell_radius * shell_radius);
  let sheath = exp(-18 * (shell_radius - 0.68) * (shell_radius - 0.68));
  let rotating = vec2f(dot(point, rotation), dot(point, vec2f(-rotation.y, rotation.x)));
  let filaments = field_noise(vec3f((3 / 0.68) * rotating, 1.5 * knots_phase));
  let compression = field_pair(vec3f(1.5 * rotating, 5 * knots_phase - 0.45 * shell_radius)).y;
  let knots = exp(1.8 * filaments + 1.2 * compression
    + 0.65 * field_noise(vec3f((10 / 0.68) * point, 5 * knots_phase)));
  let outer = optical_frame.jet.y;
  let taper = smoothstep(base, 1.8 * base, height) * (1 - smoothstep(0.55 * outer, outer, g.radius));
  let boundary = 1 - smoothstep(1.05, 1.35, shell_radius);
  let dilution = jet_width(base) / width;
  return dilution * dilution * (core + sheath) * knots * taper * boundary;
}

/**
 * Estimate local changes of the advected noise coordinates. The shear is
 * |d log β| from the same transverse speed law as the emissivity. Resolve
 * about one lattice spacing per interval, with two ordered midpoint cells.
 */
fn jet_limit(r: f32, direction: vec3f, radial_speed: f32, direction_rate: vec3f,
  chart_rate: f32, time_speed: f32, limit: f32) -> f32 {
  let base = optical_frame.jet.x;
  let outer = optical_frame.jet.y;
  let height = r * abs(direction.z);
  var step_length = limit;
  if (height > base) {
    let width = jet_width(height);
    let equator = r * r + optical_space().x * optical_space().x;
    let scale = sqrt(equator) / width;
    let transverse = scale * length(direction.xy);
    // The advected pattern uses ingoing longitude and null time.
    let rotation = abs(optical_space().x) * chart_rate;
    let height_rate = radial_speed * abs(direction.z) + r * abs(direction_rate.z);
    if (transverse > 1.5) {
      let speed = scale * length(direction_rate) + transverse * (radial_speed / r + height_rate / height);
      if (speed > 0) { step_length = min(step_length, max(transverse - 1.5, 0.08) / speed); }
    } else {
      let slope = jet_expansion(height);
      let speed = scale * length(direction_rate.xy) + transverse * rotation
        + transverse * (abs(r * r / equator - slope) * radial_speed / r + slope * abs(direction_rate.z / direction.z));
      let flow = jet_speed(transverse);
      let shear = flow.y * speed;
      let phase = (time_speed + equator * chart_rate + height_rate
        + (height_rate + (height - base) * shear) / flow.x) / (4 * base);
      let winding = phase + 1.5 * height_rate / height;
      let rotating = speed + transverse * winding;
      let shell = rotating + 0.13 * base * height_rate / (height * height);
      let compression = 1.5 * rotating + 5 * phase + 0.45 * shell;
      let knot_speed = max(compression, max((10 / 0.68) * speed + 5 * phase,
        (3 / 0.68) * rotating + 1.5 * phase));
      let rate = max(knot_speed, 16 * max(height_rate / height, radial_speed / min(r, outer - base)));
      if (rate > 0) { step_length = min(step_length, 1 / rate); }
    }
  } else {
    let speed = radial_speed * abs(direction.z) + r * abs(direction_rate.z);
    let gap = max(base - height, 0.1 * min(base, outer - base));
    if (speed > 0) { step_length = min(step_length, gap / speed); }
  }
  return step_length;
}
