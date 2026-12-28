/** Surface frequency is local and independent of any supported spectral table. */
struct DiskSurface {
  geometry: KerrGeometry,
  velocity: vec4f,
  photon: vec4f,
  omega: f32,
  frequency: f32,
}

/** Inside the ISCO. Subtract first so rounding edge/r near one cannot make the root negative. */
fn plunge_drift(edge: f32, r: f32) -> f32 {
  let gap = (edge - r) / r;
  return gap * sqrt(gap);
}

/**
 * Equatorial Kerr inflow, in vacuum. Continue A = L − aE from the circular
 * branch at the ISCO. Prescribe dr/dτ and solve the timelike mass shell
 * for P = E r² − aA, including the small drift through the ISCO.
 */
fn plunging_surface(g: KerrGeometry, tangent: MaterialTangent, constants: vec2f,
  side: f32, flow: vec3f, delta: f32) -> DiskSurface {
  if (!(delta > 0)) { return DiskSurface(); }
  let r = g.radius;
  let a = g.spin;
  let r2 = r * r;
  let edge = flow.x;
  var angular = edge * 0.5773502691896258;
  var drift = flow.z;
  if (r < edge) {
    drift += plunge_drift(edge, r);
  } else {
    let gap = sqrt(r) - a;
    let norm = delta - gap * gap;
    if (!(norm > 0)) { return DiskSurface(); }
    angular = r * gap * inverseSqrt(norm);
    drift *= sqrt(edge / r);
  }
  let radial = -flow.y * drift;
  // Divide the mass shell by r⁴ before squaring. This keeps even distant
  // circular orbits in range. sum = (P + |r² uʳ|) / r².
  let mass = 1 + angular * angular / r2;
  let scaled_delta = delta / r2;
  let sum = sqrt(radial * radial + scaled_delta * mass) - radial;
  // H = (P − |r² uʳ|)/Δ, rationalized on the regular side of the horizon.
  let h = mass / sum;
  var rate = h;
  if (side * g.chart < 0) { rate = sum / scaled_delta; }
  let longitude = side * (angular + a * rate) / r2;
  let time = side * rate + a * longitude - g.chart * radial;
  let velocity = vec4f(time, radial * g.direction + longitude * vec3f(-g.position.y, g.position.x, 0));

  // Split (P Pγ + |r² uʳ| r′)/Δ before contraction. For an infalling
  // photon rationalize (Pγ + r′)/Δ with its own null radial equation.
  let b = constants.y - a * constants.x;
  let photon = side * (r2 * constants.x - a * b);
  if (!(photon > 0)) { return DiskSurface(); }
  let speed = tangent.chart.x;
  var term: f32;
  if (speed < 0) {
    let polar = dot(tangent.angular, g.azimuthal);
    term = (b * b + polar * polar) / (photon - speed);
  } else {
    term = (photon + speed) / delta;
  }
  let frequency = (h * photon - side * angular * b) / r2 - radial * term;
  if (!(frequency > 0)) { return DiskSurface(); }
  // For the outer texture and the inflow boundary use the circular pattern speed.
  let source = max(r, edge);
  return DiskSurface(g, velocity, tangent.affine, 1 / (source * sqrt(source) + a), frequency);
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
  let tangent = kerr_tangent(ray.path);
  if (optical_frame.disk.x == 2) {
    return plunging_surface(g, tangent, ray.path.constants.xy, f32(side),
      optical_frame.disk.yzw, kerr_delta(r, false));
  }
  let orbit = disk_orbit(g, root, optical_frame.horizons.x, side);
  let frequency = disk_frequency(g, orbit, ray.path.constants.xy);
  if (!(frequency > 0)) { return DiskSurface(); }
  if (!(disk_speed(g, tangent, orbit, frequency) > 0)) { return DiskSurface(); }
  return DiskSurface(g, orbit.velocity, tangent.affine, orbit.omega, frequency);
}

/**
 * A single co-rotating flux pulse on a faint opaque disk. The source is
 * centered at ψ = π, w = 0, independently of the observer and image order.
 */
fn flare_temperature(ray: RayResult, surface: DiskSurface, profile: f32) -> f32 {
  let g = surface.geometry;
  let event = ingoing_event(ray.path.space, g, ray.path.state.radial.z);
  let time = optical_frame.times[time_index].medium.w + ray.path.delay + event.time;
  let span = optical_frame.space.w - optical_frame.space.z;
  let center = optical_frame.space.z + 0.5 * span;
  let duration = 0.15 * center;
  let floor_temperature = 0.3 * profile;
  if (abs(time) > 12 * duration) { return floor_temperature; }
  let age = time / duration;
  let radial = (g.radius - center) / min(0.07 * center, span / 6);
  let phase = principal_angle(surface.omega * time);
  let offset = (event.direction.xy + vec2f(cos(phase), sin(phase))) / 0.07;
  let pulse = exp(-0.5 * (radial * radial + dot(offset, offset) + age * age));
  let base = floor_temperature * floor_temperature;
  return sqrt(sqrt(base * base + pulse * (1 - base * base)));
}

/** Follow the flow back to its ISCO crossing on the same stationary side. */
fn plunge_offset(r: f32, side: i32) -> vec2f {
  let edge = optical_frame.disk.y;
  let count = disk_profile_size();
  let u = clamp((edge - r) / (edge - optical_frame.space.z), 0.0, 1.0) * f32(count - 1u);
  let lower = min(u32(u), count - 2u);
  let i = count + 4u * lower + select(0u, 2u, side < 0);
  return mix(vec2f(disk_profile[i], disk_profile[i + 1u]),
    vec2f(disk_profile[i + 4u], disk_profile[i + 5u]), u - f32(lower));
}

/** Normalized temperature and unresolved variance. Inside the ISCO use adiabatic gas pressure. */
fn surface_temperature(ray: RayResult, surface: DiskSurface) -> vec2f {
  let g = surface.geometry;
  let r = g.radius;
  let model = optical_frame.disk;
  let plunging = model.x == 2 && r < model.y;
  var profile: f32;
  if (plunging) {
    let x = model.y / r;
    let speed = 1 + plunge_drift(model.y, r) / model.w;
    profile = disk_profile[0] * x * sqrt(sqrt(x / speed));
  } else {
    profile = disk_temperature(r);
  }
  if (model.x == 1) { return vec2f(flare_temperature(ray, surface, profile), 0); }
  if (optical_frame.appearance.z == 0) { return vec2f(profile, 0); }
  var event = ingoing_event(ray.path.space, g, ray.path.state.radial.z);
  if (plunging) {
    let shift = plunge_offset(r, ray.block.z);
    event.time -= shift.x;
    event.direction = kerr_rotate(event.direction, -shift.y);
  }
  let cloud = disk_cloud(ray.path.space, model.y, max(r, model.y), event.direction.xy, 0, event.time,
    surface.omega, optical_frame.appearance.z, vec3f(optical_frame.appearance.x, emission_clock(ray.path.delay).xy), vec4f(0), disk_pixel(r));
  return vec2f(profile * exp(cloud.log_temperature), cloud.variance);
}
