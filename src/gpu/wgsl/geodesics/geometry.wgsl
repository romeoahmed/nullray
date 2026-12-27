/** Cartesian Kerr–Schild geometry. chart is +1 ingoing or −1 outgoing; Σ must be positive. */
struct KerrGeometry {
  position: vec3f,
  direction: vec3f,
  polar: vec3f,
  azimuthal: vec3f,
  radius: f32,
  spin: f32,
  sigma: f32,
  factor: f32,
  chart: f32,
}

fn kerr_geometry(space: vec2f, point: vec3f, chart: f32) -> KerrGeometry {
  let r = point.x;
  let a = space.x;
  var sine = sin(point.y);
  var cosine = cos(point.y);
  if (point.y == 0 || point.y == 3.141592653589793) { sine = 0; }
  if (point.y == 1.570796326794897) { cosine = 0; }
  let cp = cos(point.z);
  let sp = sin(point.z);
  let n = vec3f(sine * cp, sine * sp, cosine);
  let sigma = r * r + a * a * cosine * cosine;
  return KerrGeometry(
    r * n + chart * a * cross(vec3f(0, 0, 1), n), n,
    vec3f(cosine * cp, cosine * sp, -sine), vec3f(-sp, cp, 0),
    r, a, sigma, (2 * r - space.y * space.y) / sigma, chart,
  );
}

/** Rebuild the local frame from a transported direction. On the axis use a fixed meridian. */
fn kerr_geometry_from_direction(space: vec2f, radius: f32, direction: vec3f, chart: f32) -> KerrGeometry {
  let n = normalize(direction);
  let a = space.x;
  let sigma = radius * radius + a * a * n.z * n.z;
  let position = radius * n + chart * a * cross(vec3f(0, 0, 1), n);
  let cylindrical = length(n.xy);
  var polar = vec3f(n.z, 0, 0);
  var azimuthal = vec3f(0, 1, 0);
  if (cylindrical > 0) {
    polar = vec3f(n.z * n.xy / cylindrical, -cylindrical);
    azimuthal = vec3f(-n.y, n.x, 0) / cylindrical;
  }
  return KerrGeometry(position, n, polar, azimuthal, radius, a, sigma,
    (2 * radius - space.y * space.y) / sigma, chart);
}

fn kerr_lower(g: KerrGeometry, tangent: vec4f) -> vec4f {
  let k = vec4f(1, g.chart * g.direction);
  return vec4f(-tangent.x, tangent.yzw) + g.factor * dot(k, tangent) * k;
}

struct DiskOrbit {
  velocity: vec4f,
  omega: f32,
  shift: f32, // (r² + a²) Ω − a
  axial: f32, // uφ / sin θ
}

/** (r² + a²) Ω − a. Rationalize √(r−q²) − a near a prograde extremal throat. */
fn disk_shift(r: f32, a: f32, u: f32, denominator: f32, discriminant: f32) -> f32 {
  var gap = u - a;
  if (a > 0) { gap = (r - 1 + discriminant) / (u + a); }
  return (r * r / denominator) * gap;
}

/**
 * The neutral positive-Ω branch continued at fixed Ω off the midplane.
 * Factor the circular norm as [Δ(1−aΩsin²θ)²−sin²θ((r²+a²)Ω−a)²]/Σ.
 * A zero velocity means the circular prescription is not timelike here.
 */
fn disk_orbit(g: KerrGeometry, u: f32, discriminant: f32, side: i32) -> DiskOrbit {
  let r = g.radius;
  let a = g.spin;
  let denominator = r * r + a * u;
  if (!(denominator > 0)) { return DiskOrbit(); }
  let c2 = g.direction.z * g.direction.z;
  let first = (r * r + a * u * c2) / denominator;
  let second = disk_shift(r, a, u, denominator, discriminant);
  let delta = (r - 1) * (r - 1) - discriminant;
  let norm = (delta * first * first - (1 - c2) * second * second) / g.sigma;
  if (!(norm > 0)) { return DiskOrbit(); }
  let omega = u / denominator;
  let trial = vec4f(1, omega * vec3f(-g.position.y, g.position.x, 0));
  let ut = f32(side) * inverseSqrt(norm);
  // Both the redshift and the axial momentum need the small difference
  // (r² + a²) Ω − a = r² (u − a) / (r² + a u) near an extremal inner edge.
  let axial = -g.polar.z * ut * (((r * r + a * a) / g.sigma) * second + a * (delta / g.sigma) * first);
  return DiskOrbit(ut * trial, omega, second, axial);
}

/**
 * Return (h(f,p), *h(f,p)) with signature −+++ and orientation ε(T,X,Y,Z)=+1.
 * For a vacuum null p and parallel-transported screen f these contractions are conserved;
 * plasma transfer must not use them as vacuum polarization invariants.
 */
fn walker_penrose(g: KerrGeometry, p: vec4f, f: vec4f) -> vec2f {
  let x = g.position;
  let h = vec4f(dot(x, p.yzw), -x.x * p.x + g.spin * p.z,
    -x.y * p.x - g.spin * p.y, -x.z * p.x);
  let dual = vec4f(g.spin * p.w, -x.z * p.z + x.y * p.w,
    x.z * p.y - x.x * p.w, -g.spin * p.x - x.y * p.y + x.x * p.z);
  return vec2f(dot(h, f), dot(dual, f));
}

/**
 * Unreduced (E, L, C, mass²), future radial Mino rate, and canonical angular vector J.
 * J is pole-free auxiliary data, not conserved Euclidean angular momentum.
 */
struct KerrMotion {
  constants: vec4f,
  radial: f32,
  angular: vec3f,
}

/** Restore quadratic and angular data from the regular linear components. */
fn kerr_motion_data(g: KerrGeometry, data: vec4f, mass_squared: f32) -> KerrMotion {
  let a = g.spin;
  let cosine = g.direction.z;
  let carter = data.z * data.z + cosine * cosine * (a * a * (mass_squared - data.x * data.x) + data.w * data.w);
  return KerrMotion(vec4f(data.x, -g.polar.z * data.w, carter, mass_squared), data.y,
    data.z * g.azimuthal - data.w * g.polar);
}

fn kerr_motion(g: KerrGeometry, tangent: vec4f, mass_squared: f32) -> KerrMotion {
  let p = kerr_lower(g, tangent);
  let sine = -g.polar.z;
  let cosine = g.direction.z;
  let n_momentum = dot(g.direction, p.yzw);
  let theta_momentum = dot(g.polar, p.yzw);
  let phi_momentum = dot(g.azimuthal, p.yzw);
  let polar = g.radius * theta_momentum + g.chart * g.spin * cosine * phi_momentum;
  let scaled_l = g.radius * phi_momentum - g.chart * g.spin * (sine * n_momentum + cosine * theta_momentum);
  let radial = g.sigma * dot(g.direction, tangent.yzw) + g.chart * g.spin * sine *
    (-g.chart * g.spin * cosine * dot(g.polar, tangent.yzw) + g.radius * dot(g.azimuthal, tangent.yzw));
  return kerr_motion_data(g, vec4f(-p.x, radial, polar, scaled_l), mass_squared);
}
