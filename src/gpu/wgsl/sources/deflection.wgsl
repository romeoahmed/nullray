const full_turn = 6.283185307179586;
const join_sweep = 0.625 * full_turn;
const detector_variance = stellar_psf * stellar_psf;
const source_variance = stellar_sigma * stellar_sigma;
const detector_area = full_turn * detector_variance;

/** Cubic value and slope in units of one interval of the host Hermite table. */
fn lens_segment(c: vec4f, t: f32) -> vec2f {
  return vec2f(c.x + t * (c.y + t * (c.z + t * c.w)),
               c.y + t * (2 * c.z + t * 3 * c.w));
}

struct ArrivalAngle {
  cosine: f32,
  sine: f32,
  // −dβ/dα in the static orthonormal frame at the detector.
  slope: f32,
}

/**
 * Invert the vacuum Schwarzschild sweep α. Supply δ = α − π separately
 * to retain angular offsets smaller than one ulp of π at an Einstein ring.
 */
fn arrival_angle(sweep: f32, delta: f32) -> ArrivalAngle {
  let law = optical_frame.deflection;
  if (sweep > join_sweep) {
    // Interpolate log(b/√27)/q in u = √(q/q₀). The derivative can
    // remain significant after b itself has rounded to the critical value.
    let u = exp(0.5 * (join_sweep - sweep));
    let q = law.x * u * u;
    let x = 32 * u;
    let index = min(31u, u32(x));
    let curve = lens_segment(optical_frame.winding[index], x - f32(index));
    let sine = law.y * sqrt(27.0) * exp(q * curve.x);
    // At R ≥ 6 and α ≥ 5π/4 the inward branch stays below sin β = 0.8.
    let cosine = sqrt(1 - sine * sine);
    let slope = q * (curve.x + 0.5 * x * curve.y);
    return ArrivalAngle(cosine, sine, sine * slope / cosine);
  }
  // y² + δy = 4/R. Use the conjugate root for inward images where
  // the two terms of the direct subtraction approach each other.
  let k = 16 / optical_frame.position.w;
  let z = sqrt(delta * delta + k);
  var y = 0.5 * (z - delta);
  if (delta >= 0) { y = 0.5 * k / (z + delta); }
  let scale = 64 / (2 * join_sweep);
  let x = max(0.0, (sweep + law.w * (law.z - log(y))) * scale);
  let index = min(63u, u32(x));
  let curve = lens_segment(optical_frame.direct[index], x - f32(index));
  // p = α tan(β/2). The outward axis has α = 0 but p remains positive.
  let p = y * curve.x;
  let dp = (y * curve.y * (law.w + z) * scale - p) / z;
  let inv = 1 / (p * p + sweep * sweep);
  return ArrivalAngle(inv * (sweep * sweep - p * p), inv * 2 * sweep * p,
                      inv * 2 * (p - sweep * dp));
}

// Homogeneous (x depth, y depth, depth, detector frequency at E = 1)
// and its derivatives before division by depth.
struct ImagePlane {
  ray: vec4f,
  radial: vec4f,
  transverse: vec4f,
  bend: vec4f,
  sine: f32,
}

fn image_plane(tangent: vec2f, angle: ArrivalAngle) -> ImagePlane {
  let q = optical_frame.projection;
  let m = angle.sine * tangent;
  let ray = q * vec4f(1, angle.cosine, m);
  let radial = q * vec4f(0, -angle.sine, angle.cosine * tangent);
  let transverse = q * vec4f(0, 0, -tangent.y, tangent.x);
  return ImagePlane(ray, angle.slope * radial, transverse, q * vec4f(0, 0, -m), angle.sine);
}

/**
 * Test the source against the PSF-expanded frustum in homogeneous coordinates.
 * Near zero depth, linearizing after division can stretch an off-screen
 * star over the whole detector. Bound each edge by the sum of the two
 * absolute derivatives over four source sigmas before dividing.
 */
fn reaches_detector(plane: ImagePlane, stretch: f32) -> bool {
  let extent = 0.5 * optical_frame.raster.xy + vec2f(stellar_limit * stellar_psf);
  let outside = abs(plane.ray.xy) - extent * plane.ray.z;
  if (all(outside <= vec2f(0))) { return true; }
  let side = sign(plane.ray.xy);
  let dr = side * plane.radial.xy - extent * plane.radial.z;
  let dt = side * plane.transverse.xy - extent * plane.transverse.z;
  let reach = stellar_limit * stellar_sigma * (abs(dr) + stretch * abs(dt));
  return all(outside <= reach);
}

struct ProjectedImage {
  center: vec2f,
  // Detector derivatives with respect to sweep (sign reversed) and plane angle.
  radial: vec2f,
  velocity: vec2f,
  // Derivative per transverse radian on the static sky, including at the pole.
  transverse: vec2f,
  bend: vec2f,
  energy: f32,
}

fn screen_delta(derivative: vec4f, center: vec2f, depth: f32) -> vec2f {
  return (derivative.xy - center * derivative.z) / depth;
}

/** Project through the perspective camera. Behind the eye there is no support. */
fn project_arrival(plane: ImagePlane) -> ProjectedImage {
  let ray = plane.ray;
  if (!(ray.z > 0 && ray.w > 0)) { return ProjectedImage(); }
  let center = ray.xy / ray.z;
  let radial = screen_delta(plane.radial, center, ray.z);
  let transverse = screen_delta(plane.transverse, center, ray.z);
  let velocity = plane.sine * transverse;
  let bend = screen_delta(plane.bend, center, ray.z)
           - 2 * (plane.sine * plane.transverse.z / ray.z) * velocity;
  return ProjectedImage(center, radial, velocity, transverse, bend, 1 / ray.w);
}

fn detector_jacobian(image: ProjectedImage) -> f32 {
  return abs(image.radial.x * image.velocity.y - image.radial.y * image.velocity.x);
}

fn detector_kernel(x: vec4f) -> vec4f {
  return exp((-0.5 / detector_variance) * x * x);
}

fn clipped_row(bits: vec2u, left: vec4f, right: vec4f) -> f32 {
  let columns = vec4u(1, 2, 4, 8);
  let a = select(vec4f(0), left, (vec4u(bits.x) & columns) != vec4u(0));
  let b = select(vec4f(0), right, (vec4u(bits.y) & columns) != vec4u(0));
  return dot(a + b, vec4f(1));
}

/** Normalize the PSF over lattice points on the escaping side of the shadow. */
fn edge_gain(delta: vec2f, excluded: vec2u) -> f32 {
  if (all(excluded == vec2u(0))) { return 1; }
  let left = detector_kernel(vec4f(-3, -2, -1, 0) - delta.x);
  let right = detector_kernel(vec4f(1, 2, 3, 4) - delta.x);
  let top = detector_kernel(vec4f(-3, -2, -1, 0) - delta.y);
  let bottom = detector_kernel(vec4f(1, 2, 3, 4) - delta.y);
  // Each word has seven rows of four bits. The eighth column is padding.
  let bits = ~excluded & vec2u(0xfffffff, 0x7777777);
  let rows = vec4f(clipped_row(bits, left, right), clipped_row(bits >> vec2u(4), left, right),
                   clipped_row(bits >> vec2u(8), left, right), clipped_row(bits >> vec2u(12), left, right));
  let tail = vec3f(clipped_row(bits >> vec2u(16), left, right), clipped_row(bits >> vec2u(20), left, right),
                   clipped_row(bits >> vec2u(24), left, right));
  let sum = dot(top, rows) + dot(bottom.xyz, tail);
  if (!(sum > 0)) { return 0; }
  return detector_area / sum;
}
