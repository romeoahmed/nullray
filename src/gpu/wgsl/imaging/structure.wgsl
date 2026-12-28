/**
 * Shear per log radius r D Ω′ over one cohort, for Ω = √(r−q²)/(r² + a√(r−q²)).
 * The log derivative avoids both (r² + a√(r−q²))² and r D at large radii.
 */
fn disk_log_shear(space: vec2f, r: f32, omega: f32, lifetime: f32) -> f32 {
  let slope = 0.5 * r / (r - space.y * space.y) - 2;
  return (lifetime * omega) * (1 - space.x * omega) * slope;
}

const cloud_pitch = 1.6;
const cloud_radial_scale = 10.5;
const cloud_vertical_scale = 0.75;

fn cloud_radius(inner: f32, r: f32) -> f32 {
  return 6 + cloud_radial_scale * log(r / inner);
}

struct DiskCloud {
  log_density: f32,
  corrugation: f32,
  log_temperature: f32,
  variance: f32,
}

struct CloudSample {
  coarse: vec2f,
  fine: vec2f,
  lost: f32,
}

/**
 * The broad pattern rotates at half the orbital rate. Double its phase
 * for the small advected structures, keeping the meridian periodic.
 * Extent holds dr in lattice units, fast and slow angular changes, and the vertical span.
 */
fn cloud_sample(radial: vec2f, angle: f32, z: f32, extent: vec4f, pixel: f32) -> CloudSample {
  let turns = round(angle * 0.1591549430918953);
  let phase = (angle - 6.28125 * turns) - 0.0019353071795864769 * turns;
  let c = cos(phase);
  let s = sin(phase);
  let slow = c * radial + s * vec2f(-radial.y, radial.x);
  let fast = c * slow + s * vec2f(-slow.y, slow.x);
  let scale = vec3f(0.1875, 0.1875, 0.25);
  let size = length(radial);
  let broad = vec3f(extent.x, size * extent.z, extent.w);
  let gain = 1 - smoothstep(0.5, 2.0, length(broad * scale));
  let coarse = gain * field_pair(vec3f(slow, z) * scale);
  var position = vec3f(fast + 0.85 * coarse, z + 0.6 * coarse.x);
  var footprint = max(pixel, length(vec3f(extent.x, size * extent.y, extent.w)));
  var sum = vec2f(0);
  var weight = 0.5;
  var lost = 0.0;
  for (var octave = 0u; octave < 6u; octave++) {
    let detail = 1 - smoothstep(0.75, 3.0, footprint);
    if (detail > 0) { sum += weight * detail * field_pair(position); }
    lost += weight * weight * (1 - detail * detail);
    position *= 2;
    footprint *= 2;
    weight *= 0.72;
  }
  return CloudSample(coarse, sum, lost);
}

/**
 * Span holds dr, dψ − Ω dw, d(z/H) and dw across one transfer cell, all
 * in the ingoing chart. A surface has zero span. Pixel is the estimated
 * angular footprint at the source, zero for direct quadrature.
 */
fn disk_cloud(
  space: vec2f,
  inner: f32,
  r: f32,
  azimuth: vec2f,
  height: f32,
  time: f32,
  omega: f32,
  strength: f32,
  clock: vec3f,
  span: vec4f,
  pixel: f32
) -> DiskCloud {
  let lifetime = clock.x;
  let advance = omega * lifetime;
  let ratio = advance * 0.1591549430918953; // Ω / Ω(inner)
  let age = clock.y + time / lifetime + 4 * (1 - ratio);
  let epoch = clock.z + floor(age);
  let u = fract(age);
  let blend = smoothstep(0.0, 1.0, u);
  let weights = vec2f(1 - blend, blend);
  // Stagger renewals in radius. The quadratic phase correction cancels
  // the gradient of the age offset, so only the local shear remains.
  let relative = vec2f(u, u - 1);
  let winding = cloud_pitch * sqrt(inner / r);
  let angle = winding - 0.5 * advance * (relative + 2 * ratio);
  let tilt = winding + disk_log_shear(space, r, omega, lifetime) * relative;
  let fast = span.y - tilt * (span.x / r);
  let slow = 0.5 * (fast + span.y + omega * span.w);
  let radial = cloud_radius(inner, r) * azimuth;
  let period = 4 * f32(textureDimensions(structure_field).z);
  let z = (17 * vec2f(epoch, epoch + 1)) % vec2f(period) + cloud_vertical_scale * height;
  let dr = cloud_radial_scale * span.x / r;
  // Transport two orthogonal in-plane displacements through each
  // cohort's radial and angular map at fixed ingoing time, before warp.
  var blur = vec2f(0);
  if (pixel > 0) {
    blur = pixel * sqrt(vec2f(cloud_radial_scale * cloud_radial_scale) + dot(radial, radial) * (1 + tilt * tilt));
  }
  let a = cloud_sample(radial, angle.x, z.x, vec4f(dr, fast.x, slow.x, cloud_vertical_scale * span.z), blur.x);
  let b = cloud_sample(radial, angle.y, z.y, vec4f(dr, fast.y, slow.y, cloud_vertical_scale * span.z), blur.y);

  // Retain the cycle-mean squared weight (26/35) throughout a handoff.
  // Keep displacement convex to preserve the finite disk support.
  let amplitude = strength * 0.8618916073713346 / length(weights);
  let coarse = mix(a.coarse, b.coarse, blend);
  let fine = amplitude * mix(a.fine, b.fine, blend);
  let fractions = amplitude * weights;
  let variance = 0.1616112067 * dot(fractions * fractions, vec2f(a.lost, b.lost));
  // Approximate omitted red and green octaves by independent Gaussians.
  // The volume path applies the opacity bias. A surface has no such weighting.
  let density = 2.4 * (amplitude * coarse.x + fine.x);
  let heating = amplitude * (0.17 * coarse.y - 0.07 * coarse.x);
  return DiskCloud(
    density + 2.88 * variance,
    strength * coarse.x,
    heating + 0.4 * fine.x + 0.56 * fine.y,
    variance);
}
