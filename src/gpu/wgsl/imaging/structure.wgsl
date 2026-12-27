/** Radial derivative of the positive circular angular velocity Ω = u/(r² + a u). */
fn disk_shear(r: f32, u: f32, denominator: f32) -> f32 {
  return (r * r / (2 * u) - 2 * r * u) / (denominator * denominator);
}

/** Nominal material-coordinate change across a transfer cell, before the vertical warp. */
fn cloud_span(
  inner: f32,
  r: f32,
  radius: f32,
  age: f32,
  omega_derivative: f32,
  span: vec3f
) -> vec3f {
  let radial = 7 * span.x / r;
  let angular = span.y - (3 * sqrt(inner / r) / r + omega_derivative * age) * span.x;
  return vec3f(abs(radial), radius * abs(angular), 0.5 * abs(span.z));
}

/** Opacity and its density-weighted temperature distribution, in logarithmic units. */
struct DiskCloud {
  log_density: f32,
  corrugation: f32,
  log_temperature: f32,
  spread: f32,
}

/**
 * Blend two shearing cohorts from a unit ingoing azimuth vector.
 * Span holds dr, dψ − Ω dw and the change in H-normalized height across
 * one cell, all in the ingoing chart. A surface has zero span.
 * Filter in material coordinates, independently of the pixel beam.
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
  span: vec3f
) -> DiskCloud {
  let lifetime = clock.x;
  let age = clock.y + time / lifetime;
  let epoch = clock.z + floor(age);
  let blend = smoothstep(0.0, 1.0, fract(age));
  let logarithm = log(r / inner);
  let cohort_age = lifetime * fract(age);
  // Rotate the meridian directly. Adding the orbital phase to an
  // unwrapped chart angle would lose the smaller of the two rotations.
  let angle = vec2f(6 * sqrt(inner / r)) - omega * vec2f(cohort_age, cohort_age - lifetime);
  // Radius, azimuth and height span independent coordinates; vertical structure is not a radial shift.
  let annulus = 4 + 7 * logarithm;
  // Reduce the integer shift before adding height. The coarse warp samples z/4.
  let period = 4 * f32(textureDimensions(structure_field).z);
  let offsets = (17 * vec2f(epoch, epoch + 1)) % vec2f(period);
  let radial = annulus * azimuth;
  let tangent = vec2f(-radial.y, radial.x);
  // A cohort spans two inner-edge periods. A short split suffices
  // for the few whole turns of both local pattern angles.
  let turns = round(angle * 0.1591549430918953);
  let phase = (angle - 6.28125 * turns) - 0.0019353071795864769 * turns;
  let cosine = cos(phase);
  let sine = sin(phase);
  var position = vec3f(cosine.x * radial + sine.x * tangent, 0.5 * height + offsets.x);
  var next = vec3f(cosine.y * radial + sine.y * tangent, 0.5 * height + offsets.y);
  let radial_root = sqrt(r - space.y * space.y);
  let denominator = r * r + space.x * radial_root;
  let omega_derivative = disk_shear(r, radial_root, denominator);
  let extent = cloud_span(inner, r, annulus, cohort_age, omega_derivative, span);
  let next_extent = cloud_span(inner, r, annulus, cohort_age - lifetime, omega_derivative, span);
  let large_scale = vec3f(0.18, 0.18, 0.25);
  let large_weight = 1 - smoothstep(0.5, 2.0, length(extent * large_scale));
  let next_large_weight = 1 - smoothstep(0.5, 2.0, length(next_extent * large_scale));
  let warp = large_weight * field_noise(position * large_scale);
  let next_warp = next_large_weight * field_noise(next * large_scale);
  let large_cloud = mix(warp, next_warp, blend);
  position.z += 0.6 * warp;
  next.z += 0.6 * next_warp;
  // Filter each cohort by its own pre-warp span across the cell. A retiring
  // cohort must not change the bandwidth of the surviving one.
  var footprint = vec2f(length(extent), length(next_extent));
  var sum = 0.0;
  var weight = 0.5;
  var lost = vec2f(0);
  for (var octave = 0u; octave < 6u; octave++) {
    let gain = vec2f(1) - smoothstep(vec2f(0.75), vec2f(3), footprint);
    var value = vec2f(0);
    if (gain.x > 0) { value.x = field_noise(position); }
    if (gain.y > 0) { value.y = field_noise(next); }
    sum += weight * mix(gain.x * value.x, gain.y * value.y, blend);
    lost += weight * weight * (vec2f(1) - gain * gain);
    position *= 2;
    next *= 2;
    footprint *= 2;
    weight *= 0.65;
  }
  // Variance of one quintic-interpolated byte lattice is (257/765)(181/231)^3.
  // Treat the attenuated part as independent Gaussian fluctuations. Weighting
  // by exp(3 f) shifts their mean by 3σ² before evaluating the thermal spectrum.
  let fractions = strength * vec2f(1 - blend, blend);
  let variance = 0.1616112067 * dot(fractions * fractions, lost);
  let coarse = strength * large_cloud;
  let fine = strength * sum;
  return DiskCloud(
    3 * (coarse + fine) + 4.5 * variance,
    coarse,
    0.18 * coarse + 0.72 * (fine + 3 * variance),
    0.72 * sqrt(variance));
}
