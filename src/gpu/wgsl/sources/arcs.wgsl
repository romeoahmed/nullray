/** The PSF broadened by the radial width of the star has covariance pI + rrᵀ. */
fn radial_metric(a: vec2f, b: vec2f, r: vec2f) -> f32 {
  let normal = vec2f(-r.y, r.x);
  return dot(a, b) + dot(a, normal) * dot(b, normal) / detector_variance;
}

/**
 * At a caustic the two sides of an image merge. Integrate a full lift
 * of the orbital plane. The local quadratic distance supplies a proposal
 * for three-point Gauss–Hermite quadrature. Reproject each node to retain
 * its own area, position, spectrum and optional shadow clipping.
 */
fn arc_radiance(
  star: vec2f, plane: vec2f, angle: ArrivalAngle, along: f32, across: f32,
  pixel: vec2f, excluded: vec2u
) -> vec4f {
  let dark = vec4f(0, 0, 0, 1);
  let image = project_arrival(image_plane(plane, angle));
  if (image.energy == 0) { return dark; }
  let p = detector_variance;
  let s = source_variance;
  let r = stellar_sigma * image.radial;
  let width = p + dot(r, r);
  let offset = image.center - pixel;
  let v = image.velocity;
  let speed2 = radial_metric(v, v, r);
  let det = speed2 * s + width * along * along;
  let curvature = max(-0.5 * speed2, radial_metric(offset, image.bend, r));
  let denom = det + s * curvature;
  if (!(det > 0 && denom > 0)) { return dark; }
  // Express the minimized squared distance as a sum of squares.
  // Subtracting two nearly equal longitudinal terms loses aligned arcs.
  let difference = across * v + along * offset;
  let normal = offset.x * v.y - offset.y * v.x;
  let squared = (radial_metric(difference, difference, r) + (s / p) * normal * normal) / det;
  if (squared > stellar_limit * stellar_limit) { return dark; }
  let center = (width * across * along - s * radial_metric(offset, v, r)) / denom;
  let spread = sqrt(width / denom);
  let nodes = array(vec2f(0, 2.0 / 3.0), vec2f(-sqrt(3.0), 1.0 / 6.0), vec2f(sqrt(3.0), 1.0 / 6.0));
  var total = vec3f(0);
  for (var i = 0u; i < 3u; i++) {
    let node = nodes[i];
    let phi = center + stellar_sigma * spread * node.x;
    let c = cos(phi);
    let h = sin(phi);
    let sample = image_plane(c * plane + h * vec2f(-plane.y, plane.x), angle);
    // At fixed plane angle only the radial source width remains.
    if (!reaches_detector(sample, 0)) { continue; }
    let shot = project_arrival(sample);
    if (shot.energy == 0) { continue; }
    let d = shot.center - pixel;
    let z = (across * c - along * h) / stellar_sigma;
    let axis = stellar_sigma * shot.radial;
    let variance = p + dot(axis, axis);
    let distance = radial_metric(d, d, axis) / variance;
    if (distance > stellar_limit * stellar_limit || abs(z) > stellar_limit) { continue; }
    let gain = edge_gain(d - axis * (dot(axis, d) / variance), excluded);
    let color = blackbody_radiance(observed_temperature(star.y, shot.energy));
    if (color.a == 0) { return vec4f(0); }
    let weight = node.y * exp(0.5 * (node.x * node.x - distance - z * z));
    total += color.rgb * (weight * gain * detector_jacobian(shot) / sqrt(p * variance));
  }
  return vec4f(total * (star.x * spread / full_turn), 1);
}

/**
 * Condition the plane on the angular source size and the detector footprint.
 * Close to the near pole the direct outward image has its own regular spot.
 * Here the first two rings then have sweeps around 2π and 4π. Near the
 * opposite pole these are the primary and third half turns.
 */
fn polar_images(
  star: StellarNode, axis: StellarAxis, beam: StellarBeam, pixel: vec2f
) -> vec4f {
  let cosine = dot(star.lower.xyz, axis.direction);
  let delta = stellar_separation(star, axis, select(1.0, -1.0, cosine < 0));
  let direction = cross(beam.north, axis.direction);
  let tangent = vec2f(dot(direction, optical_frame.polar.xyz), dot(direction, optical_frame.azimuthal.xyz));
  let t = dot(delta, direction);
  let v = dot(delta, beam.north);
  let variance = detector_variance * (beam.x.y * beam.x.y + beam.y.y * beam.y.y);
  let tilt = v * t * variance / (source_variance + t * t * variance);
  let c = inverseSqrt(1 + tilt * tilt);
  let s = c * tilt;
  let along = t * c + v * s;
  let across = v * c - t * s;
  let plane = c * tangent + s * vec2f(-tangent.y, tangent.x);
  let residual = atan2(along, abs(cosine));
  let shift = select(0.5 * full_turn - residual, residual, cosine < 0);
  var total = vec3f(0);
  for (var i = 0u; i < 2u; i++) {
    let d = shift + f32(i) * full_turn;
    let angle = arrival_angle(0.5 * full_turn + d, d);
    let light = arc_radiance(star.upper.xy, plane, angle, along, across, pixel, beam.excluded);
    if (light.a == 0) { return vec4f(0); }
    total += light.rgb;
  }
  return vec4f(total, 1);
}
