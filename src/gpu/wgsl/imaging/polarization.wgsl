/** WP data plus the continuous Cartesian screen on a principal ray. */
struct PolarizationScreen {
  enabled: bool, // Inspection and scalar diagnostics do not request a Stokes basis.
  up: vec2f,
  right: vec2f,
  transverse_up: vec3f,
  transverse_right: vec3f,
  principal_chart: f32,
}

/** Tangent map between regular KS charts. Use sin θ dψ even on the axis. */
fn opposite_tangent(g: KerrGeometry, v: vec4f, delta: f32, angle: f32) -> vec4f {
  let r = g.radius;
  let twist = g.chart * g.spin * g.direction.z;
  let polar = dot(g.polar, v.yzw);
  let azimuth = dot(g.azimuthal, v.yzw);
  let dtheta = (r * polar + twist * azimuth) / g.sigma;
  let scaled = (r * azimuth - twist * polar) / g.sigma;
  let shear = g.chart * g.spin * (-g.polar.z);
  let dr = dot(g.direction, v.yzw) + shear * scaled;
  let longitude = scaled - 2 * shear * dr / delta;
  let time = v.x - 2 * g.chart * g.factor * g.sigma * dr / delta;
  let spatial = (dr + shear * longitude) * g.direction
    + (r * dtheta + twist * longitude) * g.polar
    + (r * longitude - twist * dtheta) * g.azimuthal;
  return vec4f(time, kerr_rotate(spatial, angle));
}

/**
 * For p proportional to the KS principal null vector, n is constant and
 * Cartesian transverse vectors are parallel. WP loses both screen axes there.
 * Enter this limit only when K/(E² Σ) is at the f32 noise scale at both ends.
 * Keep ordinary contractions for emitters beyond a radial turn.
 */
fn detector_screen(g: KerrGeometry, initial: KerrOrbit, p: vec4f, up: vec4f, right: vec4f) -> PolarizationScreen {
  var result: PolarizationScreen;
  result.enabled = true;
  result.up = walker_penrose(g, p, up);
  result.right = walker_penrose(g, p, right);
  let energy = initial.constants.x;
  let inner = optical_frame.space.z;
  let k = max(dot(result.up, result.up), dot(result.right, result.right));
  if (k < 1.1920928955078125e-7 * energy * energy * min(g.sigma, inner * inner)) {
    let radial = select(initial.state.radial.y, -initial.state.radial.y, initial.inverse);
    let chart = -sign(radial) * sign(energy);
    var tangent = p;
    var vertical = up;
    var horizontal = right;
    if (chart != g.chart) {
      let delta = kerr_delta(g.radius, false);
      if (delta == 0 || chart == 0) { return result; }
      let angle = -2 * g.chart * kerr_chart_primitives(initial.space, g.radius).x;
      tangent = opposite_tangent(g, p, delta, angle);
      vertical = opposite_tangent(g, up, delta, angle);
      horizontal = opposite_tangent(g, right, delta, angle);
    }
    // Fix fᵀ = 0 by adding a multiple of p. Projecting on n instead
    // leaves a first-order error for a boosted detector near the principal direction.
    if (tangent.x == 0) { return result; }
    result.transverse_up = vertical.yzw - (vertical.x / tangent.x) * tangent.yzw;
    result.transverse_right = horizontal.yzw - (horizontal.x / tangent.x) * tangent.yzw;
    result.principal_chart = chart;
  }
  return result;
}

/**
 * Return detector (Q,U) per unit polarized intensity. With normal dZ the
 * Hodge product of the three covectors reduces to a cross product in
 * (T,X,Y). Keep its scale through transport, then normalize on the screen.
 */
fn linear_polarization(
  g: KerrGeometry, photon: vec4f, emitter: vec4f, screen: PolarizationScreen
) -> vec2f {
  let p = kerr_lower(g, photon);
  let u = kerr_lower(g, emitter);
  let electric = vec4f(cross(p.xyz, u.xyz), 0);
  var direction: vec2f;
  if (screen.principal_chart == g.chart && photon.x != 0) {
    let transverse = electric.yzw - (electric.x / photon.x) * photon.yzw;
    direction = vec2f(dot(transverse, screen.transverse_up), dot(transverse, screen.transverse_right));
  } else {
    let wp = walker_penrose(g, photon, electric);
    direction = vec2f(dot(wp, screen.up), dot(wp, screen.right));
  }
  // Remove the common scale before squaring, even near a principal ray.
  let scale = max(abs(direction.x), abs(direction.y));
  if (!(scale > 0 && scale < 3.4e38)) { return vec2f(0); }
  direction /= scale;
  let norm = dot(direction, direction);
  return vec2f(direction.x * direction.x - direction.y * direction.y, 2 * direction.x * direction.y) / norm;
}

/**
 * Milne I,Q,U per unit thermal radiance. The column uses z = r cos θ,
 * so dz is orthogonal to a circular emitter and regular on the axis.
 * A failed screen with nonzero polarized intensity returns zero I.
 */
fn disk_response(g: KerrGeometry, photon: vec4f, emitter: vec4f, frequency: f32,
  screen: PolarizationScreen) -> vec3f {
  if (has_plasma()) { return vec3f(1, 0, 0); }
  // g^zz = (r² sin²θ + Δ cos²θ) / Σ is positive throughout the disk.
  let n = g.direction;
  let norm = (g.radius * g.radius * dot(n.xy, n.xy)
    + kerr_delta(g.radius, false) * n.z * n.z) / g.sigma;
  if (!(norm > 0)) { return vec3f(0); }
  let mu = abs(photon.w) * inverseSqrt(norm) / frequency;
  // An axial ray on the rotation axis is exactly normal to the disk.
  if (all(n.xy == vec2f(0)) && all(photon.yz == vec2f(0))) {
    return vec3f(disk_atmosphere(1).x, 0, 0);
  }
  let angular = disk_atmosphere(mu);
  if (!screen.enabled || angular.y == 0) { return vec3f(angular.x, 0, 0); }
  let direction = linear_polarization(g, photon, emitter, screen);
  if (all(direction == vec2f(0))) { return vec3f(0); }
  return vec3f(angular.x, angular.y * direction);
}
