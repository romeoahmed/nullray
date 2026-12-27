/**
 * Mino Hamiltonian contribution F = Σχ, its radial derivative at fixed
 * Boyer–Lindquist t, θ, φ and the torque −n × ∇ₙF/2 in the active chart.
 */
struct HeatForce {
  value: f32,
  radial: f32,
  torque: vec3f,
}

/**
 * Radial derivative of the sixfold argument at fixed longitude and time.
 * Chart 0 denotes the Boyer–Lindquist derivative. Heating requires r > 2.
 */
fn heat_winding(a: f32, heating: vec4f, chart: f32, r: f32) -> f32 {
  let slope = 6.283185307179586 / (heating.y - heating.x);
  if (chart > 0) { return slope; }
  return slope + (1 - chart) * (6 * a - heating.w * (r * r + a * a)) / kerr_delta(r, false);
}

/** Differentiate the heated profile without a longitude or a division by sin θ. */
fn heat_force(
  space: vec2f, profile: vec2f, heating: vec4f, chart: f32, r: f32, n: vec3f, time: f32
) -> HeatForce {
  let r2 = r * r;
  let denominator = r2 + profile.y;
  let baseline = profile.x * (r2 / denominator);
  let slope = 2 * (baseline / r) * (profile.y / denominator);
  if (r <= heating.x || r >= heating.y) { return HeatForce(baseline, slope, vec3f(0)); }
  let width = heating.y - heating.x;
  let x = (r - heating.x) / width;
  let product = x * (1 - x);
  let amplitude = 64 * heating.z * product * product * product;
  let derivative = 192 * heating.z * product * product * (1 - 2 * x) / width;

  // The real part of (nₓ+i nᵧ)⁶ exp(−i phase) already includes sin⁶ θ.
  let square = vec2f(n.x * n.x - n.y * n.y, 2 * n.x * n.y);
  let fourth = vec2f(square.x * square.x - square.y * square.y, 2 * square.x * square.y);
  let fifth = vec2f(dot(fourth, vec2f(n.x, -n.y)), dot(fourth, n.yx));
  let sixth = vec2f(dot(fourth, vec2f(square.x, -square.y)), dot(fourth, square.yx));
  var phase = heating_phase() + heating.w * time - 6.283185307179586 * x;
  if (chart < 0) {
    let primitive = kerr_chart_primitives(space, r);
    phase += 2 * (heating.w * primitive.y - 6 * primitive.x);
  }
  phase = principal_angle(phase);
  let c = cos(phase);
  let s = sin(phase);
  let wave = 0.5 + 0.5 * dot(sixth, vec2f(c, s));
  let phase_derivative = 0.5 * dot(sixth, vec2f(-s, c));
  let ratio = 1 + amplitude * wave;
  let f = baseline / ratio;
  let radial = derivative * wave - amplitude * phase_derivative * heat_winding(space.x, heating, 0, r);
  let angular = vec3f(fifth.x * c + fifth.y * s, -fifth.y * c + fifth.x * s, 0);
  return HeatForce(f, (slope - f * radial) / ratio, (1.5 * amplitude * f / ratio) * cross(n, angular));
}

/**
 * Reduced Hamiltonian state in the heated annulus. Position packs (r,n)
 * and momentum packs (u,J), where u = (dr/dγ)/√Δ and J_z = L. The
 * time lane holds w in the active null chart, modulo whole pattern periods.
 */
struct HeatState {
  position: vec4f,
  momentum: vec4f,
  time: f32,
}

struct HeatFlow {
  space: vec2f,
  profile: vec2f,
  heating: vec4f,
  chart: f32,
  helical: f32,
  period: f32,
}

struct HeatStage {
  point: HeatState,
  rate: HeatState,
  valid: bool,
}

struct HeatProjection {
  momentum: vec4f,
  valid: bool,
}

fn heat_maximum(value: vec4f) -> f32 {
  return max(max(abs(value.x), abs(value.y)), max(abs(value.z), abs(value.w)));
}

/** The pattern conserves E − ΩL. Recover E at each stage, including material events. */
fn heat_energy(flow: HeatFlow, angular: vec3f) -> f32 {
  return flow.helical + (flow.heating.w / 6) * angular.z;
}

/**
 * Remove drift normal to the sphere, then take one Newton correction
 * of u² + |J − a E t|² + F − P²/Δ at fixed helical energy. Here t is the
 * projection of the axial unit vector onto the tangent plane at n.
 */
fn heat_project(
  flow: HeatFlow, r: f32, n: vec3f, root: f32, input: vec4f, f: f32
) -> HeatProjection {
  let a = flow.space.x;
  let b = r * r + a * a;
  let omega = flow.heating.w / 6;
  let u = input.x;
  let j = input.yzw - dot(input.yzw, n) * n;
  let e = heat_energy(flow, j);
  let t = vec3f(0, 0, 1) - n.z * n;
  let d = (b * e - a * j.z) / root;
  let local = j - a * e * t;
  // Four squares below 2¹²⁴ still leave room for the plasma term.
  if (!(heat_maximum(vec4f(u, local)) < 0x1p62 && abs(d) < 0x1p62)) { return HeatProjection(); }
  let kinetic = u * u + dot(local, local);
  let residual = kinetic + f - d * d;
  let noise = 9.5367431640625e-7 * max(kinetic + f, d * d);
  if (abs(residual) <= noise) { return HeatProjection(vec4f(u, j), true); }
  // The normal can vanish at the comoving cutoff.
  let normal = vec4f(u, local + ((a - b * omega) * d / root - a * omega * local.z) * t);
  if (!(heat_maximum(normal) < 0x1p62)) { return HeatProjection(); }
  let square = dot(normal, normal);
  if (!(square > abs(residual))) { return HeatProjection(); }
  return HeatProjection(vec4f(u, j) - normal * (0.5 * residual / square), true);
}

/** Position and null-clock derivatives in the same chart as the incoming separated ray. */
fn heat_motion(flow: HeatFlow, r: f32, n: vec3f, v: f32, j: vec3f, drag: f32, e: f32) -> HeatState {
  let a = flow.space.x;
  let rotation = a * (drag - e);
  let direction = cross(j + vec3f(0, 0, rotation), n);
  let clock = (r * r + a * a) * drag + a * (j.z - a * e * dot(n.xy, n.xy));
  return HeatState(vec4f(v, direction), vec4f(0), clock);
}

/**
 * Hamiltonian flow in Mino time. The radial force uses fixed BL coordinates.
 * Both angular vectors acquire the same rotation into the active null chart.
 * Only the first and last stages of a full step project the momentum.
 */
fn heat_stage(flow: HeatFlow, state: HeatState, project: bool) -> HeatStage {
  let r = state.position.x;
  let norm = dot(state.position.yzw, state.position.yzw);
  // Intermediate stages may leave the compact support. The direct
  // radial factor needs r² and the angular equations need a unit n.
  if (!(r > 2 && r < 0x1p64 && norm > 0 && norm < 4)) { return HeatStage(); }
  let a = flow.space.x;
  let delta = kerr_delta(r, false);
  let root = sqrt(delta);
  let n = normalize(state.position.yzw);
  // Reuse the projected derivative after a period shift. The quartic
  // still needs a continuous time coordinate across the whole step.
  var time = state.time;
  if (project) { time -= round(time / flow.period) * flow.period; }
  let force = heat_force(flow.space, flow.profile, flow.heating, flow.chart, r, n, time);
  var p = state.momentum;
  if (project && r >= flow.heating.x && r <= flow.heating.y) {
    let correction = heat_project(flow, r, n, root, p, force.value);
    if (!correction.valid) { return HeatStage(); }
    p = correction.momentum;
  }
  let j = p.yzw;
  let e = heat_energy(flow, j);
  let radial = (r * r + a * a) * e - a * j.z;
  let v = root * p.x;
  let drag = (radial + flow.chart * v) / delta;
  var rate = heat_motion(flow, r, n, v, j, drag, e);
  let du = (radial / root) * (2 * r * e - (r - 1) * (radial / delta)) - 0.5 * root * force.radial;
  let dj = force.torque + cross(vec3f(0, 0, 1), a * (drag - e) * j - a * a * e * e * n.z * n);
  rate.momentum = vec4f(du, dj);
  let valid = all(abs(rate.position) < vec4f(3.4e38)) && all(abs(rate.momentum) < vec4f(3.4e38))
    && abs(rate.time) < 3.4e38;
  return HeatStage(HeatState(vec4f(r, n), p, state.time), rate, valid);
}

/** Restore the affine tangent for emission and absorption in the nonseparable region. */
fn heat_tangent(flow: HeatFlow, g: KerrGeometry, momentum: vec4f) -> MaterialTangent {
  let j = momentum.yzw;
  let r = g.radius;
  let a = g.spin;
  let e = heat_energy(flow, j);
  let delta = kerr_delta(r, false);
  let v = sqrt(delta) * momentum.x;
  let drag = ((r * r + a * a) * e - a * j.z + flow.chart * v) / delta;
  let rate = heat_motion(flow, r, g.direction, v, j, drag, e);
  return material_tangent(a, flow.chart, r, g.direction, j, v, rate.position.yzw, rate.time, g.sigma);
}

/** Restore pointwise separated data for inspection, a surface hit or a transparent exit. */
fn heat_orbit(flow: HeatFlow, state: HeatState) -> KerrOrbit {
  let r = state.position.x;
  let n = state.position.yzw;
  let a = flow.space.x;
  let j = state.momentum.yzw;
  let e = heat_energy(flow, j);
  let c = dot(j.xy, j.xy) - (a * e * n.z) * (a * e * n.z);
  let v = sqrt(kerr_delta(r, false)) * state.momentum.x;
  let geometry = kerr_geometry_from_direction(flow.space, r, n, flow.chart);
  let motion = KerrMotion(vec4f(e, j.z, c, 0), v, j);
  var path = kerr_initial(geometry, flow.space.y, motion);
  let f = heat_force(flow.space, flow.profile, flow.heating, flow.chart, r, n, state.time).value;
  path.plasma = vec2f(f * (1 + flow.profile.y / (r * r)), flow.profile.y);
  path.state.radial.z = state.time;
  return path;
}

fn heat_offset(state: HeatState, rate: HeatState, step: f32) -> HeatState {
  return HeatState(state.position + step * rate.position, state.momentum + step * rate.momentum, state.time + step * rate.time);
}

struct HeatStep {
  state: HeatState,
  last: HeatState,
  quartic: HeatState,
  error: f32,
  valid: bool,
}

fn heat_projection_error(r: f32, candidate: vec4f, projected: vec4f) -> f32 {
  return heat_maximum(abs(projected - candidate) / (r + abs(candidate)));
}

/**
 * Dormand–Prince 5(4). The projected last derivative advances the next
 * step. Form increments before adding them to a position or momentum,
 * and estimate error from the differences of the tableau weights.
 */
fn heat_step(flow: HeatFlow, state: HeatState, first: HeatState, h: f32) -> HeatStep {
  let invalid = HeatStep();
  let k2 = heat_stage(flow, heat_offset(state, first, h / 5), false);
  if (!k2.valid) { return invalid; }
  var d = heat_offset(HeatState(), first, h * (3.0 / 40));
  d = heat_offset(d, k2.rate, h * (9.0 / 40));
  let k3 = heat_stage(flow, heat_offset(state, d, 1), false);
  if (!k3.valid) { return invalid; }

  d = heat_offset(HeatState(), first, h * (44.0 / 45));
  d = heat_offset(d, k2.rate, h * (-56.0 / 15));
  d = heat_offset(d, k3.rate, h * (32.0 / 9));
  let k4 = heat_stage(flow, heat_offset(state, d, 1), false);
  if (!k4.valid) { return invalid; }

  d = heat_offset(HeatState(), first, h * (19372.0 / 6561));
  d = heat_offset(d, k2.rate, h * (-25360.0 / 2187));
  d = heat_offset(d, k3.rate, h * (64448.0 / 6561));
  d = heat_offset(d, k4.rate, h * (-212.0 / 729));
  let k5 = heat_stage(flow, heat_offset(state, d, 1), false);
  if (!k5.valid) { return invalid; }

  d = heat_offset(HeatState(), first, h * (9017.0 / 3168));
  d = heat_offset(d, k2.rate, h * (-355.0 / 33));
  d = heat_offset(d, k3.rate, h * (46732.0 / 5247));
  d = heat_offset(d, k4.rate, h * (49.0 / 176));
  d = heat_offset(d, k5.rate, h * (-5103.0 / 18656));
  let k6 = heat_stage(flow, heat_offset(state, d, 1), false);
  if (!k6.valid) { return invalid; }

  d = heat_offset(HeatState(), first, h * (35.0 / 384));
  d = heat_offset(d, k3.rate, h * (500.0 / 1113));
  d = heat_offset(d, k4.rate, h * (125.0 / 192));
  d = heat_offset(d, k5.rate, h * (-2187.0 / 6784));
  d = heat_offset(d, k6.rate, h * (11.0 / 84));
  let candidate = heat_offset(state, d, 1);
  let last = heat_stage(flow, candidate, true);
  if (!last.valid) { return invalid; }
  let end = last.point;

  d = heat_offset(HeatState(), first, h * (71.0 / 57600));
  d = heat_offset(d, k3.rate, h * (-71.0 / 16695));
  d = heat_offset(d, k4.rate, h * (71.0 / 1920));
  d = heat_offset(d, k5.rate, h * (-17253.0 / 339200));
  d = heat_offset(d, k6.rate, h * (22.0 / 525));
  d = heat_offset(d, last.rate, h * (-1.0 / 40));
  // Both u and J carry one length factor relative to local photon energy.
  let position_error = abs(d.position) / vec4f(1 + abs(end.position.x), 1, 1, 1);
  let momentum_error = abs(d.momentum) / (end.position.x + abs(end.momentum));
  let clock_error = max(abs(d.time) / (1 + abs(end.time)), abs(d.time) * flow.heating.w);
  let local_error = max(max(heat_maximum(position_error), heat_maximum(momentum_error)), clock_error);
  let correction = heat_projection_error(end.position.x, candidate.momentum, end.momentum);

  // The order-four continuous extension with zero final-stage weight.
  // Add t²(1−t)² times this vector to the Hermite cubic. This changes
  // neither endpoint nor either endpoint derivative.
  var q = heat_offset(HeatState(), first, h * (-1163.0 / 1152));
  q = heat_offset(q, k3.rate, h * (7580.0 / 3339));
  q = heat_offset(q, k4.rate, h * (-415.0 / 192));
  q = heat_offset(q, k5.rate, h * (-8991.0 / 6784));
  q = heat_offset(q, k6.rate, h * (187.0 / 84));
  return HeatStep(end, last.rate, q, max(100 * local_error, correction), true);
}

/** Evaluate the same quartic used for events, then restore the unit direction. */
fn heat_interpolate(start: HeatState, first: HeatState, step: HeatStep, h: f32, t: f32) -> HeatState {
  let w = hermite_weights(t);
  let q = quartic_weight(t);
  let end = step.state;
  let last = step.last;
  let position = w.x * start.position + w.y * end.position
    + h * (w.z * first.position + w.w * last.position) + q * step.quartic.position;
  return HeatState(vec4f(position.x, normalize(position.yzw)),
    w.x * start.momentum + w.y * end.momentum + h * (w.z * first.momentum + w.w * last.momentum) + q * step.quartic.momentum,
    w.x * start.time + w.y * end.time + h * (w.z * first.time + w.w * last.time) + q * step.quartic.time);
}
