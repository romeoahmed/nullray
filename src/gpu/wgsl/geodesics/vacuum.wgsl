/**
 * Endpoint rates for the ordinary vacuum charts. In Schwarzschild the
 * caller always uses x = 1/r. Keep the small force at the photon sphere,
 * where 3·f32(1/3) − 1 = 2⁻²⁵ and the low coordinate can change its sign.
 */
fn vacuum_rate(path: KerrOrbit, state: KerrOrbitState, k: f32, schwarzschild: bool) -> KerrDerivative {
  if (!schwarzschild) { return kerr_derivative(path, state); }
  let x = state.radial.x;
  let v = state.radial.y;
  let denom = path.constants.x + path.chart * v;
  if (!(denom > 0)) { return KerrDerivative(); }
  let offset = shell_round(x - 0.3333333432674408f);
  let bias = select(3 * x - 1, 3 * offset + (0x1p-25 + 3 * state.coordinate_tail), abs(offset) < 0.01);
  var rate: KerrOrbitState;
  rate.radial = vec4f(v, k * x * bias, k / denom, 0);
  rate.direction = cross(state.angular, state.direction);
  return KerrDerivative(rate, true);
}

/**
 * One backward Mino step for a positive-energy vacuum photon. Expand
 * the radial and angular accelerations in t = (γ − γ₀)/h, then integrate
 * time and frame dragging on this same path. Excludes the extremal throat,
 * bifurcation and scaled spherical core charts. See docs/numerics/geodesics.md.
 */
fn vacuum_step(path: KerrOrbit, h: f32, tolerance: f32, schwarzschild: bool) -> KerrStep {
  let start = path.state;
  let x = start.radial.x;
  let v = start.radial.y;
  let e = path.constants.x;
  let l = path.constants.y;
  let a = path.space.x;
  let q = path.space.y;
  let spin = a * e;
  let mu = spin * spin;
  let b = a * (spin - l);
  let k = (spin - l) * (spin - l) + path.constants.z + path.carter_tail;
  let j2 = dot(start.angular, start.angular);
  let z = h * h * (j2 + 3 * mu);
  if (!(z <= 0.25)) { return KerrStep(); }

  // Expand F(x+δ) = F(x) + linear·δ + quadratic·δ² + cubic·δ³.
  // For x = 1/r reduce b² − (a²+q²)K before evaluating the difference.
  let reciprocal = -a * a * (path.constants.z + path.carter_tail) - q * q * k;
  let cubic = 2 * select(e * e, reciprocal, path.inverse);
  let force = select(0.0, k, path.inverse);
  let y = x + path.center.x;
  let quadratic = 3 * (force + cubic * y);
  let linear = 2 * e * b - k + 3 * y * (2 * force + cubic * y);
  let first = vacuum_rate(path, start, k, schwarzschild);
  if (!first.valid) { return KerrStep(); }

  // aᵢ, bᵢ and sᵢ are the coefficients of position, velocity and δ².
  // Unroll the short convolutions so all indices stay constant.
  let a1 = h * v;
  let b1 = h * first.state.radial.y;
  let a2 = h * b1 / 2;
  let b2 = h * (linear * a1) / 2;
  let a3 = h * b2 / 3;
  let s2 = a1 * a1;
  let b3 = h * (linear * a2 + quadratic * s2) / 3;
  let a4 = h * b3 / 4;
  let s3 = 2 * a1 * a2;
  let b4 = h * (linear * a3 + quadratic * s3 + cubic * s2 * a1) / 4;
  let a5 = h * b4 / 5;
  let s4 = 2 * a1 * a3 + a2 * a2;
  let b5 = h * (linear * a4 + quadratic * s4 + cubic * (s3 * a1 + s2 * a2)) / 5;
  let a6 = h * b5 / 6;
  let s5 = 2 * a1 * a4 + 2 * a2 * a3;
  let b6 = h * (linear * a5 + quadratic * s5 + cubic * (s4 * a1 + s3 * a2 + s2 * a3)) / 6;
  let a7 = h * b6 / 7;
  let s6 = 2 * a1 * a5 + 2 * a2 * a4 + a3 * a3;
  let b7 = h * (linear * a6 + quadratic * s6 + cubic * (s5 * a1 + s4 * a2 + s3 * a3 + s2 * a4)) / 7;
  let a8 = h * b7 / 8;

  let t = vec3f(0.21132486540518713, 0.5, 0.7886751345948129);
  var polar: vec3f;
  var change: KerrOrbitState;
  if (a == 0) {
    // Constant J. cos(√z) − 1 and sinc(√z) include the radial limit.
    let cosine = z * (-0.5 + z * (1.0/24 + z * (-1.0/720 + z/40320)));
    let sinc = 1 + z * (-1.0/6 + z * (1.0/120 + z * (-1.0/5040 + z/362880)));
    change.direction = cosine * start.direction + (h * sinc) * first.state.direction;
  } else {
    // In the co-rotating frame J·n = 0 and J² − μ n_z² is constant.
    // uᵢ expands n_z n. Its z component drives n'', its xy components J'.
    let n0 = start.direction;
    let base = -(j2 + mu * n0.z * n0.z);
    let slope = vec3f(base, base, base + mu);
    let scale = h * h;
    let n1 = h * first.state.direction;
    let n2 = scale * (slope * n0) / 2;
    let u1 = n0.z * n1 + n1.z * n0;
    let n3 = scale * (slope * n1 - 2 * mu * (u1.z * n0)) / 6;
    let u2 = n0.z * n2 + n1.z * n1 + n2.z * n0;
    let n4 = scale * (slope * n2 - 2 * mu * (u1.z * n1 + u2.z * n0)) / 12;
    let u3 = n0.z * n3 + n1.z * n2 + n2.z * n1 + n3.z * n0;
    let n5 = scale * (slope * n3 - 2 * mu * (u1.z * n2 + u2.z * n1 + u3.z * n0)) / 20;
    let u4 = n0.z * n4 + n1.z * n3 + n2.z * n2 + n3.z * n1 + n4.z * n0;
    let n6 = scale * (slope * n4 - 2 * mu * (u1.z * n3 + u2.z * n2 + u3.z * n1 + u4.z * n0)) / 30;
    let u5 = n0.z * n5 + n1.z * n4 + n2.z * n3 + n3.z * n2 + n4.z * n1 + n5.z * n0;
    let moment = h * mu * (u5.xy / 6 + u4.xy / 5 + u3.xy / 4 + u2.xy / 3 + u1.xy / 2 + n0.z * n0.xy);
    change.angular = vec3f(moment.y, -moment.x, 0);
    change.direction = n6 + n5 + n4 + n3 + n2 + n1;
    polar = n0.z + t * (n1.z + t * (n2.z + t * (n3.z + t * (n4.z + t * (n5.z + t * n6.z)))));
  }
  change.radial = vec4f(a8 + a7 + a6 + a5 + a4 + a3 + a2 + a1, b7 + b6 + b5 + b4 + b3 + b2 + b1, 0, 0);
  let candidate = kerr_advance(path, change);
  let projection = kerr_project_radial(path, candidate, h, tolerance);
  if (!projection.valid) { return KerrStep(); }
  var end = projection.state;
  let last = vacuum_rate(path, end, k, schwarzschild);
  if (!last.valid) { return KerrStep(); }

  // Evaluate both chart rates at the two Gauss nodes and the midpoint.
  // Blending Simpson and Gauss cancels their opposite degree-four errors.
  let nodes = x + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * (a5 + t * (a6 + t * (a7 + t * a8)))))));
  let dv = t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * (b5 + t * (b6 + t * b7))))));
  let x2 = nodes * nodes;
  let velocity = v + dv;
  var drag: vec3f;
  var time: vec3f;
  if (in_inner_patch(path)) {
    // Same pole cancellation as the endpoint rates, with constant K.
    let roots = kerr_roots();
    let d = sqrt(roots.discriminant);
    let offset = select(nodes - 1, nodes, path.center.x != 0);
    let r = nodes + path.center.x;
    if (any(offset >= vec3f(0)) || any(r <= vec3f(0))) { return KerrStep(); }
    let p = select(b + e * x2, path.center.y + e * nodes * (2 + nodes), path.center.x != 0);
    let ratio = p / (offset - d);
    drag = (ratio - 2 * e * r) / d;
    time = (roots.inner * roots.inner + a * a) * drag + (r + roots.inner) * ratio;
  } else {
    let den = select(b + e * x2 - path.chart * velocity, e + b * x2 + path.chart * velocity, path.inverse);
    var denom = select(den, (e + path.chart * v) + path.chart * dv, schwarzschild);
    var r2 = x2;
    if (path.center.x != 0) {
      let radial = nodes * (2 + nodes);
      denom = path.center.y + e * radial - path.chart * velocity;
      r2 = 1 + radial;
    }
    if (any(denom == vec3f(0)) || (schwarzschild && any(denom < vec3f(0)))) { return KerrStep(); }
    let g = k / denom;
    drag = select(g, x2 * g, path.inverse);
    time = select(r2 + a * a, 1 + a * a * x2, path.inverse) * g;
  }
  let rotation = a * (drag - e);
  time += a * (l - spin * (1 - polar * polar));
  let start_rates = vec2f(first.state.radial.z, first.state.phase);
  let end_rates = vec2f(last.state.radial.z, last.state.phase);
  let simpson = (start_rates + end_rates + 4 * vec2f(time.y, rotation.y)) / 6;
  let gauss = vec2f(time.x + time.z, rotation.x + rotation.z) / 2;
  let dt = h * mix(simpson, gauss, 0.6);
  end.radial = vec4f(end.radial.xy, advance_clock(path, vec2f(dt.x, 0)));
  end.phase = dt.y;
  if (!all(abs(end.radial.xyz) < vec3f(3.4e38)) || !(abs(end.phase) < 3.4e38)) { return KerrStep(); }

  // Match the midpoint residual against the Hermite cubic. For time
  // and phase, difference the rate slopes on the two symmetric spans.
  let inner = sqrt(3.0) * vec2f(time.z - time.x, rotation.z - rotation.x);
  let quartic = vec4f(
    a4 + 2.5 * a5 + 4.25 * a6 + 6.125 * a7 + 8.0625 * a8,
    b4 + 2.5 * b5 + 4.25 * b6 + 6.125 * b7,
    1.5 * h * ((end_rates - start_rates) - inner));

  // Track the Taylor tail, radial projection and size of dense
  // corrections. z²/384 is a local angular interpolation estimate.
  let scale = 1 + abs(end.radial.xyz);
  let correction = abs(end.radial.xy - candidate.radial.xy);
  let tail = max(abs(vec2f(a8, b7)), abs(vec2f(a7, b6)));
  let dense = max(abs(vec2f(a4, b4)), 2 * abs(vec2f(a5, b5))) / 16;
  let radial = max(correction, max(tail, dense)) / scale.xy;
  let clock = abs(h * (gauss - simpson)) / vec2f(scale.z, 1);
  let error = max(max(radial.x, radial.y), max(max(clock.x, clock.y), z * z / 384));
  return KerrStep(end, first.state, last.state, quartic, error, true);
}
