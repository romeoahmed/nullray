/**
 * One coefficient of a Taylor series in s = (γ − γ₀)/h. These are
 * coefficients of sᵏ, including hᵏ/k!. Multiplication is convolution.
 * Only the long, source-free legs near an extremal Kerr triple root
 * use this step. The ordinary stepper still owns entry, exit and sources.
 */
struct ThroatTerm {
  rho: f32,
  speed: f32,
  direction: vec3f,
  angular: vec3f,
  square: f32,      // ρ²
  drag: f32,        // D
  root: f32,        // G in the rotated chart
  denominator: f32, // denominator of f in the selected branch
  phase: f32,       // f, or D − E outside the rotated chart
}

fn throat_term(state: KerrOrbitState) -> ThroatTerm {
  var term: ThroatTerm;
  term.rho = state.radial.x;
  term.speed = state.radial.y;
  term.direction = state.direction;
  term.angular = state.angular;
  return term;
}

const throat_order = 18u;

/**
 * Advance the vacuum polynomial and its two angular rates together.
 * Long radial transits can span hundreds of radians in the polar motion.
 * Estimate truncation from the final two terms to cover either parity.
 */
fn throat_step(path: KerrOrbit, h: f32, tolerance: f32) -> KerrStep {
  const order = throat_order;
  var first = kerr_derivative(path, path.state);
  if (!first.valid) { return KerrStep(); }
  let rho = vec2f(path.state.radial.x, path.state.coordinate_tail);
  first.state.radial.y = throat_polynomial(path, rho).y;
  let a = path.space.x;
  let e = path.constants.x;
  let p = path.center.y;
  let e2 = e * e;
  let gap = path.throat.gap.x;
  let base = path.throat.base.x;
  let shift = path.throat.shift;
  let side = path.chart;
  let x = path.state.radial.x;
  let speed = path.state.radial.y;
  let radial = x * (2 + x);
  let den = p + e * radial - side * speed;
  if (!(den > 0)) { return KerrStep(); }

  var terms: array<ThroatTerm, order>;
  var sum = kerr_offset(KerrOrbitState(), first.state, h);
  terms[0] = throat_term(path.state);
  terms[1] = throat_term(sum);
  // The leading angle can span hundreds of turns. Keep its low term
  // separate from higher orders, then reuse it in the clock increment.
  let step = vec2f(h, 0);
  var leading_phase = shell_product(step, vec2f(first.state.phase, 0));
  var radial_drag = radial * h * ((4 * e2 - gap) / den);
  if (!in_throat(path)) {
    let offset = shell_sum(2 * rho, shell_product(rho, rho));
    let energy = vec2f(e, 0);
    let k = shell_sum(4 * shell_product(energy, energy), -path.throat.gap);
    let momentum = shell_sum(vec2f(p, 0), shell_product(energy, offset));
    let divisor = shell_sum(momentum, vec2f(-side * speed, 0));
    if (!(divisor.x > 0)) { return KerrStep(); }
    let drag = shell_quotient(shell_product(step, k), divisor);
    leading_phase = a * shell_sum(drag, -shell_product(step, energy));
    radial_drag = offset.x * drag.x;
  }
  let z = path.state.direction.z;
  let extra = h * (a * path.constants.y + e * (1 + z * z)) + radial_drag;
  let leading_time = shell_sum(2 * a * leading_phase, vec2f(extra, 0));
  sum.phase = 0;
  sum.radial.z = 0;
  terms[0].square = x * x;
  terms[0].drag = (4 * e2 - gap) / den;
  terms[0].phase = a * first.state.phase;
  if (in_throat(path)) {
    let square = throat_square(path, x);
    let g = sqrt(square); // The first derivative requires G² > 0.
    terms[0].root = g;
    var divisor = p * g;
    if (x > 0) { divisor = g * (x * g - side * speed); }
    if (!(divisor > 0)) { return KerrStep(); }
    terms[0].denominator = divisor;
  }

  var error = 0.0;
  for (var k = 1u; k < order; k++) {
    let r = terms[k].rho;
    let v = terms[k].speed;
    // Recover [J × n]ₖ, [n_z n]ₖ and [ρ²]ₖ. The last product in
    // [G²]ₖ omits both unknown end terms 2 G₀ Gₖ.
    var direction = vec3f(0);
    var tilt = vec3f(0);
    var square = 0.0;
    var known = 0.0;
    for (var i = 0u; i <= k; i++) {
      let j = k - i;
      direction += cross(terms[i].angular, terms[j].direction);
      tilt += terms[i].direction.z * terms[j].direction;
      square += terms[i].rho * terms[j].rho;
      if (i != 0 && j != 0) { known += terms[i].root * terms[j].root; }
    }
    terms[k].square = square;
    if (in_throat(path)) {
      terms[k].root = (e2 * (4 * r + square) - known) / (2 * terms[0].root);
    }

    // Divide power series by subtracting the known products before
    // dividing by the constant coefficient. Use ρ(2+ρ)D again in W′.
    var cube = 0.0;
    var clock = 0.0;
    var product = 0.0;
    var gv = 0.0;
    var rv = 0.0;
    var gr = 0.0;
    var correction = 0.0;
    for (var i = 0u; i <= k; i++) {
      let j = k - i;
      let q = 2 * terms[i].rho + terms[i].square;
      cube += terms[j].rho * terms[i].square;
      if (i != 0) {
        clock += q * terms[j].drag;
        product += (e * q - side * terms[i].speed) * terms[j].drag;
      }
      if (in_throat(path)) {
        if (x > 0) { gv += terms[j].root * terms[i].speed; }
        else {
          rv += terms[j].rho * terms[i].speed;
          gr += terms[j].root * q;
        }
        if (i != 0 && j != 0) { correction += terms[i].denominator * terms[j].phase; }
      }
    }
    let drag = -product / den;
    terms[k].drag = drag;
    clock += radial * drag;
    var phase = drag;
    if (in_throat(path)) {
      var numerator: f32;
      var divisor: f32;
      if (x > 0) {
        numerator = -e2 * ((8 * e + p) * r + (8 * e - 4 * shift) * square + 2 * (e - shift) * cube);
        divisor = base * r + e2 * (4 * square + cube) - side * gv;
      } else {
        numerator = e2 * (gr + side * (2 * v + rv));
        divisor = p * terms[k].root;
      }
      terms[k].denominator = divisor;
      phase = (numerator - correction - divisor * terms[0].phase) / terms[0].denominator;
    }
    terms[k].phase = phase;
    let acceleration = (gap + 2 * e * p) * r + 2 * e2 * (3 * square + cube);
    let factor = h / f32(k + 1u);
    let rate = KerrOrbitState(
      vec4f(v, acceleration, e * tilt.z + clock + 2 * phase, 0),
      direction, e2 * vec3f(tilt.y, -tilt.x, 0), a * phase, 0);
    let term = kerr_offset(KerrOrbitState(), rate, factor);
    sum = kerr_offset(sum, term, 1);
    if (k + 1u < order) { terms[k + 1u] = throat_term(term); }
    if (k + 2u >= order) {
      let rotation = max(abs(term.phase), abs(term.radial.z));
      let position = max(length(term.direction), abs(term.radial.x));
      let momentum = max(length(term.angular), abs(term.radial.y)) / e;
      error = max(error, max(rotation, max(position, momentum)));
    }
  }
  // Keep the full phase for interpolation. Apply its small residual to
  // both vectors before the ordinary chart rotation at step acceptance.
  let phase = shell_sum(leading_phase, vec2f(sum.phase, 0));
  let clock = shell_sum(leading_time, vec2f(sum.radial.z, 0));
  sum.phase = phase.x;
  sum.radial = vec4f(sum.radial.xy, clock);
  var next = kerr_advance(path, sum);
  if (!(abs(next.radial.x) < 0.5)) { return KerrStep(); }
  // Restore J_z = L and |J_xy|² = C + E² n_z² before removing the
  // component of n along J. Small errors otherwise shift the latitude
  // appreciably over hundreds of equatorial crossings.
  let n = normalize(kerr_rotate(next.direction, phase.y));
  let j = kerr_rotate(next.angular, phase.y);
  let transverse = path.constants.z + path.carter_tail + e2 * n.z * n.z;
  let norm2 = dot(j.xy, j.xy);
  if (!(transverse > 0 && norm2 > 0)) { return KerrStep(); }
  next.angular = vec3f(j.xy * sqrt(transverse / norm2), path.constants.y);
  let unit = normalize(next.angular);
  next.direction = normalize(n - unit * dot(n, unit));
  let projection = kerr_project_radial(path, next, h, tolerance);
  if (!projection.valid) { return KerrStep(); }
  let state = projection.state;
  let delta = abs(state.radial.xy - next.radial.xy) / (1 + abs(next.radial.xy));
  let last = kerr_derivative(path, state);
  return KerrStep(state, first.state, last.state, vec4f(0), max(error, max(delta.x, delta.y)), last.valid);
}
