/**
 * Observer-to-source accumulation in a common detector Stokes basis.
 * I/Q/U are spectral RGB coefficients; transmission is scalar foreground attenuation.
 * Frequency packs (emitter energy, r, source, received Y per unit affine length).
 * Rank midpoint contributions by the attenuated local rate, independent of cell width.
 */
struct Transfer {
  intensity: vec3f,
  q: vec3f,
  u: vec3f,
  transmission: f32,
  frequency: vec4f,
  valid: bool,
  // Fraction of the current geometric step when transmission first rounded to zero.
  stop: f32,
}

fn empty_transfer() -> Transfer {
  return Transfer(vec3f(0), vec3f(0), vec3f(0), 1, vec4f(0), true, 0);
}

/**
 * Exact ordered absorption and emission over a constant cell of affine
 * length dl. The polynomial is (1−exp(−τ))/τ through fourth order at zero.
 * Preserve small positive transmission for bright sources farther along the ray.
 */
fn propagate(
  input: Transfer, emission: vec3f, q: vec3f, u: vec3f, absorption: f32, dl: f32
) -> Transfer {
  var result = input;
  let depth = absorption * dl;
  if (!(depth >= 0 && depth < 3.4e38)) { result.valid = false; return result; }
  let attenuation = exp(-depth);
  var integral: f32;
  if (depth > 0.05) { integral = (1 - attenuation) / absorption; }
  else { integral = dl * (1 + depth * (-0.5 + depth * (1.0 / 6 + depth * (-1.0 / 24 + depth / 120)))); }
  let weight = input.transmission * integral;
  result.intensity += weight * emission;
  result.q += weight * q;
  result.u += weight * u;
  result.transmission *= attenuation;
  return result;
}
