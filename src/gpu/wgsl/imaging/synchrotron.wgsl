/** The same buffer holds packed RGB rows or a scalar radio grid. */
fn jet_visible(row: u32) -> vec3f {
  let i = row * 3u;
  return vec3f(jet_table[i], jet_table[i + 1u], jet_table[i + 2u]);
}

/** The second half contains the p = 4 moment at the same normalization as p = 3. */
fn jet_shape(log_x: f32, count: u32, cooled: bool) -> vec3f {
  let first = select(0u, count, cooled);
  if (log_x <= -10) { return jet_visible(first) * exp((log_x + 10) / 3); }
  if (log_x >= 4) {
    return jet_visible(first + count - 1u) * exp((4 - log_x) * select(1.0, 1.5, cooled));
  }
  let coordinate = (log_x + 10) / 14 * f32(count - 1u);
  let lower = min(u32(coordinate), count - 2u);
  let i = first + lower;
  return mix(jet_visible(i), jet_visible(i + 1u), coordinate - f32(lower));
}

/**
 * Continuous injection with a cooling break after one local width of
 * light travel. q = γ_min/γ_break ≤ 1. Keep the local electron count fixed.
 */
fn cooled_spectrum(log_x: f32, log_q: f32, count: u32) -> vec3f {
  let log_y = log_x + 2 * log_q;
  let q2 = exp(2 * log_q);
  let norm = 1 - q2 / 3;
  // Above the break both p = 3 tails cancel. Use the p = 4 tail directly.
  if (log_y >= 4) {
    return jet_visible(2u * count - 1u) * (exp(1.5 * (4 - log_x) - log_q) / norm);
  }
  if (log_q == 0) { return 1.5 * jet_shape(log_x, count, true); }
  let lost = jet_shape(log_y, count, false) - jet_shape(log_y, count, true);
  return (jet_shape(log_x, count, false) - q2 * lost) / norm;
}

/** Logarithm of the regularized electron integral, interpolated in (X,Y). */
fn jet_radio(xy: vec2f, count: u32) -> f32 {
  let position = xy * (f32(count - 1u) / 5);
  let lower = min(vec2u(position), vec2u(count - 2u));
  let fraction = position - vec2f(lower);
  let i = lower.y * count + lower.x;
  let lower_row = mix(jet_table[i], jet_table[i + 1u], fraction.x);
  let upper_row = mix(jet_table[i + count], jet_table[i + count + 1u], fraction.x);
  return mix(lower_row, upper_row, fraction.y);
}

/**
 * Isotropic synchrotron source, per unit affine distance. In plasma
 * the prescribed transverse state density n cancels the 1/n in transfer.
 * Keep the exponential tail in logs through the dimensional normalization.
 */
fn jet_emissivity(spectrum: vec4f, frequency: f32, density: f32, width: f32, cutoff: f32, plasma: bool) -> vec3f {
  let count = u32(spectrum.w);
  let log_frequency = log(frequency);
  let log_density = log(density);
  let logarithm = spectrum.x + log_frequency - 0.5 * log_density;
  if (plasma) {
    let log_extent = 1.6094379124341003;
    let log_x = min(logarithm / 3, log_extent);
    var y = 0.0;
    if (cutoff > 0) {
      // X³ = min(x,125), Y² = x γ_min² χ / (X ε²).
      let log_y = 0.5 * (logarithm - log_x + log(cutoff)) + log(spectrum.z) - log_frequency;
      if (log_y >= log_extent) { return vec3f(0); }
      y = exp(log_y);
    }
    let integral = jet_radio(vec2f(exp(log_x), y), count);
    let normalization = log(spectrum.y) + 1.5 * log_density - 2 * log_frequency;
    return vec3f(exp(normalization + 4 * log_x - logarithm + integral));
  }

  let scale = spectrum.y * density * sqrt(density) / (frequency * frequency);
  let log_q = min(0.0, spectrum.z + log_density + log(width));
  return scale * cooled_spectrum(logarithm, log_q, count);
}
