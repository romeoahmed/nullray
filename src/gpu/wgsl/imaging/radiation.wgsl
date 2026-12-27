@group(0) @binding(2) var<storage, read> blackbody_table: array<vec4f>;

/** A positive emitted frequency is measured in detector units. Negative marks overflow. */
fn observed_temperature(temperature: f32, frequency: f32) -> f32 {
  if (temperature > 3.4e38 * min(1.0, frequency)) { return -1; }
  return temperature / frequency;
}

/**
 * Recover signed linear sRGB at the observed temperature. The regularized
 * table is uniform in log(1 + Θ/T), including the hot limit at its first row.
 * Restore T exp(−Θ/T) once. A cold visible tail is valid darkness.
 */
fn blackbody_radiance(temperature: f32) -> vec4f {
  if (!(temperature >= 0 && temperature <= 3.4e38)) { return vec4f(0); }
  if (temperature < 100) { return vec4f(0, 0, 0, 1); }
  let count = arrayLength(&blackbody_table);
  let u = 21000 / temperature;
  let coordinate = log(1 + u) / log(211.0) * f32(count - 1u);
  let lower = min(u32(coordinate), count - 2u);
  let shape = mix(blackbody_table[lower].rgb, blackbody_table[lower + 1u].rgb, coordinate - f32(lower));
  return vec4f(shape * (temperature * exp(-u)), 1);
}
