@group(0) @binding(0) var stokes: texture_2d_array<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> measurement: vec3f;

/** Analyze already accumulated Stokes radiance; no ray or source evaluation occurs here. */
@compute @workgroup_size(8, 8)
fn measure(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(stokes))) { return; }
  let pixel = vec2i(id.xy);
  let intensity = textureLoad(stokes, pixel, 0, 0);
  let polarized = textureLoad(stokes, pixel, 1, 0);
  // I may carry a larger exponent than the foreground Q/U. Restore them
  // independently. History alpha is coverage in [0, 1] and never an exponent.
  var scale = vec2f(1);
  if (intensity.a > 1) { scale = exp2(vec2f(intensity.a, polarized.a) - 1); }
  let i = intensity.rgb * scale.x;
  let q = polarized.rgb * scale.y;
  let u = textureLoad(stokes, pixel, 2, 0).rgb * scale.y;
  let coverage = min(intensity.a, 1.0);
  var color = vec3f(0);
  if (measurement.z == 1) {
    color = 0.5 * i + 0.5 * measurement.x * q + 0.5 * measurement.y * u;
  } else {
    let luminance = vec3f(0.2126, 0.7152, 0.0722);
    let total = dot(luminance, i);
    if (total > 0) {
      let linear = vec2f(dot(luminance, q), dot(luminance, u)) / total;
      let degree = length(linear);
      if (measurement.z == 2) { color = vec3f(degree); }
      else if (degree > 0) {
        let phase = atan2(linear.y, linear.x);
        color = degree * (0.5 + 0.5 * cos(phase + vec3f(0, -2.0943951, 2.0943951)));
      }
    }
    // As in the optical diagnostics, missing samples contribute zero color.
    color *= coverage;
  }
  textureStore(output_image, pixel, vec4f(color, coverage));
}
