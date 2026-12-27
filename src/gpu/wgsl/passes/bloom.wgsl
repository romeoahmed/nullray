@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var detail: texture_2d<f32>;
@group(0) @binding(2) var<uniform> detail_weight: f32;

/** Restore extended live samples before any filtering. Linear histories have α ≤ 1. */
fn light(p: vec2i) -> vec3f {
  let sample = textureLoad(source, p, 0);
  if (sample.a > 1) { return sample.rgb * exp2(sample.a - 1); }
  return sample.rgb;
}

/** Exact four-tap weights for linear sampling followed by the [1,2,1]/4 tent. */
fn weights(f: f32) -> vec4f {
  return vec4f(1 - f, 2 - f, 1 + f, f) * 0.25;
}

fn row(x: vec4i, y: i32, w: vec4f) -> vec3f {
  return w.x * light(vec2i(x.x, y)) + w.y * light(vec2i(x.y, y))
    + w.z * light(vec2i(x.z, y)) + w.w * light(vec2i(x.w, y));
}

/**
 * Downsampling creates the detail image. Upsampling mixes it with the
 * filtered coarser level in a separate destination.
 */
@compute @workgroup_size(8, 8)
fn filter_level(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(destination);
  if (any(id.xy >= size)) { return; }
  let prior = textureDimensions(source);
  let location = (vec2f(id.xy) + 0.5) * vec2f(prior) / vec2f(size) - 0.5;
  let base = vec2i(floor(location));
  let phase = fract(location);
  let offsets = vec4i(-1, 0, 1, 2);
  let x = clamp(base.x + offsets, vec4i(0), vec4i(i32(prior.x) - 1));
  let y = clamp(base.y + offsets, vec4i(0), vec4i(i32(prior.y) - 1));
  let wx = weights(phase.x);
  let wy = weights(phase.y);
  var rgb = wy.x * row(x, y.x, wx) + wy.y * row(x, y.y, wx)
    + wy.z * row(x, y.z, wx) + wy.w * row(x, y.w, wx);
  if (any(prior < size)) {
    rgb = mix(rgb, textureLoad(detail, id.xy, 0).rgb, detail_weight);
  }
  textureStore(destination, id.xy, vec4f(rgb, 1));
}
