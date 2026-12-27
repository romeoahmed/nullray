// Layer order is I, Q, U in both the interleaved batch and its accumulated mean.
@group(0) @binding(0) var batch: texture_2d_array<f32>;
@group(0) @binding(1) var history: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(3) var prior: texture_2d_array<f32>;

struct SampleRegion {
  // Destination x/y, first sample index and interleaved batch side.
  destination: vec4u,
  // Input offset excluding the stellar halo, followed by the core width and height.
  source: vec4u,
}
@group(0) @binding(2) var<uniform> region: SampleRegion;

/**
 * One owner per texel. All signed components use one sample index and validity.
 * RGB stores means including zeros for missing light. Spare Q/U alpha lanes
 * count extended and missing samples as exact integers.
 */
@compute @workgroup_size(8, 8)
fn accumulate(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= region.source.zw)) { return; }
  let dst = vec2i(id.xy + region.destination.xy);
  let first = region.destination.z;
  let side = region.destination.w;
  let origin = (id.xy + region.source.xy) * side;
  var i = vec3f(0);
  var q = vec3f(0);
  var u = vec3f(0);
  var missing = 0.0;
  var extended = 0.0;
  if (first > 0u) {
    let old_q = textureLoad(prior, id.xy, 1, 0);
    let old_u = textureLoad(prior, id.xy, 2, 0);
    i = textureLoad(prior, id.xy, 0, 0).rgb;
    q = old_q.rgb;
    u = old_u.rgb;
    extended = old_q.a;
    missing = old_u.a;
  }
  // Keep each update in the original quadrature order. Missing samples
  // contribute zero to all components and still increase the denominator.
  for (var j = 0u; j < side * side; j++) {
    let src = vec2i(origin + vec2u(j % side, j / side));
    let sample = textureLoad(batch, src, 0, 0);
    missing += f32(sample.a == 0);
    extended += f32(sample.a > 1);
    let linear = textureLoad(batch, src, 1, 0);
    let scale = select(0.0, exp2(max(sample.a - 1, 0.0)), sample.a > 0);
    let polarized = select(0.0, exp2(max(linear.a - 1, 0.0)), sample.a > 0);
    let count = f32(first + j + 1u);
    i += (sample.rgb * scale - i) / count;
    q += (linear.rgb * polarized - q) / count;
    u += (textureLoad(batch, src, 2, 0).rgb * polarized - u) / count;
  }
  let count = f32(first + side * side);
  textureStore(history, dst, 0, vec4f(i, 1 - missing / count));
  textureStore(history, dst, 1, vec4f(q, extended));
  textureStore(history, dst, 2, vec4f(u, missing));
}
