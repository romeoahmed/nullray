@group(0) @binding(0) var history: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> counts: array<vec4u>;
var<workgroup> totals: array<atomic<u32>, 4>;

/** Most pixels need no atomic update. Workgroup memory starts at zero. */
@compute @workgroup_size(16, 16)
fn coverage(@builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_index) local: u32,
  @builtin(workgroup_id) group: vec3u) {
  let size = textureDimensions(history);
  if (all(id.xy < size)) {
    let failed = u32(textureLoad(history, id.xy, 2, 0).a);
    let extended = u32(textureLoad(history, id.xy, 1, 0).a);
    if (failed > 0u) {
      atomicAdd(&totals[0], 1u);
      atomicAdd(&totals[1], failed);
    }
    if (extended > 0u) {
      atomicAdd(&totals[2], 1u);
      atomicAdd(&totals[3], extended);
    }
  }
  workgroupBarrier();
  if (local == 0u) {
    counts[group.y * ((size.x + 15u) / 16u) + group.x] = vec4u(
      atomicLoad(&totals[0]), atomicLoad(&totals[1]), atomicLoad(&totals[2]), atomicLoad(&totals[3]));
  }
}
