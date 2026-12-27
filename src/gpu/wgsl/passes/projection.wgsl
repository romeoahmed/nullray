/**
 * The grid wraps every 256 cells per axis. A collision only adds candidates.
 * Test the actual detector distance after lookup. The final cell holds
 * polar arcs and any resolved image wider than the local search.
 */
const global_cell = 256u * 256u;
const cell_count = global_cell + 1u;
const cell_width = 3.0;
const polar_image = 0x80000000u;
const global_image = 0x40000000u;
const extended_image = 0x20000000u;
const unsupported_image = 0x10000000u;
const image_flags = 0xf0000000u;
const absent_image = 0xffffffffu;

struct Spot {
  center: vec2f,
  rg: vec2f,
  b: f32,
  // Status bits and a local rank during projection, then the original image index.
  code: u32,
}
struct SkyGrid {
  count: array<atomic<u32>, cell_count>,
  start: array<u32, cell_count>,
  total: atomic<u32>,
  entries: array<Spot>,
}
@group(0) @binding(24) var<storage, read_write> grid: SkyGrid;
@group(0) @binding(25) var<storage, read_write> projected: array<Spot>;

fn cell_at(pixel: vec2f) -> vec2i {
  return vec2i(floor(pixel / cell_width));
}

fn cell_key(cell: vec2i) -> u32 {
  return (u32(cell.x) & 255u) | ((u32(cell.y) & 255u) << 8u);
}

fn image_cell(spot: Spot) -> u32 {
  if ((spot.code & global_image) != 0) { return global_cell; }
  return cell_key(cell_at(spot.center));
}

fn insert_image(index: u32, image: Spot) {
  let rank = atomicAdd(&grid.count[image_cell(image)], 1u);
  var spot = image;
  spot.code |= rank;
  projected[index] = spot;
}

struct SourcePlane {
  tangent: vec2f,
  sine: f32,
  cosine: f32,
  sweep: f32,
  // Retain π − ζ independently of ζ near the antipode.
  offset: f32,
}

fn star_plane(star: StellarNode, axis: StellarAxis) -> SourcePlane {
  let z = dot(star.lower.xyz, axis.direction);
  let delta = stellar_separation(star, axis, select(1.0, -1.0, z < 0));
  let v = vec2f(dot(delta, optical_frame.polar.xyz), dot(delta, optical_frame.azimuthal.xyz));
  let sine = length(v);
  var direction = vec2f(1, 0);
  if (sine > 0) { direction = v / sine; }
  return SourcePlane(direction, sine, z, atan2(sine, z), atan2(sine, -z));
}

struct StellarImage {
  center: vec2f,
  radial: vec2f,
  transverse: vec2f,
  energy: f32,
}

/** Enumerate ζ, 2π − ζ, 2π + ζ and 4π − ζ. Orient each orbital plane at launch. */
fn stellar_image(source: SourcePlane, order: u32) -> StellarImage {
  let positive = (order & 1u) != 0;
  let sign = select(-1.0, 1.0, positive);
  let turn = f32(order >> 1u) * full_turn;
  let sweep = turn + select(source.sweep, full_turn - source.sweep, positive);
  let angle = arrival_angle(sweep, turn + sign * source.offset);
  let plane = image_plane(sign * source.tangent, angle);
  // The direct outward image is regular at ζ = 0. Its angular ratio
  // tends to the radial slope there, by spherical symmetry.
  var stretch = angle.slope;
  if (source.sine > 0) { stretch = angle.sine / source.sine; }
  if (!reaches_detector(plane, stretch)) { return StellarImage(); }
  let image = project_arrival(plane);
  return StellarImage(image.center, image.radial, stretch * image.transverse, image.energy);
}

/**
 * Count images per cell and save local ranks. The host clears the grid
 * header once per distinct view. Every source owns four scratch records.
 */
@compute @workgroup_size(64)
fn project_stars(@builtin(global_invocation_id) id: vec3u) {
  let end = stellar_tree_size();
  let leaf = end / 2u + id.x;
  if (leaf >= end) { return; }
  let star = stars[leaf];
  let base = id.x * 4u;
  for (var j = 0u; j < 4u; j++) { projected[base + j].code = absent_image; }
  if (star.upper.x == 0) { return; }
  let source = star_plane(star, stellar_axis());
  var count = 4u;
  if (source.sine < 1.0 / 1024.0) {
    // Condition the common ring on each ray instead of choosing a
    // singular orbital plane here. Keep the outward image if present.
    insert_image(base + 1u, Spot(vec2f(0), vec2f(0), 0, polar_image | global_image));
    count = select(0u, 1u, source.cosine > 0);
  }
  for (var j = 0u; j < count; j++) {
    let image = stellar_image(source, j);
    if (image.energy == 0) { continue; }
    let x = image.radial;
    let y = image.transverse;
    let variance = source_variance * (dot(x, x) + dot(y, y));
    let radius = stellar_limit * sqrt(detector_variance + variance);
    if (any(abs(image.center) > optical_frame.raster.xy / 2 + radius)) { continue; }
    let color = blackbody_radiance(observed_temperature(star.upper.y, image.energy));
    let area = abs(x.x * y.y - x.y * y.x);
    let light = color.rgb * (star.upper.x * area / detector_area);
    var code = select(unsupported_image, 0u, color.a > 0);
    if (variance > 0.02 * 0.02) { code |= extended_image; }
    if (radius > cell_width) { code |= global_image; }
    insert_image(base + j, Spot(image.center, light.rg, light.b, code));
  }
}

/** Disjoint reservations fit because each scratch record contributes to at most one cell. */
@compute @workgroup_size(64)
fn reserve_cells(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= cell_count) { return; }
  let size = atomicLoad(&grid.count[id.x]);
  if (size > 0) { grid.start[id.x] = atomicAdd(&grid.total, size); }
}

/** Place complete records in cell order for contiguous reads throughout the exposure. */
@compute @workgroup_size(64)
fn scatter_stars(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&projected)) { return; }
  var spot = projected[id.x];
  if (spot.code == absent_image) { return; }
  let slot = grid.start[image_cell(spot)] + (spot.code & ~image_flags);
  spot.code = (spot.code & image_flags) | id.x;
  grid.entries[slot] = spot;
}
