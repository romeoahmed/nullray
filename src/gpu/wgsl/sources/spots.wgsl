/**
 * Normalize the PSF over escaping lattice sites. In a seven-by-seven
 * neighborhood |δlens| ≤ 3√2 pixel_angle. Homogenizing the lens adds a
 * factor √2. The Lorentz rows give norms ≤ √2(R + |J₀|) and √2 E₀.
 * A margin of 9 times their weighted sum therefore encloses the shadow.
 */
fn shadow_mask(lens: vec3f, orbit: vec4f, pixel_angle: f32) -> vec2u {
  let u = optical_frame.launch[0];
  let bound = optical_frame.position.w + length(u.zw) + sqrt(27.0) * u.x;
  let margin = length(lens) * (length(orbit.zw) - sqrt(27.0) * orbit.x);
  if (margin > 9 * pixel_angle * bound) { return vec2u(0); }
  var mask = vec2u(0);
  for (var y = 0u; y < 7u; y++) {
    let row = lens - (f32(y) - 3) * pixel_angle * optical_frame.up.xyz;
    for (var x = 0u; x < 7u; x++) {
      let ray = row + (f32(x) - 3) * pixel_angle * optical_frame.right.xyz;
      let p = optical_frame.launch * vec4f(length(ray), -ray);
      if (p.y > 0 && dot(p.zw, p.zw) <= 27 * p.x * p.x) {
        mask[x >> 2u] |= 1u << (4 * y + (x & 3u));
      }
    }
  }
  // The central ray actually escaped. Its trace takes precedence over
  // any disagreement from rounding the impact parameter near the limb.
  mask.x &= ~(1u << 15u);
  return mask;
}

/** A three-by-three neighborhood and the list of images with larger support. */
struct Neighborhood {
  pixel: vec2f,
  start: array<u32, 10>,
  size: array<u32, 10>,
  bins: u32,
  count: u32,
}

fn neighborhood(id: vec2u) -> Neighborhood {
  var list: Neighborhood;
  list.pixel = detector_coordinate(id) * optical_frame.raster.y;
  let center = cell_at(list.pixel);
  for (var k = 0u; k < 10u; k++) {
    var key = global_cell;
    if (k < 9u) {
      let offset = vec2i(i32(k % 3u) - 1, i32(k / 3u) - 1);
      key = cell_key(center + offset);
    }
    let size = atomicLoad(&grid.count[key]);
    if (size == 0) { continue; }
    list.start[list.bins] = grid.start[key];
    list.size[list.bins] = size;
    list.bins++;
    list.count += size;
  }
  return list;
}

/**
 * Convolve an extended stellar image with the detector. Use the same
 * projected area as the cached color. Only the normalized shape changes.
 */
fn spot_profile(
  source: StellarNode, axis: StellarAxis, order: u32, delta: vec2f, mask: vec2u
) -> f32 {
  let image = stellar_image(star_plane(source, axis), order);
  let x = stellar_sigma * image.radial;
  let y = stellar_sigma * image.transverse;
  let p = detector_variance;
  let area = x.x * y.y - x.y * y.x;
  let det = p * (p + dot(x, x) + dot(y, y)) + area * area;
  let u = vec2f(x.y, -x.x);
  let v = vec2f(y.y, -y.x);
  let normal = (p * delta + u * dot(delta, u) + v * dot(delta, v)) / det;
  let squared = dot(delta, normal);
  if (squared > stellar_limit * stellar_limit) { return 0; }
  return p * inverseSqrt(det) * exp(-0.5 * squared) * edge_gain(p * normal, mask);
}

/** Distribute consecutive records across workers, carrying the stride across cell boundaries. */
fn projected_stars(
  list: Neighborhood, beam: StellarBeam, axis: StellarAxis, worker: u32, stride: u32
) -> StellarPartial {
  var total: StellarSum;
  var offset = worker;
  for (var j = 0u; j < list.bins; j++) {
    let size = list.size[j];
    while (offset < size) {
      let spot = grid.entries[list.start[j] + offset];
      offset += stride;
      let delta = spot.center - list.pixel;
      let distance = dot(delta, delta);
      var weight: f32;
      if ((spot.code & (extended_image | polar_image)) != 0) {
        let id = spot.code & ~image_flags;
        let source = stars[stellar_tree_size() / 2u + id / 4u];
        if ((spot.code & polar_image) != 0) {
          let light = polar_images(source, axis, beam, list.pixel);
          if (light.a == 0) { return StellarPartial(); }
          total = add_starlight(total, light.rgb);
          continue;
        }
        weight = spot_profile(source, axis, id % 4u, delta, beam.excluded);
      } else {
        if (distance > stellar_limit * stellar_limit * detector_variance) { continue; }
        weight = exp((-0.5 / detector_variance) * distance) * edge_gain(delta, beam.excluded);
      }
      if (weight > 0 && (spot.code & unsupported_image) != 0) { return StellarPartial(); }
      total = add_starlight(total, vec3f(spot.rg, spot.b) * weight);
    }
    offset -= size;
  }
  return StellarPartial(total, true);
}
