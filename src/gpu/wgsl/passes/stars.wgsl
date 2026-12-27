@group(0) @binding(15) var arrivals: texture_2d<f32>;
@group(0) @binding(16) var transmissions: texture_2d<f32>;
@group(0) @binding(17) var domains: texture_2d<i32>;

struct SkyNeighbor {
  // Local Cartesian displacement and validity for diffuse and folded images.
  chord: vec4f,
  // Signed change of great-circle angle and validity for a primary ring.
  arc: vec2f,
}

/** Use only rays on the same source branch. Compare winding before projecting onto the sky. */
fn arrival_neighbor(pixel: vec2i, center: vec4f, domain: vec4i, order: f32) -> SkyNeighbor {
  let size = vec2i(textureDimensions(arrivals));
  if (any(pixel < vec2i(0)) || any(pixel >= size)) { return SkyNeighbor(); }
  let endpoint = textureLoad(arrivals, pixel, 0);
  let turn = order - textureLoad(transmissions, pixel, 0).y;
  if (endpoint.w <= 0 || any(textureLoad(domains, pixel, 0) != domain)
    || abs(turn) > 0.5) { return SkyNeighbor(); }
  let difference = endpoint.xyz - center.xyz;
  // Cartesian derivatives require a short chord. Spherical rays near
  // the first antipode can instead compare unwrapped angles up to π/4.
  let chord = select(vec4f(0), vec4f(difference, 1), dot(difference, difference) <= 0.015625);
  let arc = select(vec2f(0), vec2f(3.141592653589793 * turn, 1), abs(turn) < 0.25);
  return SkyNeighbor(chord, arc);
}

fn arrival_difference(previous: vec4f, next: vec4f) -> vec3f {
  let left = -previous.xyz;
  let right = next.xyz;
  if (next.w > 0 && previous.w > 0) {
    let sum = left + right;
    let change = left - right;
    if (dot(left, right) > 0 && dot(change, change) <= 0.25 * dot(sum, sum)) { return sum / 2; }
    return select(right, left, dot(left, left) < dot(right, right));
  }
  if (next.w > 0) { return right; }
  return left;
}

fn source_projection(d: vec3f, east: vec3f, north: vec3f) -> vec2f {
  return vec2f(dot(d, east), dot(d, north));
}

/** Select a quadratic footprint only within a connected three-by-three source chart. */
fn arrival_fold(
  pixel: vec2i, center: vec4f, domain: vec4i, order: f32, east: vec3f, north: vec3f,
  left: vec4f, right: vec4f, up: vec4f, down: vec4f
) -> StellarFold {
  if (left.w * right.w * up.w * down.w == 0) { return StellarFold(); }
  let xx = source_projection(right.xyz + left.xyz, east, north);
  let yy = source_projection(down.xyz + up.xyz, east, north);
  let curvature2 = dot(xx, xx) + dot(yy, yy);
  if (curvature2 < 5e-14) { return StellarFold(); }
  let x = 0.5 * source_projection(right.xyz - left.xyz, east, north);
  let y = 0.5 * source_projection(down.xyz - up.xyz, east, north);
  let area = x.x * y.y - x.y * y.x;
  if (area * area > 96 * curvature2 * (dot(x, x) + dot(y, y))) { return StellarFold(); }
  let stride = i32(optical_frame.sampling.x);
  let a = arrival_neighbor(pixel + stride * vec2i(1, 1), center, domain, order).chord;
  let b = arrival_neighbor(pixel - stride * vec2i(1, 1), center, domain, order).chord;
  let c = arrival_neighbor(pixel + stride * vec2i(1, -1), center, domain, order).chord;
  let d = arrival_neighbor(pixel - stride * vec2i(1, -1), center, domain, order).chord;
  if (a.w * b.w * c.w * d.w == 0) { return StellarFold(); }
  let xy = 0.25 * source_projection((a.xyz + b.xyz) - (c.xyz + d.xyz), east, north);
  let fold = stellar_fold(x, y, xx, xy, yy);
  if (all(fold.bend == vec2f(0))) { return fold; }
  // A quadratic chart predicts the odd diagonal differences from x and y.
  // Reject a disagreement wider than the source normal to the fold.
  let axis = normalize(fold.along);
  let normal = vec2f(-axis.y, axis.x);
  let plus = 0.5 * source_projection(a.xyz - b.xyz, east, north) - (x + y);
  let minus = 0.5 * source_projection(c.xyz - d.xyz, east, north) - (x - y);
  if (max(abs(dot(normal, plus)), abs(dot(normal, minus))) > stellar_sigma) { return StellarFold(); }
  return fold;
}

/**
 * A spherical primary ring sweeps π from detector to sky. Retain a
 * neighboring quarter turn on each side. Within this interval the
 * signed angular increment is single-valued even at exact alignment.
 */
struct RingStencil {
  slope: vec2f,
  laplacian: f32,
  centered: bool,
}

fn primary_stencil(order: f32, left: vec2f, right: vec2f, up: vec2f, down: vec2f) -> RingStencil {
  let counts = vec2f(left.y + right.y, up.y + down.y);
  if (abs(order - 1) >= 0.25 || any(counts == vec2f(0))) { return RingStencil(); }
  let slope = vec2f(right.x - left.x, down.x - up.x) / counts;
  return RingStencil(slope, (left.x + right.x) + (up.x + down.x), all(counts == vec2f(2)));
}

/** Pull a launch covector derivative back through normalization and the raster axes. */
fn detector_gradient(local: vec3f, dual: vec4f, amount: f32) -> vec2f {
  let normal = (transpose(optical_frame.launch) * dual).yzw;
  let response = normal - local * dot(local, normal);
  return amount * vec2f(-dot(response, optical_frame.right.xyz), dot(response, optical_frame.up.xyz));
}

/**
 * The detector direction supplies a plane for integrating near-axis arcs.
 * At exact radial launch the choice of transverse axis is arbitrary.
 */
fn projected_beam(id: vec2u, pixel_angle: f32, clip_shadow: bool) -> StellarBeam {
  let lens = detector_vector(detector_coordinate(id));
  let local = normalize(lens);
  let orbit = optical_frame.launch * vec4f(1, -local);
  let norm = length(orbit.zw);
  var normal = vec2f(0, 1);
  var beam: StellarBeam;
  if (norm > 0) {
    normal = vec2f(-orbit.w, orbit.z) / norm;
    let scale = pixel_angle / (norm * length(lens));
    let rotation = detector_gradient(local, vec4f(0, 0, normal), scale);
    beam.x.y = rotation.x;
    beam.y.y = rotation.y;
  }
  beam.north = normal.x * optical_frame.polar.xyz + normal.y * optical_frame.azimuthal.xyz;
  if (clip_shadow) { beam.excluded = shadow_mask(lens, orbit, pixel_angle); }
  return beam;
}

/** Differentiate the orbital plane at launch. A zero pole keeps the ordinary source chart. */
fn spherical_beam(
  id: vec2u, n: vec3f, dx: vec3f, dy: vec3f, pixel_angle: f32, ring: RingStencil, connected: bool
) -> StellarBeam {
  let axis = optical_frame.direction.xyz;
  let slope2 = dot(ring.slope, ring.slope);
  // Keep the same chart across both images. A pixel whose own footprint
  // misses the axis can still see one of the two images of an offset star.
  let primary = slope2 > 0;
  if (!primary) {
    let reach = stellar_limit * (stellar_sigma + stellar_psf * sqrt(dot(dx, dx) + dot(dy, dy)));
    if (!connected || length(cross(axis, n)) > reach || reach > 0.5) { return StellarBeam(); }
  }
  let lens = detector_vector(detector_coordinate(id));
  let local = normalize(lens);
  // The same transverse covectors as the orbit retain tiny impact
  // parameters even when the Cartesian momentum rounds to a radial ray.
  let orbit = optical_frame.launch * vec4f(1, -local);
  let transverse = orbit.zw;
  let norm = length(transverse);
  if (!(norm > 0)) { return StellarBeam(); }
  let pole_normal = vec2f(-transverse.y, transverse.x) / norm;
  let north = pole_normal.x * optical_frame.polar.xyz + pole_normal.y * optical_frame.azimuthal.xyz;
  let tangent = cross(north, axis);
  // Differentiate the argument of (pθ, L/sin θ) through the detector map.
  let rotation = detector_gradient(local, vec4f(0, 0, pole_normal), pixel_angle / (norm * length(lens)));
  // Keep the four-sigma plane rotation within one radian. The query
  // bound uses monotonicity of ω/(1 + (ω cos θ)²) on this interval.
  if (!(stellar_limit * stellar_psf * length(rotation) <= 1)) { return StellarBeam(); }
  let pole = normalize(vec2f(dot(n, tangent), dot(n, axis)));
  let east = pole.y * tangent - pole.x * axis;
  let center = pole.x * tangent + pole.y * axis;
  var slope = select(vec2f(dot(dx, east), dot(dy, east)), ring.slope, primary);
  var curvature = 0.0;
  var beam: StellarBeam;
  if (primary && ring.centered && slope2 > stellar_sigma * stellar_sigma) {
    // For a centered radial lens, ∇²θ = θ″ + θ′/ρ. The determinant
    // removes the polar coordinate term −θ′/ρ in downward raster y.
    // On an oblique detector this is a local circular approximation.
    let second = ring.laplacian + slope.x * rotation.y - slope.y * rotation.x;
    // A centered difference of u(D) = D/(1 − βD) overestimates the
    // local derivative by 1/(1 − (β|g|)²). The measured curvature
    // underestimates β by the reciprocal. Limit |βg| to 1/2 in this
    // correction, where the adjacent samples stay clear of its pole.
    let measured = 0.5 * second / slope2;
    let factor = max(0.75, 1 - measured * measured * slope2);
    slope *= factor;
    curvature = measured / factor;
  }
  beam.n = center;
  beam.east = east;
  beam.north = north;
  beam.x = vec2f(slope.x, rotation.x);
  beam.y = vec2f(slope.y, rotation.y);
  beam.pole = pole;
  beam.curvature = curvature;
  return beam;
}

@group(0) @binding(8) var foreground: texture_2d<f32>;

/**
 * The unpolarized sky changes only I. Q and U keep their foreground precision,
 * even if the total intensity needs a larger exponent. A missing contribution
 * invalidates the entire ray.
 */
fn add_sky(pixel: vec2i, base: vec4f, background: vec4f) {
  let light = base.rgb * exp2(base.a - 1) + background.rgb;
  let m = abs(light);
  if (!(background.a > 0) || !all(m < vec3f(3.4e38))) {
    store_stokes(pixel, vec4f(0), vec3f(0), vec3f(0));
    return;
  }
  let exponent = max(base.a - 1, storage_exponent(max(max(m.x, m.y), m.z)));
  textureStore(stokes_image, pixel, 0, vec4f(light * exp2(-exponent), 1 + exponent));
}

// Each job owns one texel. The indirect dispatch reads the final count
// only after every producer has finished writing the shared queue.
struct StellarJob {
  beam: StellarBeam,
  pixel: vec2i,
  energy: f32,
  gain: f32,
  diffuse: vec3f,
}
@group(0) @binding(22) var<storage, read_write> jobs: array<StellarJob>;
@group(0) @binding(23) var<storage, read_write> pending: atomic<u32>;

fn stellar_axis() -> StellarAxis {
  let tail = vec3f(optical_frame.right.w, optical_frame.up.w, optical_frame.forward.w);
  return StellarAxis(optical_frame.direction.xyz, tail);
}

struct SkySample {
  diffuse: vec4f,
  beam: StellarBeam,
}

/** Filter diffuse light only on arriving rays. Construct a local beam
 * when the geometry has no catalogue projection. */
fn sky_sample(id: vec2u, arrival: vec4f, order: f32, pixel_angle: f32) -> SkySample {
  let pixel = vec2i(id);
  let n = normalize(arrival.xyz);
  var axis = vec3f(0, 0, 1);
  if (abs(n.z) > 0.9) { axis = vec3f(0, 1, 0); }
  let east = normalize(cross(axis, n));
  let north = cross(n, east);
  let domain = textureLoad(domains, pixel, 0);
  // Compare only neighbors with the same subpixel offset.
  let stride = i32(optical_frame.sampling.x);
  let left = arrival_neighbor(pixel - stride * vec2i(1, 0), arrival, domain, order);
  let right = arrival_neighbor(pixel + stride * vec2i(1, 0), arrival, domain, order);
  let up = arrival_neighbor(pixel - stride * vec2i(0, 1), arrival, domain, order);
  let down = arrival_neighbor(pixel + stride * vec2i(0, 1), arrival, domain, order);
  var dx = arrival_difference(left.chord, right.chord);
  var dy = arrival_difference(up.chord, down.chord);
  // Isolated source pixels use the unlensed detector footprint; this is an explicit boundary approximation.
  if (dot(dx, dx) == 0) { dx = east * pixel_angle; }
  if (dot(dy, dy) == 0) { dy = north * pixel_angle; }
  var total = vec3f(0);
  let coefficients = textureSampleGrad(sky_spectra, sky_sampler, n, dx, dy).rgb / 1024;
  let temperatures = vec3f(4500, 6500, 12000);
  for (var population = 0u; population < 3u; population++) {
    let spectrum = blackbody_radiance(observed_temperature(temperatures[population], arrival.w));
    if (spectrum.a == 0) { return SkySample(); }
    total += coefficients[population] * spectrum.rgb;
  }
  var beam: StellarBeam;
  if (optical_frame.deflection.x <= 0) {
    if (optical_frame.space.x == 0) {
      let ring = primary_stencil(order, left.arc, right.arc, up.arc, down.arc);
      let connected = (left.chord.w + right.chord.w) * (up.chord.w + down.chord.w) > 0;
      beam = spherical_beam(id, n, dx, dy, pixel_angle, ring, connected);
    }
    if (all(beam.pole == vec2f(0))) {
      let fold = arrival_fold(pixel, arrival, domain, order, east, north,
                              left.chord, right.chord, up.chord, down.chord);
      beam.n = n;
      beam.east = east;
      beam.north = north;
      beam.x = source_projection(dx, east, north);
      beam.y = source_projection(dy, east, north);
      beam.fold = fold;
    }
  }
  return SkySample(vec4f(total, 1), beam);
}

/** Add diffuse and catalogue light without altering the central ray's domain. */
@compute @workgroup_size(8, 8)
fn composite_stars(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(stokes_image);
  if (any(id.xy >= size)) { return; }
  let pixel = vec2i(id.xy);
  let base = textureLoad(foreground, pixel, 0);
  let arrival = textureLoad(arrivals, pixel, 0);
  let transfer = textureLoad(transmissions, pixel, 0);
  let projected_sky = optical_frame.deflection.x > 0;
  // The vacuum reference has no foreground absorption. The detector can
  // spread a projected star onto the dark side of the limb. An unresolved
  // site still has zero weight, and its central ray never supplies sky data.
  let unobscured = projected_sky && optical_frame.sampling.w == 5;
  let throughput = select(transfer.x, source_light(optical_frame.block), unobscured);
  if (base.a == 0 || throughput == 0) {
    textureStore(stokes_image, pixel, 0, base);
    return;
  }
  let gain = optical_frame.appearance.w * throughput;
  let pixel_angle = 2 * optical_frame.sampling.z / optical_frame.raster.y;
  var total = vec3f(0);
  var beam: StellarBeam;
  if (arrival.w > 0) {
    let sample = sky_sample(id.xy, arrival, transfer.y, pixel_angle);
    if (sample.diffuse.a == 0) { add_sky(pixel, base, vec4f(0)); return; }
    total = sample.diffuse.rgb;
    beam = sample.beam;
  }
  var list: Neighborhood;
  var cooperative: bool;
  if (projected_sky) {
    list = neighborhood(id.xy);
    if (list.count == 0u) { add_sky(pixel, base, vec4f(gain * total, 1)); return; }
    beam = projected_beam(id.xy, pixel_angle, !unobscured);
    cooperative = list.count > 2048u;
  } else {
    cooperative = abs(beam.x.x * beam.y.y - beam.x.y * beam.y.x) > 1.0 / 128.0;
  }
  // A crowded cell or wide footprint may visit thousands of sources.
  // This branch only selects a schedule. Both paths use the same PSF.
  if (cooperative) {
    let index = atomicAdd(&pending, 1u);
    if (index < arrayLength(&jobs)) {
      jobs[index] = StellarJob(beam, pixel, arrival.w, gain, total);
      return;
    }
    // Failed reservations never reduce the final count below capacity.
    // Evaluate this pixel here, in the ordinary catalogue order.
    atomicSub(&pending, 1u);
  }
  var stellar: vec4f;
  if (projected_sky) {
    let single = projected_stars(list, beam, stellar_axis(), 0u, 1u);
    stellar = vec4f(single.sum.high + single.sum.low, f32(single.valid));
  } else {
    stellar = stellar_radiance(beam, arrival.w, stellar_axis());
  }
  if (stellar.a == 0) { add_sky(pixel, base, vec4f(0)); return; }
  total += stellar.rgb;
  add_sky(pixel, base, vec4f(gain * total, 1));
}

// Same group size and catalogue limit as physics/stars.ts. Each mask
// describes 32 groups, with one writer per word and no subgroup assumptions.
const stellar_workers = 64u;
const stellar_mask_bits = stellar_workers * 32u;
const stellar_mask_words = (200000u + stellar_mask_bits - 1u) / stellar_mask_bits;
var<workgroup> masks: array<u32, stellar_mask_words>;
var<workgroup> partials: array<StellarPartial, stellar_workers>;

/** Test all group boxes in parallel, then read contiguous stars for each surviving group. */
fn wide_stars(job: StellarJob, worker: u32) -> StellarPartial {
  let beam = job.beam;
  let axis = stellar_axis();
  let bounds = stellar_bounds(beam, axis);
  let boxes = stellar_tree_size();
  let first = boxes / 2u;
  let count = arrayLength(&stars) - boxes;
  let words = (count + 31u) / 32u;
  // Transpose the mask so adjacent workers read neighboring boxes.
  for (var column = worker; column < words; column += stellar_workers) {
    var bits = 0u;
    for (var i = 0u; i < 32u; i++) {
      let group = column + words * i;
      if (group >= count) { break; }
      if (intersects_stars(bounds, stars[boxes + group])) { bits |= 1u << i; }
    }
    masks[column] = bits;
  }
  workgroupBarrier();
  var total: StellarSum;
  for (var column = 0u; column < words; column++) {
    var bits = masks[column];
    while (bits != 0u) {
      let group = column + words * firstTrailingBit(bits);
      bits &= bits - 1u;
      let index = first + group * stellar_workers + worker;
      if (index >= boxes) { continue; }
      let contribution = stellar_sample(stars[index], beam, job.energy, axis, bounds);
      if (contribution.a == 0) { return StellarPartial(); }
      total = add_starlight(total, contribution.rgb);
    }
  }
  return StellarPartial(total, true);
}

/** Reduce one wide footprint in worker order. Any unsupported spectrum invalidates the ray. */
@compute @workgroup_size(stellar_workers)
fn resolve_stars(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) worker: u32) {
  let job = jobs[group.x];
  if (optical_frame.deflection.x > 0) {
    let list = neighborhood(vec2u(job.pixel));
    partials[worker] = projected_stars(list, job.beam, stellar_axis(), worker, stellar_workers);
  } else {
    partials[worker] = wide_stars(job, worker);
  }
  workgroupBarrier();
  if (worker != 0u) { return; }
  let base = textureLoad(foreground, job.pixel, 0);
  var total: StellarSum;
  for (var i = 0u; i < stellar_workers; i++) {
    let part = partials[i];
    if (!part.valid) { add_sky(job.pixel, base, vec4f(0)); return; }
    total = add_starlight(total, part.sum.high);
    total.low += part.sum.low;
  }
  add_sky(job.pixel, base, vec4f(job.gain * (job.diffuse + (total.high + total.low)), 1));
}
