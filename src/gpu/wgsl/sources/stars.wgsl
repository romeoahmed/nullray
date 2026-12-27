/**
 * Branches pack (lower, escape) and (upper, child). Sorted leaves pack
 * (direction, −escape) and (coefficient, temperature, direction tail).
 * The final records bound consecutive groups of leaves.
 */
struct StellarNode {
  lower: vec4f,
  upper: vec4f,
}
@group(0) @binding(18) var<storage, read> stars: array<StellarNode>;

// Ordinary increments are tangent components per pixel. In a spherical
// caustic chart they carry (great-circle angle, orbital-plane rotation).
struct StellarBeam {
  n: vec3f,
  east: vec3f,
  north: vec3f,
  x: vec2f,
  y: vec2f,
  pole: vec2f,
  // Radial second derivative divided by twice the squared angular slope.
  curvature: f32,
  fold: StellarFold,
  // Excluded detector samples in a seven-by-seven footprint.
  excluded: vec2u,
}

struct StellarAxis {
  direction: vec3f,
  tail: vec3f,
}

// Undo the tangent-plane reflection in directionTail without choosing
// an azimuth at a pole. Only the spherical caustic needs the low term.
fn stellar_tail(n: vec3f, tail: vec2f) -> vec3f {
  let v = vec3f(n.xy, n.z + select(1.0, -1.0, n.z < 0));
  return vec3f(tail, 0) - v * (dot(n.xy, tail) / (1 + abs(n.z)));
}

/** Observe the rounded f32 lanes before recovering a small difference.
 * As in shell_round, the exponent check explicitly flushes subnormals. */
fn stellar_round(x: vec3f) -> vec3f {
  return select(vec3f(0), x, (bitcast<vec3u>(x) & vec3u(0x7f800000u)) != vec3u(0));
}

struct StellarSum {
  high: vec3f,
  low: vec3f,
}

/** Keep both terms across the workgroup barrier. One unsupported
 * spectrum invalidates the entire partition. */
struct StellarPartial {
  sum: StellarSum,
  valid: bool,
}

/** Accumulate a FastTwoSum residual for each channel. A faint image can
 * be smaller than one ulp of the brightest source in the footprint. */
fn add_starlight(sum: StellarSum, light: vec3f) -> StellarSum {
  let brighter = abs(sum.high) >= abs(light);
  let large = select(light, sum.high, brighter);
  let small = select(sum.high, light, brighter);
  let high = stellar_round(large + small);
  let error = stellar_round(stellar_round(large - high) + small);
  return StellarSum(high, sum.low + error);
}

/** A signed separation from the nearer pole, including both stored direction tails. */
fn stellar_separation(entry: StellarNode, axis: StellarAxis, side: f32) -> vec3f {
  let source = entry.lower.xyz;
  let high = source - side * axis.direction;
  // Observe the rounded subtraction before adding either tail. Reassociation
  // with a unit direction would discard the sub-ulp angular separation.
  let difference = stellar_round(high);
  return difference + (stellar_tail(source, entry.upper.zw) - side * axis.tail);
}

/** Normalized Gaussian response on the tangent plane. */
fn linear_weight(x: vec2f, y: vec2f, offset: vec2f) -> f32 {
  let p = stellar_psf * stellar_psf;
  let s = stellar_sigma * stellar_sigma;
  // det and adjugate in sums of squares retain nearly rank-one footprints.
  let area = x.x * y.y - x.y * y.x;
  let determinant = p * p * area * area + s * p * (dot(x, x) + dot(y, y)) + s * s;
  let perpendicular = vec2f(dot(offset, vec2f(x.y, -x.x)), dot(offset, vec2f(y.y, -y.x)));
  let squared = (p * dot(perpendicular, perpendicular) + s * dot(offset, offset)) / determinant;
  if (squared > stellar_limit * stellar_limit) { return 0; }
  return exp(-0.5 * squared) / (6.283185307179586 * sqrt(determinant));
}

struct StellarBounds {
  lower: vec3f,
  upper: vec3f,
  origin: vec3f,
  normal: vec3f,
  tilt: vec3f,
  span: vec3f,
  threshold: f32,
}

/** Use identical support for a single tree traversal and a whole workgroup. */
fn stellar_bounds(beam: StellarBeam, axis: StellarAxis) -> StellarBounds {
  let n = beam.n;
  let east = beam.east;
  let north = beam.north;
  let x = beam.x;
  let y = beam.y;
  let polar = any(beam.pole != vec2f(0));
  let nonlinear = any(beam.fold.bend != vec2f(0));
  var extent: vec3f;
  var radius2: f32;
  // A second bound clips long, thin beams oblique to the tree axes.
  // Relative to origin, any contributing source d must satisfy
  // |normal · d| ≤ half_width + |tilt · d|. A fold keeps its box alone.
  var origin = n;
  var normal = vec3f(0);
  var tilt = vec3f(0);
  var half_width = 0.0;
  if (polar) {
    // Rotation couples the offsets through a skew matrix. Its inverse
    // scales lengths by 1/sqrt(1 + (ω cos θ)²). The squared radius is
    // fractional linear in ω² and the transverse bound increases to k.
    let a = stellar_limit * stellar_psf * length(vec2f(x.x, y.x));
    let k = stellar_limit * stellar_psf * length(vec2f(x.y, y.y));
    let sine = abs(beam.pole.x);
    let cosine = abs(beam.pole.y);
    let t = k * cosine;
    let scale = 1 / (1 + t * t);
    // Individual stars must lie within π/3 of the ray, so their
    // tangent radius is ≤ √3/2 even when the full beam is wider.
    let radial = max(a, sqrt((a * a + k * k * sine * sine) * scale));
    let radius = min(0.866025404, radial + stellar_limit * stellar_sigma);
    let height = k * (cosine * a + sine) * scale + stellar_limit * stellar_sigma;
    extent = abs(east) * radius + abs(north) * min(radius, height);
    radius2 = radius * radius;
    // The north residual can only come from the intrinsic width and
    // rotation of the source about the optical axis.
    origin = sign(beam.pole.y) * axis.direction;
    normal = north;
    tilt = k * cross(north, axis.direction);
    half_width = stellar_limit * stellar_sigma;
  } else if (nonlinear) {
    let width = fold_extent(beam.fold);
    extent = abs(east) * width.x + abs(north) * width.y;
    radius2 = dot(width, width);
  } else {
    // Project the covariance ellipse directly onto the three tree axes.
    // The sum of these squared extents bounds the principal radius squared.
    let u = stellar_psf * (x.x * east + x.y * north);
    let v = stellar_psf * (y.x * east + y.y * north);
    extent = stellar_limit * sqrt(u * u + v * v + stellar_sigma * stellar_sigma * (east * east + north * north));
    radius2 = dot(extent, extent);
    // Project the same covariance across the longer image increment.
    let major = select(x, y, dot(y, y) > dot(x, x));
    if (dot(major, major) > 0) {
      let across = normalize(vec2f(-major.y, major.x));
      normal = across.x * east + across.y * north;
      let spread = stellar_psf * vec2f(dot(x, across), dot(y, across));
      half_width = stellar_limit * sqrt(stellar_sigma * stellar_sigma + dot(spread, spread));
    }
  }
  // On the front hemisphere, the radial component runs from cos θ to 1.
  // Include roundoff in the stored unit directions and their projections.
  let rim = n * sqrt(1 - min(1.0, radius2));
  let padded = extent + vec3f(2.5e-7);
  let lower = min(n, rim) - padded;
  let upper = max(n, rim) + padded;
  // Use twice the box center and twice its half-extents. Leave room
  // for rounded basis projections, tree bounds and sub-ulp axis tails.
  let span = abs(normal) + abs(tilt);
  let threshold = 2 * (half_width + 2e-6);
  return StellarBounds(lower, upper, origin, normal, tilt, span, threshold);
}

fn intersects_stars(bounds: StellarBounds, box: StellarNode) -> bool {
  let center = box.lower.xyz + box.upper.xyz - 2 * bounds.origin;
  let width = box.upper.xyz - box.lower.xyz;
  let distance = abs(dot(center, bounds.normal)) - abs(dot(center, bounds.tilt));
  return all(box.upper.xyz >= bounds.lower) && all(box.lower.xyz <= bounds.upper)
    && distance <= dot(width, bounds.span) + bounds.threshold;
}

/**
 * One source in the detector basis. Energy is the positive emitted/observed
 * frequency ratio. A supported zero contribution still has unit alpha.
 */
fn stellar_sample(
  entry: StellarNode, beam: StellarBeam, energy: f32, axis: StellarAxis, bounds: StellarBounds
) -> vec4f {
  let n = beam.n;
  let east = beam.east;
  let north = beam.north;
  let x = beam.x;
  let y = beam.y;
  let polar = any(beam.pole != vec2f(0));
  let nonlinear = any(beam.fold.bend != vec2f(0));
  let source = entry.lower.xyz;
  if (entry.upper.x == 0 || dot(source, n) <= 0 || any(source < bounds.lower) || any(source > bounds.upper)) { return vec4f(0, 0, 0, 1); }
  var offset = vec2f(dot(source - n, east), dot(source - n, north));
  var density: f32;
  if (polar) {
    let z = dot(source, n);
    if (z < 0.5) { return vec4f(0, 0, 0, 1); }
    // Rotate the star back into the ray plane. Plane rotation is
    // weighted by the star's distance to the axis, even at alignment.
    let side = sign(beam.pole.y);
    let delta = stellar_separation(entry, axis, side);
    offset.y = dot(delta, north);
    let orientation = vec2f(-beam.pole.y * offset.y, dot(delta, cross(north, axis.direction)));
    let spin_x = x.y * orientation;
    let spin_y = y.y * orientation;
    let support = linear_weight(vec2f(x.x, 0) + spin_x, vec2f(y.x, 0) + spin_y, offset);
    if (support == 0) { return vec4f(0, 0, 0, 1); }
    // Replace the chord by the in-plane angle. For centered Gaussian
    // plane rotation ω, the mean transverse offset contains E[cos ω].
    // The four-sigma bound above keeps Var(ω) ≤ 1/16.
    offset.x = atan2(offset.x, z);
    let variance = stellar_psf * stellar_psf * (x.y * x.y + y.y * y.y);
    offset.y *= 1 - 0.5 * variance;

    // Invert u ≈ D + βD² by D = u/(1 + βu), then linearize at the
    // star. Continue by its tangent past |βu| = 1/4. Keep only the
    // intersection with the original support used for tree culling.
    let product = beam.curvature * offset.x;
    let scale = 1 + clamp(product, -0.25, 0.25);
    let gradient = scale * scale;
    if (abs(product) > 0.25) {
      offset.x += 0.0625 / beam.curvature;
    } else {
      offset.x *= scale;
    }
    density = linear_weight(vec2f(gradient * x.x, 0) + spin_x,
                            vec2f(gradient * y.x, 0) + spin_y, offset);
  } else if (nonlinear) {
    density = fold_weight(beam.fold, offset);
  } else {
    density = linear_weight(x, y, offset);
  }
  if (density == 0) { return vec4f(0, 0, 0, 1); }
  let spectrum = blackbody_radiance(observed_temperature(entry.upper.y, energy));
  if (spectrum.a == 0) { return vec4f(0); }
  let weight = entry.upper.x * density;
  return vec4f(spectrum.rgb * weight, 1);
}

/** The root escape is the first group box, also for a one-source catalogue. */
fn stellar_tree_size() -> u32 {
  return u32(abs(stars[0].lower.w));
}

/** Follow explicit child and escape links without a per-invocation stack. */
fn stellar_radiance(beam: StellarBeam, energy: f32, axis: StellarAxis) -> vec4f {
  let bounds = stellar_bounds(beam, axis);
  let count = stellar_tree_size();
  var node = 0u;
  var total: StellarSum;
  while (node < count) {
    let entry = stars[node];
    if (entry.lower.w >= 0) {
      node = u32(select(entry.lower.w, entry.upper.w, intersects_stars(bounds, entry)));
      continue;
    }
    node = u32(-entry.lower.w);
    let contribution = stellar_sample(entry, beam, energy, axis, bounds);
    if (contribution.a == 0) { return vec4f(0); }
    total = add_starlight(total, contribution.rgb);
  }
  return vec4f(total.high + total.low, 1);
}
