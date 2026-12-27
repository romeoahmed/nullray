const stellar_psf = 0.65;
const stellar_sigma = 1e-6;
const stellar_limit = 4.0;

/**
 * Lens increments along two orthogonal detector axes in units of the PSF width.
 * Keep the quadratic term in the more strongly curved direction. A zero bend
 * selects the linear model. All vectors live in the source tangent plane.
 */
struct StellarFold {
  along: vec2f,
  across: vec2f,
  bend: vec2f,
}

// The two whitened source residuals and v have the same squared norm as
// (distance, w, P), each clipped at the limit. Bound the linear part by
// Cauchy–Schwarz and use the independent bound on |v| for the bend.
fn fold_extent(fold: StellarFold) -> vec2f {
  let variance = fold.along * fold.along + fold.across * fold.across + stellar_sigma * stellar_sigma;
  return stellar_limit * (sqrt(3 * variance) + stellar_limit * abs(fold.bend));
}

/** Find a dominant bending direction from the two source-coordinate Hessians. */
fn stellar_fold(x: vec2f, y: vec2f, xx: vec2f, xy: vec2f, yy: vec2f) -> StellarFold {
  let u = dot(xx, xx) + dot(xy, xy);
  let v = dot(yy, yy) + dot(xy, xy);
  let off = 2 * dot(xy, xx + yy);
  let gap = length(vec2f(u - v, off));
  if (!(gap > 0.75 * (u + v))) { return StellarFold(); }
  let t = normalize(select(vec2f(off, gap + v - u), vec2f(gap + u - v, off), u >= v));
  let along = stellar_psf * (x * t.y - y * t.x);
  let across = stellar_psf * (x * t.x + y * t.y);
  let bend = 0.5 * stellar_psf * stellar_psf * (xx * t.x * t.x + 2 * xy * t.x * t.y + yy * t.y * t.y);
  let normal = vec2f(-along.y, along.x);
  let span = length(normal);
  let curvature = abs(dot(normal, bend));
  // Require a resolved normal curvature and a stationary point in the stencil's vicinity.
  if (!(span > 0 && curvature > 0.05 * stellar_sigma * span && abs(dot(normal, across)) < 20 * curvature)) {
    return StellarFold();
  }
  // The omitted axial and mixed terms must move the normal coordinate
  // by less than one source width over a detector standard deviation.
  let same = xx * t.y * t.y - 2 * xy * t.x * t.y + yy * t.x * t.x;
  let mixed = (xx - yy) * t.x * t.y + xy * (t.y * t.y - t.x * t.x);
  let omitted = 0.5 * abs(dot(normal, same)) + abs(dot(normal, mixed));
  if (stellar_psf * stellar_psf * omitted > stellar_sigma * span) { return StellarFold(); }
  let fold = StellarFold(along, across, bend);
  let extent = fold_extent(fold);
  if (dot(extent, extent) > 0.015625) { return StellarFold(); }
  return fold;
}

/**
 * Integrate exp(−(w² + P(w)²)/2) on one monotone arm of P.
 * The interval is already clipped to both narrow residuals.
 */
fn fold_arm(lo: f32, hi: f32, p: vec3f) -> f32 {
  if (!(hi > lo)) { return 0; }
  const nodes = array<vec2f, 6>(
    vec2f(0.1252334085, 0.2491470458), vec2f(0.3678314990, 0.2334925365),
    vec2f(0.5873179543, 0.2031674267), vec2f(0.7699026742, 0.1600783285),
    vec2f(0.9041172564, 0.1069393260), vec2f(0.9815606342, 0.0471753364));
  let radius = (hi - lo) / 2;
  let center = (hi + lo) / 2;
  var total = vec2f(0);
  for (var i = 0u; i < 6u; i++) {
    let t = center + radius * vec2f(-nodes[i].x, nodes[i].x);
    let a = p.x + t * (p.y + t * p.z);
    total += nodes[i].y * exp(-0.5 * (t * t + a * a));
  }
  return radius * (total.x + total.y);
}

/**
 * Ordered intersections with a horizontal line. A missing pair collapses to
 * the vertex, giving either two adjoining arms or two empty intervals.
 * Use the root product for the side vulnerable to cancellation.
 */
fn fold_roots(p: vec3f, height: f32) -> vec2f {
  let a = p.x - height;
  let d = p.y * p.y - 4 * p.z * a;
  if (d <= 0) { return vec2f(-0.5 * p.y / p.z); }
  let root = sqrt(d);
  let q = -0.5 * (p.y + select(-root, root, p.y >= 0));
  let x = vec2f(a / q, q / p.z);
  return select(x, x.yx, p.y >= 0);
}

/** Inverse solid-angle weight, including both images and exactly one PSF. */
fn fold_weight(fold: StellarFold, offset: vec2f) -> f32 {
  let axis = normalize(fold.along);
  let normal = vec2f(-axis.y, axis.x);
  let scale = inverseSqrt(dot(fold.along, fold.along) + stellar_sigma * stellar_sigma);
  let parallel = scale * vec3f(-dot(axis, offset), dot(axis, fold.across), dot(axis, fold.bend));
  let perpendicular = vec3f(-dot(normal, offset), dot(normal, fold.across), dot(normal, fold.bend)) / stellar_sigma;
  // Rotate the normalized residuals so only one contains a quadratic term.
  let bend = vec2f(parallel.z, perpendicular.z);
  // stellar_fold requires a resolved component normal to the linear axis.
  let c = length(bend);
  let rotation = bend / c;
  let linear = rotation.x * perpendicular.xy - rotation.y * parallel.xy;
  let curve = rotation.x * parallel.xy + rotation.y * perpendicular.xy;

  // With v = center + width * w, the detector PSF and linear residual
  // combine to w² + distance². The width can be tiny for an oblique fold.
  let width = inverseSqrt(1 + linear.y * linear.y);
  let distance = width * linear.x;
  if (abs(distance) > stellar_limit) { return 0; }
  let center = -distance * (linear.y * width);
  let p = vec3f(curve.x + center * (curve.y + c * center),
                width * (curve.y + 2 * c * center), width * width * c);
  // Also retain the original detector bound used by the catalogue query.
  let lo = max(-stellar_limit, (-stellar_limit - center) / width);
  let hi = min(stellar_limit, (stellar_limit - center) / width);
  let outer = fold_roots(p, stellar_limit);
  let inner = fold_roots(p, -stellar_limit);
  let left = fold_arm(max(lo, outer.x), min(hi, inner.x), p);
  let right = fold_arm(max(lo, inner.y), min(hi, outer.y), p);
  let normalization = 0.06349363593424097 * scale / stellar_sigma; // (2π)^(-3/2) times inverse area
  return (left + right) * exp(-0.5 * distance * distance) * width * normalization;
}
