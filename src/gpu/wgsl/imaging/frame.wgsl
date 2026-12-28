struct LaunchTime {
  // Fractional cohort, cohort index, jet rotation and jet lattice offset.
  clock: vec4f,
  // Squared detector index, radial amplitude, heating phase and epoch in M.
  medium: vec4f,
}

/**
 * Optical uniform ABI written by src/gpu/optics/frame.ts.
 * All physical scalars are quantized before upload; block identity remains integer data.
 */
struct OpticalFrame {
  // Spin a, charge q, emitting edge and disk outer radius in M.
  space: vec4f,
  // Observer oblate direction and chart sign ±1.
  direction: vec4f,
  // Orthonormal tetrad columns (u, e_r, e_θ, e_φ) in Cartesian KS components.
  observer: mat4x4f,
  // Camera axes in xyz. The w lanes hold the x, y and z rounding residuals of direction.
  right: vec4f,
  up: vec4f,
  forward: vec4f,
  // Disk cohort lifetime in M, disk temperature K, structure strength, sky scale.
  appearance: vec4f,
  // Block kind, exterior-copy index, stationary-side sign.
  block: vec3i,
  // Remainder after rounding 1 − a² − q² to f32.
  discriminant_tail: f32,
  // Batch side, jet support cosine, tan(vertical FOV/2), selector (0 image, 1 shift, 2 crossings, 3 domain, 4 capture, 5 vacuum sky).
  sampling: vec4f,
  // Local tolerance, attempt budget, finite shutter flag and live pixel tangent width.
  work: vec4f,
  // Launch/outer radii in M, outer width in M, local core speed/c.
  jet: vec4f,
  // Log-frequency offset, source amplitude, log cooling ratio (radio: γ_min), table size (0 if absent).
  jet_spectrum: vec4f,
  // Detector-normalized radial amplitude, r₀², hν_o/k_B in K, reserved lane.
  plasma: vec4f,
  // Annulus inner/outer radii in M, fractional heating contrast, sixfold phase rate.
  heating: vec4f,
  // Peak H/r, normalized coordinate-column optical depth, other-domain light scale, column normalizer.
  material: vec4f,
  // Host discriminant, inner and outer roots in M, topology (none, single, pair, extremal).
  horizons: vec4f,
  // Full detector size and top-left global pixel of the traced tile, including its halo.
  raster: vec4f,
  // Observer Cartesian position and signed radius in M.
  position: vec4f,
  // Unit sphere basis vectors, Σ and Kerr–Schild coefficient.
  polar: vec4f,
  azimuthal: vec4f,
  // Slot zero is the midpoint, including for inspection. Others match spatial offsets.
  times: array<LaunchTime, 17>,
  // Linear detector-frame map to (E, dr/dγ, pθ, L/sin θ).
  launch: mat4x4f,
  // Consecutive pixel offsets, two pairs per slot. During inspection only,
  // the first pair is the detector coordinate in image-height units.
  offsets: array<vec4f, 8>,
  // Winding scale (zero disables projection), √f/R, direct-image grid origin and scale.
  deflection: vec4f,
  // Static photon (1, cos β, sin β cos φ, sin β sin φ) to detector pixels times depth and 1/E.
  projection: mat4x4f,
  // Piecewise cubic coefficients for the inverse Schwarzschild sweep.
  winding: array<vec4f, 32>,
  direct: array<vec4f, 64>,
  // High and low parts of disk cohort and jet phase rates per M.
  source_rates: vec4f,
  // Law (0 circular, 1 flare, 2 plunge), circular profile edge, plunge speed scale and inflow fraction.
  disk: vec4f,
}
@group(0) @binding(0) var<uniform> optical_frame: OpticalFrame;
@group(0) @binding(1) var stokes_image: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var sky_spectra: texture_cube<f32>;
@group(0) @binding(4) var sky_sampler: sampler;
@group(0) @binding(5) var<storage, read> disk_profile: array<f32>;
@group(0) @binding(6) var domain_image: texture_storage_2d<rgba16sint, write>;
@group(0) @binding(7) var<storage, read> atmosphere_table: array<vec4f>;

/**
 * Coordinate = (local radial coordinate, n_x, n_y, n_z).
 * Domain = (block, universe, side, signed chart). Sign is the KS chart
 * and magnitude selects direct (1), reciprocal (2), centered (3), bifurcation (4),
 * the extremal vacuum patch (5), or its clipped radial turn (6).
 * Motion = (E, L, p_θ, relative null time or bifurcation log amplitude). At a pole p_θ is undefined.
 */
struct RayPathPoint {
  coordinate: vec4f,
  domain: vec4i,
  motion: vec4f,
  // Large time offset, radial remainder and clock correction (including the inner patch).
  recovery: vec3f,
}
const capture_arc_points = 32;
/**
 * Summary (point count, result kind, endpoint side, crossings), measurement, patch, arc and points.
 * A full point buffer truncates inspection storage, not the optical work budget.
 */
struct RayPathStorage {
  summary: vec4i,
  // Emitter frequency / detector frequency, radius, source code, integrated transmission.
  measurement: vec4f,
  // Vacuum invariants shared by all points in the throat patch, (A_hi, A_lo, p, σ).
  throat: vec4f,
  // (r, θ) on the remaining Schwarzschild arc. A positive first radius
  // identifies a complete projection. These are not integration events.
  arc: array<vec2f, capture_arc_points>,
  points: array<RayPathPoint>,
}
@group(0) @binding(10) var<storage, read_write> inspected_ray: RayPathStorage;

@group(0) @binding(11) var arrival_image: texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var transmission_image: texture_storage_2d<rg32float, write>;
@group(0) @binding(19) var<storage, read> jet_table: array<f32>;

/** Shift bright signed radiance into the finite f16 range. */
fn storage_exponent(peak: f32) -> f32 {
  if (peak <= 65504) { return 0; }
  // An extra bit of headroom covers rounding in log2 near a bin edge.
  return floor(log2(peak)) - 14;
}

/**
 * One ray owns all three components. The path pass uses a common exponent.
 * Alpha zero marks all three as missing. Otherwise alpha is one plus the exponent.
 */
fn store_stokes(pixel: vec2i, intensity: vec4f, q: vec3f, u: vec3f) {
  let magnitude = max(abs(intensity.rgb), max(abs(q), abs(u)));
  // The path pass receives a fourth layer only when a sky pass will follow.
  let layer = select(0, 3, textureNumLayers(stokes_image) == 4u);
  if (!(intensity.a > 0) || !all(magnitude < vec3f(3.4e38))) {
    textureStore(stokes_image, pixel, layer, vec4f(0));
    textureStore(stokes_image, pixel, 1, vec4f(0));
    textureStore(stokes_image, pixel, 2, vec4f(0));
    return;
  }
  let exponent = storage_exponent(max(max(magnitude.x, magnitude.y), magnitude.z));
  let scale = exp2(-exponent);
  let status = 1 + exponent;
  textureStore(stokes_image, pixel, layer, vec4f(intensity.rgb * scale, status));
  textureStore(stokes_image, pixel, 1, vec4f(q * scale, status));
  textureStore(stokes_image, pixel, 2, vec4f(u * scale, status));
}

// Private to one ray. Inspections and instantaneous images keep the zero initializer.
var<private> time_index: u32;

fn subpixel_index(id: vec2u) -> u32 {
  let side = u32(optical_frame.sampling.x);
  let sub = id % vec2u(side);
  return sub.y * side + sub.x;
}

/** Center the integer global pixel before jitter so all detector tiles round identically. */
fn detector_coordinate(id: vec2u) -> vec2f {
  let raster = optical_frame.raster;
  let side = u32(optical_frame.sampling.x);
  let pixel = id / side;
  let index = subpixel_index(id);
  let offsets = optical_frame.offsets[index / 2u];
  let jitter = select(offsets.xy, offsets.zw, (index & 1u) != 0u);
  // Subtract the detector center in integers. Combining a uniform
  // subpixel offset with a large half-width first loses its low bits.
  let twice = 2 * vec2i(pixel + vec2u(raster.zw)) + 1 - vec2i(raster.xy);
  return (0.5 * vec2f(twice) + jitter) / raster.y;
}

/** Unnormalized local camera ray. Coordinates are in image heights. */
fn detector_vector(coordinate: vec2f) -> vec3f {
  return optical_frame.forward.xyz + 2 * optical_frame.sampling.z *
    (coordinate.x * optical_frame.right.xyz - coordinate.y * optical_frame.up.xyz);
}

/** Illumination is boundary data, independent of the maximal extension of the metric. */
fn source_light(block: vec3i) -> f32 {
  if ((block.y == 0 && block.z == 1) || block.x == 4 || block.x == 5) { return 1; }
  return optical_frame.material.z;
}
