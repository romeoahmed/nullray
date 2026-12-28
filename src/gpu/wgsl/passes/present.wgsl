@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var bloom: texture_2d<f32>;
/**
 * Tone: exposure, content peak, scattered-light fraction and missing-sample diagnostic switch.
 * White: P3 camera gains and the photographic shoulder switch.
 */
struct Display {
  tone: vec4f,
  white: vec4f,
}
@group(0) @binding(2) var<uniform> display: Display;

/**
 * Columns map linear sRGB through XYZ D65 into linear Display P3.
 * Signed working RGB must be transformed before destination-gamut clipping.
 */
const srgb_to_p3 = mat3x3f(
  vec3f(0.82246197, 0.03319420, 0.01708263),
  vec3f(0.17753803, 0.96680580, 0.07239744),
  vec3f(0.0, 0.0, 0.91051993)
);

/**
 * Achromatic highlight compression, adapted from the Khronos PBR Neutral shoulder.
 * Copyright 2024 The Khronos Group, Inc.; Apache-2.0 (see NOTICE.md and public/licenses/).
 * Modified for emissive P3/HDR: no Fresnel offset, later desaturation, explicit content peak.
 */
fn photographic_shoulder(radiance: vec3f, content_peak: f32) -> vec3f {
  let relative = radiance / content_peak;
  let peak = max(max(relative.r, relative.g), relative.b);
  if (peak <= 0.7) { return radiance; }
  // This branch has a positive denominator and joins the linear range with unit slope.
  let compressed = 1 - 0.09 / (peak - 0.4);
  let excess = peak - compressed;
  let whitening = 0.08 * excess * (excess / (excess + 2));
  return content_peak * compressed * (relative / peak + whitening) / (1 + whitening);
}

/** Reduce saturation along the line to D65 at constant luminance until the lowest primary is zero. */
fn photographic_gamut(p3: vec3f) -> vec3f {
  let low = min(min(p3.r, p3.g), p3.b);
  if (low >= 0) { return p3; }
  let y = dot(p3, vec3f(0.22897456, 0.69173852, 0.07928691));
  if (y <= 0) { return vec3f(0); }
  return (p3 - low) * (y / (y - low));
}

/** Resolve the destination gamut before applying camera gains and exposure. */
fn display_radiance(rgb: vec3f, exposure: f32, content_peak: f32) -> vec3f {
  let p3 = srgb_to_p3 * rgb;
  if (display.tone.w > 0) { return max(p3, vec3f(0)); }
  if (display.white.w > 0) {
    // Even at -18 EV and peak 4, the shoulder is neutral to f32 accuracy
    // at this scale. Evaluate the limit before the gains can overflow.
    if (any(p3 > vec3f(1e16))) { return vec3f(content_peak); }
    return photographic_shoulder(photographic_gamut(p3) * display.white.rgb * exposure, content_peak);
  }
  // Channel-wise radio compression with the gain folded into the denominator.
  let color = max(p3, vec3f(0));
  return content_peak * (color / (color + content_peak / exposure));
}

/**
 * Display P3 uses the sRGB transfer curve, extended above one for HDR.
 * Both select operands are evaluated; nonnegative display_radiance keeps the power branch in-domain.
 */
fn encode_display_p3(linear: vec3f) -> vec3f {
  return select(12.92 * linear, 1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055,
    linear > vec3f(0.0031308));
}

/** Bilinear sampling at the detector center without requiring float32-filterable. */
fn scattered_light(position: vec2f) -> vec3f {
  let extent = textureDimensions(bloom);
  let location = position * vec2f(extent) / vec2f(textureDimensions(scene)) - 0.5;
  let base = vec2i(floor(location));
  let phase = fract(location);
  let lo = max(base, vec2i(0));
  let hi = min(base + 1, vec2i(extent) - 1);
  let a = mix(textureLoad(bloom, lo, 0).rgb, textureLoad(bloom, vec2i(hi.x, lo.y), 0).rgb, phase.x);
  let b = mix(textureLoad(bloom, vec2i(lo.x, hi.y), 0).rgb, textureLoad(bloom, hi, 0).rgb, phase.x);
  return mix(a, b, phase.y);
}

/** Fullscreen triangle generated from vertex_index. */
@vertex fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
}

@fragment fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let sample = textureLoad(scene, vec2i(position.xy), 0);
  var rgb = sample.rgb * exp2(max(sample.a - 1, 0.0));
  if (display.tone.z > 0) {
    rgb = mix(rgb, scattered_light(position.xy), display.tone.z);
  }
  // A diagnostic mean already includes zero for each missing sample.
  // Substitute the marker for those zeros without dimming the resolved part.
  rgb += vec3f(1, 0.04, 0.32) * display.tone.w * (1 - min(sample.a, 1.0));
  return vec4f(encode_display_p3(display_radiance(rgb, display.tone.x, display.tone.y)), 1.0);
}
