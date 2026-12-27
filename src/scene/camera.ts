import { cross, dot, normalize } from "../physics/vector.ts";
import type { Vec3 } from "../physics/vector.ts";
import { record, vector3 } from "./decode.ts";

/** Camera axes in the observer's orthonormal (r, theta, phi) frame. */
export interface Camera {
  readonly forward: Vec3;
  readonly up: Vec3;
  readonly right: Vec3;
}

export const initialCamera: Camera = {
  forward: [-1, 0, 0],
  up: [0, -1, 0],
  right: [0, 0, 1],
};

/** Project a local sky direction to centered offsets in image heights, with positive y downward. */
export function projectDirection(
  camera: Camera,
  fieldOfView: number,
  direction: Vec3,
): readonly [number, number] | undefined {
  const depth = dot(direction, camera.forward);
  if (!(depth > 0)) {
    return undefined;
  }
  const span = 2 * depth * Math.tan(fieldOfView / 2);
  return [dot(direction, camera.right) / span, -dot(direction, camera.up) / span];
}

/**
 * Preserve component ratios when removing scale from a direction hint.
 * A subsequent Euclidean norm cannot overflow or underflow.
 */
function scaledDirection(axis: Vec3): Vec3 | undefined {
  const size = Math.max(Math.abs(axis[0]), Math.abs(axis[1]), Math.abs(axis[2]));
  return size > 0 ? [axis[0] / size, axis[1] / size, axis[2] / size] : undefined;
}

function orientedCamera(forward: Vec3, up: Vec3): Camera {
  return { forward, up, right: normalize(cross(forward, up)) };
}

/**
 * Validate forward/up hints and construct a fresh orthonormal camera basis.
 *
 * @returns Normalized axes, or `undefined` for malformed, nonfinite, zero, or
 * collinear hints. An externally supplied right axis is ignored and recomputed.
 */
export function createCamera(value: unknown): Camera | undefined {
  if (!record(value) || !vector3(value.forward) || !vector3(value.up)) {
    return undefined;
  }
  // Preserve an existing frame to binary64 dot-product accuracy. Repeated
  // normalization can change serialized axes and even flip a tiny component
  // of the reconstructed right axis between zero and a nonzero f32.
  const { forward: look, up: vertical } = value;
  const tolerance = 8 * Number.EPSILON;
  if (
    Math.abs(dot(look, look) - 1) <= tolerance &&
    Math.abs(dot(vertical, vertical) - 1) <= tolerance &&
    Math.abs(dot(look, vertical)) <= tolerance
  ) {
    return orientedCamera([...look], [...vertical]);
  }
  const direction = scaledDirection(look);
  const hint = scaledDirection(vertical);
  if (!direction || !hint) {
    return undefined;
  }
  const normal = scaledDirection(cross(direction, hint));
  if (!normal) {
    return undefined;
  }
  // Reconstruct both transverse axes. A nearly parallel hint can leave a
  // component along the view direction in the first rounded cross product.
  const forward = normalize(direction);
  const up = normalize(cross(normal, forward));
  return orientedCamera(forward, up);
}

/**
 * Yaw then pitch in the current local camera frame, avoiding a fixed world-up pole.
 *
 * @param camera - Orthonormal axes in the observer tetrad.
 * @param horizontal - Finite yaw toward camera right, in radians.
 * @param vertical - Finite pitch toward negative camera up, in radians.
 * @returns New axes to commit through scene validation before tracing photons.
 */
export function turnCamera(camera: Camera, horizontal: number, vertical: number): Camera {
  const yawCosine = Math.cos(horizontal);
  const yawSine = Math.sin(horizontal);
  const pitchCosine = Math.cos(vertical);
  const pitchSine = Math.sin(vertical);
  const yaw: Vec3 = [
    camera.forward[0] * yawCosine + camera.right[0] * yawSine,
    camera.forward[1] * yawCosine + camera.right[1] * yawSine,
    camera.forward[2] * yawCosine + camera.right[2] * yawSine,
  ];
  const forward: Vec3 = [
    yaw[0] * pitchCosine - camera.up[0] * pitchSine,
    yaw[1] * pitchCosine - camera.up[1] * pitchSine,
    yaw[2] * pitchCosine - camera.up[2] * pitchSine,
  ];
  const up: Vec3 = [
    camera.up[0] * pitchCosine + yaw[0] * pitchSine,
    camera.up[1] * pitchCosine + yaw[1] * pitchSine,
    camera.up[2] * pitchCosine + yaw[2] * pitchSine,
  ];
  return orientedCamera(forward, up);
}

/** Resolve a vector into an orthonormal frame. */
export function components(value: Vec3, axes: readonly [Vec3, Vec3, Vec3]): Vec3 {
  return [dot(value, axes[0]), dot(value, axes[1]), dot(value, axes[2])];
}
