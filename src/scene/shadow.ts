import { criticalCurve } from "../physics/critical-curve.ts";
import { projectDirection } from "./camera.ts";
import type { Scene } from "./scene.ts";

/** Only the positive-time exterior of a black hole has a capture-mask reference. */
export function shadowCurve({ prepared: { block, geometry, frame } }: Scene) {
  return block.kind === "exterior" && block.side === 1 ? criticalCurve(geometry, frame) : undefined;
}

export const shadowUnavailable =
  "The capture mask requires an observer in the positive-time exterior of a black hole.";

type Point = readonly [x: number, y: number];
type Segment = readonly [start: Point, end: Point];

/**
 * Sample the analytic boundary in centered raster pixels. A fixed angular
 * spacing gives unbounded chord errors as the camera zooms into the curve.
 * The midpoint test controls drawing quality, not geodesic accuracy.
 */
export function criticalSegments(scene: Scene, width: number, height: number): readonly Segment[] {
  const curve = shadowCurve(scene);
  if (!curve) {
    return [];
  }
  const at = (phase: number): Point | undefined => {
    const p = projectDirection(scene.camera, scene.observer.fieldOfView, curve(phase).direction);
    return p && [p[0] * height, p[1] * height];
  };
  const segments: Segment[] = [];
  function append(
    t: number,
    a: Point | undefined,
    b: Point | undefined,
    step: number,
    depth: number,
  ) {
    const mid = at(t + step / 2);
    if (!a && !b && !mid) {
      return;
    }
    if (a && b && mid) {
      const dx = Math.abs(a[0] + b[0] - 2 * mid[0]);
      const dy = Math.abs(a[1] + b[1] - 2 * mid[1]);
      // Leave a curvature margin when rejecting an offscreen arc. Also
      // bound segment length so SVG never receives a point near infinity.
      if (
        Math.min(a[0], b[0], mid[0]) > width / 2 + dx ||
        Math.max(a[0], b[0], mid[0]) < -width / 2 - dx ||
        Math.min(a[1], b[1], mid[1]) > height / 2 + dy ||
        Math.max(a[1], b[1], mid[1]) < -height / 2 - dy
      ) {
        return;
      }
      if (dx + dy <= 1 / 16 && Math.abs(a[0] - b[0]) <= width && Math.abs(a[1] - b[1]) <= height) {
        segments.push([a, b]);
        return;
      }
    }
    // A crossing of the camera plane has no finite projected chord.
    if (depth > 0) {
      append(t, a, mid, step / 2, depth - 1);
      append(t + step / 2, mid, b, step / 2, depth - 1);
    }
  }
  const step = Math.PI / 16;
  let start = at(0);
  for (let i = 0; i < 32; i++) {
    const end = at((i + 1) * step);
    append(i * step, start, end, step, 24);
    start = end;
  }
  return segments;
}
