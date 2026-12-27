import { horizonParameters } from "../../src/gpu/optics/frame.ts";
import { geodesicSources } from "../../src/gpu/optics/shaders.ts";
import { horizons } from "../../src/physics/geometry.ts";
import type { Spacetime } from "../../src/physics/geometry.ts";

/** Single-geometry probes append the same roots and low discriminant as the frame. */
export const geodesics = `${Object.values(geodesicSources).join("\n")}
fn kerr_roots() -> KerrRoots {
  let h = input[arrayLength(&input) - 1u];
  return KerrRoots(h.x, input[arrayLength(&input) - 2u].x, h.y, h.z, h.w);
}`;

export function orbitInput(space: Spacetime, values: readonly number[]) {
  const roots = horizons(space);
  return new Float32Array([
    space.spin,
    space.charge,
    ...values,
    roots.discriminant - Math.fround(roots.discriminant),
    0,
    0,
    0,
    ...horizonParameters(roots),
  ]);
}
