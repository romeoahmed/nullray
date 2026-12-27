import type { RayPath, RayPoint } from "../../physics/ray-path.ts";
import { submitAndReadBuffer } from "../device.ts";
import { rayAttempts } from "./frame.ts";

// One launch and at most one accepted endpoint per attempt. Sizes in 32-bit lanes.
const arcOffset = 12;
const arcPoints = 32;
const header = arcOffset + 2 * arcPoints;
const stride = 16;
const capacity = rayAttempts + 1;
export const pathBytes = (header + stride * capacity) * Float32Array.BYTES_PER_ELEMENT;

const kinds = [
  "unresolved",
  "infinity",
  "surface",
  "singularity",
  "source-free",
  "opacity",
  "horizon",
] as const;
const blocks = [
  "exterior",
  "black-hole",
  "interior",
  "white-hole",
  "naked",
  "disconnected",
] as const;
const sources = [null, "sky", "surface", "disk", "jet"] as const;

/** Decode the inspection ABI in imaging/frame.wgsl while the mapped data is still valid. */
function readPath(bytes: ArrayBuffer, epoch: number): RayPath {
  // WGSL stores scalar lanes in little-endian order, even in mixed records.
  const data = new DataView(bytes);
  const f32 = (lane: number) => data.getFloat32(lane * 4, true);
  const i32 = (lane: number) => data.getInt32(lane * 4, true);
  const count = i32(0);
  const kind = kinds[i32(1)];
  if (!kind || count < 1 || count > capacity) {
    throw new Error("Invalid GPU ray path.");
  }
  const points: RayPoint[] = [];
  for (let i = 0; i < count; i++) {
    const offset = header + i * stride;
    const block = blocks[i32(offset + 4)];
    const tag = i32(offset + 7);
    const mode = Math.abs(tag);
    if (!block || mode < 1 || mode > 6) {
      throw new Error("Invalid GPU ray domain.");
    }
    const radial = f32(offset);
    const energy = f32(offset + 8);
    const angularMomentum = f32(offset + 9);
    const delay = f32(offset + 12);
    const rho = radial + f32(offset + 13);
    let correction = 0;
    // Add the radial origin only in binary64 so a sub-ulp offset survives readback.
    let radius = rho;
    if (mode === 2) {
      radius = radial === 0 ? i32(2) * Infinity : 1 / rho;
    } else if (mode === 3 || mode >= 5) {
      radius = 1 + rho;
    }
    if (mode >= 5) {
      // In this patch a = sign L = ±1 and the sign of v is −ε. Recover
      // |v| on the first integral to avoid dividing a rounded velocity by
      // P(1). The clipped turn has v = 0 even if R retains a small residual.
      // Use the same rounded shift as the device. One ulp in σ can
      // change the restored angle after hundreds of thousands of turns.
      const gap = f32(8) + f32(9);
      const p = f32(10);
      const shift = f32(11);
      const base = gap + 2 * p * shift;
      const y = energy * (2 + rho);
      const extra = energy ** 2 * rho * (4 + rho);
      const g = Math.sqrt(base + extra);
      const potential = p * (p + 2 * y * rho) + rho ** 2 * (gap + extra);
      const speed = mode === 6 ? 0 : Math.sqrt(Math.max(0, potential));
      correction = (Math.sign(tag) * 2 * (g - y + shift * rho)) / (p + rho * g + speed);
    }
    const x = f32(offset + 1);
    const y = f32(offset + 2);
    const z = f32(offset + 3);
    const transverse = Math.hypot(x, y);
    const longitude = Math.atan2(y, x) - Math.sign(angularMomentum) * correction;
    points.push({
      radius,
      inclination: Math.atan2(transverse, z),
      azimuth:
        transverse === 0
          ? null
          : correction === 0
            ? longitude
            : Math.atan2(Math.sin(longitude), Math.cos(longitude)),
      polarMomentum: transverse === 0 ? null : f32(offset + 10),
      energy,
      angularMomentum,
      // The bifurcation coordinate is a log amplitude in the launch-relative patch.
      time:
        (mode === 4 ? 0 : epoch) + (delay + f32(offset + 11) + f32(offset + 14) - 2 * correction),
      block,
      universe: i32(offset + 5),
      side: i32(offset + 6),
      chart:
        mode === 4
          ? tag > 0
            ? "bifurcation-ingoing"
            : "bifurcation-outgoing"
          : tag > 0
            ? "ingoing"
            : "outgoing",
    });
  }
  const energy = f32(4);
  const source = sources[f32(6)];
  if (source === undefined) {
    throw new Error("Invalid GPU frequency source.");
  }
  const frequency =
    source && energy > 0
      ? source === "sky"
        ? { source, shift: 1 / energy }
        : { source, shift: 1 / energy, radius: f32(5) }
      : null;
  return {
    kind,
    points,
    captureArc:
      f32(arcOffset) > 0
        ? Array.from({ length: arcPoints }, (_, i) => ({
            radius: f32(arcOffset + 2 * i),
            inclination: f32(arcOffset + 2 * i + 1),
          }))
        : [],
    frequency,
    transmission: f32(7),
    equatorialCrossings: i32(3),
  };
}

/**
 * Submit one inspection with the borrowed frame and output buffer.
 * Copy the result into ordinary records before destroying the mapped buffer.
 */
export async function inspectRay(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  bindings: GPUBindGroup,
  output: GPUBuffer,
  epoch: number,
): Promise<RayPath> {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass({ label: "selected ray inspection" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindings);
  pass.dispatchWorkgroups(1);
  pass.end();
  return submitAndReadBuffer(device, encoder, output, (bytes) => readPath(bytes, epoch));
}
