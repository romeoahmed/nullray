import { compileShader, submitAndReadBuffer } from "../device.ts";
import source from "../wgsl/passes/coverage.wgsl?raw";

/** Image-wide missing weights; affected pixels and missing samples measure different quantities. */
export interface Coverage {
  readonly pixels: number;
  readonly samplesPerPixel: number;
  readonly unresolvedPixels: number;
  /** Number of unresolved direct rays over the completed detector. */
  readonly unresolvedSamples: number;
  readonly extendedPixels: number;
  /** Samples above the native f16 range. Their shared exponent is recovered in f32. */
  readonly extendedSamples: number;
}

/** One four-lane count per workgroup, in the order written by coverage.wgsl. */
function totals(bytes: ArrayBuffer) {
  const counts = new Uint32Array(bytes);
  let unresolvedPixels = 0;
  let unresolvedSamples = 0;
  let extendedPixels = 0;
  let extendedSamples = 0;
  for (let index = 0; index < counts.length; index += 4) {
    unresolvedPixels += counts[index] ?? 0;
    unresolvedSamples += counts[index + 1] ?? 0;
    extendedPixels += counts[index + 2] ?? 0;
    extendedSamples += counts[index + 3] ?? 0;
  }
  return { unresolvedPixels, unresolvedSamples, extendedPixels, extendedSamples };
}

/**
 * Create a reader for missing weights in submitted f32 image histories.
 *
 * @remarks
 * The returned function expects a history and its completed count from 1 to 64.
 * It submits its own reduction/readback, retains the borrowed texture through
 * completion, and releases temporary buffers on success or failure. The caller
 * must submit prior history writes and keep the device alive until settlement.
 *
 * @returns A reusable reader; GPU readback failures reject.
 */
export async function createCoverageReader(device: GPUDevice) {
  const module = await compileShader(device, source, "sampling coverage");
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module } });
  return async (history: GPUTexture, samplesPerPixel: number): Promise<Coverage> => {
    using owned = new DisposableStack();
    const columns = Math.ceil(history.width / 16);
    const rows = Math.ceil(history.height / 16);
    const output = owned.adopt(
      device.createBuffer({
        size: columns * rows * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      (buffer) => buffer.destroy(),
    );
    const bindings = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: history.createView() },
        { binding: 1, resource: { buffer: output } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(columns, rows);
    pass.end();
    const counts = await submitAndReadBuffer(device, encoder, output, totals);
    return {
      pixels: history.width * history.height,
      samplesPerPixel,
      ...counts,
    };
  };
}
