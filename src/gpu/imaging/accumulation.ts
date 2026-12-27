import { compileShader } from "../device.ts";
import source from "../wgsl/passes/accumulate.wgsl?raw";
import { createCoverageReader } from "./coverage.ts";
import type { SampleBatch } from "./sampling.ts";
import type { DetectorTile } from "./tiles.ts";

/**
 * Accumulate I/Q/U into a full-resolution f32 history. This owner borrows the device
 * and owns the history, one tile of prior values and the uniform. Resizing starts at zero.
 */
export async function createAccumulation(device: GPUDevice) {
  const module = await compileShader(device, source, "Stokes accumulation");
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module } });
  const readCoverage = await createCoverageReader(device);
  const uniform = device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const parameters = new Uint32Array(8);
  let samples = 0;
  let bound: GPUTexture | undefined;
  let bindings: GPUBindGroup | undefined;
  let target: GPUTexture | undefined;
  let prior: GPUTexture | undefined;

  function clear() {
    prior?.destroy();
    prior = undefined;
    target?.destroy();
    target = undefined;
    bindings = undefined;
    bound = undefined;
    samples = 0;
  }

  return {
    /**
     * Encode the same batch and core as the optical pass. Submit before the next call.
     * The input contains a side × side block of samples per pixel, including the halo.
     * Index zero starts a new sequence. The returned I/Q/U array is borrowed and
     * readable as a full batch only after the final core has completed.
     */
    encode(
      encoder: GPUCommandEncoder,
      sourceImage: GPUTexture,
      { first, side }: Pick<SampleBatch, "first" | "side">,
      tile?: DetectorTile,
    ): GPUTexture {
      const width = tile?.rasterWidth ?? sourceImage.width / side;
      const height = tile?.rasterHeight ?? sourceImage.height / side;
      if (!target || target.width !== width || target.height !== height) {
        clear();
        target = device.createTexture({
          label: "Stokes history with coverage",
          size: [width, height, 3],
          format: "rgba32float",
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.COPY_SRC,
        });
      }
      const x = tile?.x ?? 0,
        y = tile?.y ?? 0;
      const w = tile?.width ?? width,
        h = tile?.height ?? height;
      parameters.set([x, y, first, side, x - (tile?.originX ?? 0), y - (tile?.originY ?? 0), w, h]);
      device.queue.writeBuffer(uniform, 0, parameters);
      if (first > 0) {
        // Snapshot only the core. Size the allocation from the common trace extent
        // so the smaller last row and column reuse it without reallocating.
        const columns = sourceImage.width / side;
        const rows = sourceImage.height / side;
        if (!prior || prior.width !== columns || prior.height !== rows) {
          prior?.destroy();
          prior = device.createTexture({
            label: "Previous Stokes tile",
            size: [columns, rows, 3],
            format: "rgba32float",
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          });
          bindings = undefined;
        }
        encoder.copyTextureToTexture({ texture: target, origin: [x, y] }, { texture: prior }, [
          w,
          h,
          3,
        ]);
      }
      if (!bindings || bound !== sourceImage) {
        bindings = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: sourceImage.createView() },
            { binding: 1, resource: target.createView() },
            { binding: 2, resource: { buffer: uniform } },
            // The first update needs no previous samples.
            { binding: 3, resource: (prior ?? sourceImage).createView() },
          ],
        });
        bound = sourceImage;
      }
      const pass = encoder.beginComputePass({ label: "Stokes accumulation" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      samples = first + side * side;
      return target;
    },
    /** Submit after all cores of a sample. Keep the history alive until readback settles. */
    coverage() {
      if (!target) {
        throw new Error("No photographic history is available.");
      }
      return readCoverage(target, samples);
    },
    clear,
    dispose() {
      clear();
      uniform.destroy();
    },
  };
}
