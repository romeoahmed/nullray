import { compileShader } from "../device.ts";
import source from "../wgsl/passes/polarimeter.wgsl?raw";

/**
 * Create a detector pass that reuses physical Stokes images.
 *
 * @remarks
 * Borrows the device and owns its output/uniform. The caller disposes the owner
 * and submits encoded work before changing the shared measurement uniform.
 */
export async function createPolarimeter(device: GPUDevice) {
  const module = await compileShader(device, source, "polarimeter");
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module } });
  using owned = new DisposableStack();
  const uniform = owned.adopt(
    device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    (value) => value.destroy(),
  );
  let target: GPUTexture | undefined;
  const parameters = new Float32Array(4);
  let bound: GPUTexture | undefined;
  let bindings: GPUBindGroup | undefined;
  owned.defer(() => target?.destroy());
  const lifetime = owned.move();
  return {
    /**
     * Encode an analyzer or polarization diagnostic in the common detector basis.
     *
     * @param image - Borrowed layers I/Q/U from the same sample sequence.
     * @param analyzer - Validated angle in radians, or null to bypass linear analysis.
     * @returns The borrowed input when bypassed, with I in layer zero. Otherwise returns a borrowed
     * linear f32 target valid until the next encode or disposal. This method does not submit.
     */
    encode(
      encoder: GPUCommandEncoder,
      image: GPUTexture,
      analyzer: number | null,
      diagnostic: "image" | "polarization" | "angle",
    ): GPUTexture {
      if (diagnostic === "image" && analyzer === null) {
        target?.destroy();
        target = undefined;
        bound = undefined;
        bindings = undefined;
        return image;
      }
      const { width, height } = image;
      if (!target || target.width !== width || target.height !== height) {
        const next = device.createTexture({
          label: "polarimeter",
          size: [width, height],
          format: "rgba32float",
          usage:
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
        });
        target?.destroy();
        target = next;
      }
      const angle = 2 * (analyzer ?? 0);
      parameters.set([
        Math.cos(angle),
        Math.sin(angle),
        diagnostic === "polarization" ? 2 : diagnostic === "angle" ? 3 : 1,
      ]);
      device.queue.writeBuffer(uniform, 0, parameters);
      if (!bindings || bound !== image) {
        bindings = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: image.createView() },
            { binding: 1, resource: target.createView() },
            { binding: 2, resource: { buffer: uniform } },
          ],
        });
        bound = image;
      }
      const pass = encoder.beginComputePass({ label: "polarimeter" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      return target;
    },
    dispose() {
      lifetime.dispose();
    },
  };
}
