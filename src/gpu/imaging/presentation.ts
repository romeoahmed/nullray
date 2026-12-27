import { blackbodyWhiteBalance } from "../../physics/radiation.ts";
import type { Vec3 } from "../../physics/vector.ts";
import { compileShader } from "../device.ts";
import present from "../wgsl/passes/present.wgsl?raw";
import type { DetectorFrame } from "./plan.ts";

const hdrFormat = "rgba16float";

/**
 * Present the same measured radiance to a live canvas or a clean SDR photograph.
 *
 * @remarks
 * Borrows the device and owns the canvas configuration and display uniform.
 * Submit each encoded frame before reusing this object's bindings. Photography
 * holds the two input textures until the browser completes PNG serialization.
 */
export async function createPresentation(device: GPUDevice, canvas: OffscreenCanvas) {
  const screen = canvas.getContext("webgpu");
  if (!screen) {
    throw new Error("Unable to create a WebGPU canvas.");
  }
  const sdrFormat = navigator.gpu.getPreferredCanvasFormat();
  const module = await compileShader(device, present, "presentation");
  const pipeline = (format: GPUTextureFormat) =>
    device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module, entryPoint: "vertex" },
      fragment: { module, entryPoint: "fragment", targets: [{ format }] },
    });
  const [sdr, extended] = await Promise.all([pipeline(sdrFormat), pipeline(hdrFormat)]);
  const uniform = device.createBuffer({
    label: "display",
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const values = new Float32Array(8);
  let calibration: Vec3 = [1, 1, 1];
  let temperature: number | undefined;
  let screenHDR: boolean | undefined;
  let bound:
    | {
        readonly pipeline: GPURenderPipeline;
        readonly image: GPUTexture;
        readonly bloom: GPUTexture;
        readonly group: GPUBindGroup;
      }
    | undefined;

  function configure(context: GPUCanvasContext, hdr: boolean) {
    context.configure({
      device,
      format: hdr ? hdrFormat : sdrFormat,
      colorSpace: "display-p3",
      toneMapping: { mode: hdr ? "extended" : "standard" },
    });
    const config = context.getConfiguration();
    if (config?.colorSpace !== "display-p3") {
      throw new Error("This browser does not support a Display P3 canvas.");
    }
    if (hdr && config.toneMapping?.mode !== "extended") {
      throw new Error("Extended highlights are unavailable. Select SDR in Display settings.");
    }
  }

  function draw(
    encoder: GPUCommandEncoder,
    context: GPUCanvasContext,
    hdr: boolean,
    image: GPUTexture,
    bloom: GPUTexture,
    frame: DetectorFrame,
  ) {
    const selected = hdr ? extended : sdr;
    if (temperature !== frame.whiteBalance) {
      temperature = frame.whiteBalance;
      calibration = temperature === undefined ? [1, 1, 1] : blackbodyWhiteBalance(temperature);
    }
    values.set([
      frame.displayGain,
      hdr ? 4 : 1,
      frame.bloom,
      frame.photographic ? 0 : 1,
      ...calibration,
      temperature === undefined ? 0 : 1,
    ]);
    device.queue.writeBuffer(uniform, 0, values);
    if (bound?.pipeline !== selected || bound.image !== image || bound.bloom !== bloom) {
      bound = {
        pipeline: selected,
        image,
        bloom,
        group: device.createBindGroup({
          layout: selected.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: image.createView({ dimension: "2d" }) },
            { binding: 1, resource: bloom.createView({ dimension: "2d" }) },
            { binding: 2, resource: { buffer: uniform } },
          ],
        }),
      };
    }
    const pass = encoder.beginRenderPass({
      label: hdr ? "HDR display" : "SDR display",
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        },
      ],
    });
    pass.setPipeline(selected);
    pass.setBindGroup(0, bound.group);
    pass.draw(3);
    pass.end();
  }

  return {
    /** Encode the current display, including any presentation-only edits. */
    encode(encoder: GPUCommandEncoder, image: GPUTexture, bloom: GPUTexture, frame: DetectorFrame) {
      if (canvas.width !== frame.width || canvas.height !== frame.height) {
        canvas.width = frame.width;
        canvas.height = frame.height;
      }
      if (screenHDR !== frame.hdr) {
        configure(screen, frame.hdr);
        screenHDR = frame.hdr;
      }
      draw(encoder, screen, frame.hdr, image, bloom, frame);
    },
    /** Capture the canvas bitmap in this task before the presentation texture expires. */
    async exportPNG(image: GPUTexture, bloom: GPUTexture, frame: DetectorFrame) {
      const photo = new OffscreenCanvas(image.width, image.height);
      const context = photo.getContext("webgpu");
      if (!context) {
        throw new Error("Unable to create the photograph canvas.");
      }
      try {
        configure(context, false);
        const encoder = device.createCommandEncoder();
        draw(encoder, context, false, image, bloom, frame);
        device.queue.submit([encoder.finish()]);
        return await photo.convertToBlob({ type: "image/png" });
      } finally {
        context.unconfigure();
      }
    },
    dispose() {
      screen.unconfigure();
      uniform.destroy();
    },
  };
}
