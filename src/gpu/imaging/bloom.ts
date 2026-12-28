import { compileShader } from "../device.ts";
import source from "../wgsl/passes/bloom.wgsl?raw";

/**
 * Create a glare pyramid with normalized kernels and a Moffat radial energy profile.
 *
 * @remarks
 * Borrows the device and owns the f32 downsampled and blended levels.
 * The coarsest level is shared. Clamped edges preserve constant light
 * within rounding but do not guarantee full-image flux conservation.
 */
export async function createBloom(device: GPUDevice) {
  const module = await compileShader(device, source, "bloom");
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module } });
  const layout = pipeline.getBindGroupLayout(0);
  interface Level {
    readonly texture: GPUTexture;
    readonly weight: GPUBuffer;
    readonly up: GPUTexture;
  }

  function prepare(input: GPUTexture, level: Level, texture: GPUTexture) {
    const { weight } = level;
    const prior = texture === level.texture ? input : level.texture;
    const group = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: input.createView({ dimension: "2d" }) },
        { binding: 1, resource: texture.createView() },
        { binding: 2, resource: { buffer: weight } },
        { binding: 3, resource: prior.createView({ dimension: "2d" }) },
      ],
    });
    return { group, columns: Math.ceil(texture.width / 8), rows: Math.ceil(texture.height / 8) };
  }

  function pyramid(width: number, height: number) {
    using resources = new DisposableStack();
    const levels: Level[] = [];
    // Mass outside radius r for β = 3/2. Assign each octave its share of
    // the remaining light, truncating the last annulus at 8% of the frame.
    const radius = Math.max(2, height * 0.08);
    const tail = (r: number) => 1 / Math.hypot(1, r / (height * 0.004));
    const cutoff = tail(radius);
    const count = Math.ceil(Math.log2(radius));
    let w = width,
      h = height;
    for (let i = 0; i < count; i++) {
      w = Math.max(1, Math.ceil(w / 2));
      h = Math.max(1, Math.ceil(h / 2));
      const allocate = () =>
        resources.adopt(
          device.createTexture({
            label: "bloom radiance",
            size: [w, h],
            format: "rgba32float",
            usage:
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.STORAGE_BINDING |
              GPUTextureUsage.COPY_SRC,
          }),
          (v) => v.destroy(),
        );
      const weight = resources.adopt(
        device.createBuffer({
          label: "bloom detail weight",
          size: 4,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
        (v) => v.destroy(),
      );
      const remaining = tail(i === 0 ? 0 : 2 ** i);
      const next = tail(Math.min(radius, 2 ** (i + 1)));
      const fraction = (remaining - next) / (remaining - cutoff);
      device.queue.writeBuffer(weight, 0, new Float32Array([fraction]));
      const texture = allocate();
      const up = i + 1 === count ? texture : allocate();
      levels.push({ texture, weight, up });
    }
    return { width, height, levels, resources: resources.move() };
  }

  function bind(radiance: GPUTexture, levels: readonly Level[]) {
    let image = radiance;
    const passes = [];
    for (const level of levels) {
      passes.push(prepare(image, level, level.texture));
      image = level.texture;
    }
    for (const level of levels.toReversed().slice(1)) {
      passes.push(prepare(image, level, level.up));
      image = level.up;
    }
    return { radiance, passes, output: image };
  }

  let target: ReturnType<typeof pyramid> | undefined;
  let bindings: ReturnType<typeof bind> | undefined;
  function clear() {
    target?.resources.dispose();
    target = undefined;
    bindings = undefined;
  }

  return {
    /**
     * Encode filtering of borrowed radiance. Submit before the next encode.
     * The returned texture belongs to the pyramid and expires on resize or clear.
     */
    encode(encoder: GPUCommandEncoder, radiance: GPUTexture): GPUTexture {
      if (target?.width !== radiance.width || target.height !== radiance.height) {
        clear();
        target = pyramid(radiance.width, radiance.height);
      }
      if (bindings?.radiance !== radiance) {
        bindings = bind(radiance, target.levels);
      }
      const pass = encoder.beginComputePass({ label: "bloom" });
      pass.setPipeline(pipeline);
      for (const { group, columns, rows } of bindings.passes) {
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(columns, rows);
      }
      pass.end();
      return bindings.output;
    },
    /** Release size-dependent resources when glare is disabled or this owner is retired. */
    clear,
  };
}
