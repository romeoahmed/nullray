import { createAtmosphereTable } from "../../physics/atmosphere.ts";
import { diskProfileSize } from "../../physics/disk.ts";
import { createBlackbodyTable } from "../../physics/radiation.ts";
import type { RayPath } from "../../physics/ray-path.ts";
import type { Star } from "../../physics/sky.ts";
import { createStarTree } from "../../physics/stars.ts";
import { createJetTable, jetTableSize } from "../../physics/synchrotron.ts";
import type { JetSpectrum } from "../../physics/synchrotron.ts";
import { isReference } from "../../scene/presentation.ts";
import type { Presentation } from "../../scene/presentation.ts";
import type { Scene } from "../../scene/scene.ts";
import { compileShader } from "../device.ts";
import { centerSample } from "../imaging/sampling.ts";
import { tileSide } from "../imaging/tiles.ts";
import { createCelestialData, createSkyTexture } from "../sources/sky.ts";
import { createStructureField } from "../sources/structure.ts";
import { createCatalogue } from "./catalogue.ts";
import { opticalFrameLanes, opticalOffsets, writeOpticalFrame } from "./frame.ts";
import type { OpticalSettings } from "./frame.ts";
import { inspectRay, pathBytes } from "./inspection.ts";
import { createLiveRaster } from "./live.ts";
import { createPipelines } from "./pipelines.ts";
import type { Compilation } from "./pipelines.ts";
import { opticalSource, starsSource } from "./shaders.ts";

/**
 * Borrowed optical targets owned by one {@link Optics} instance.
 *
 * @remarks
 * Layers 0, 1 and 2 hold signed I, Q and U. Alpha is zero for a missing
 * ray or one plus that layer's exponent. Q and U share an exponent. Layer 3
 * holds temporary foreground intensity. Domains use signed integer lanes.
 * A pixel occupies a square of consecutive ray samples, interleaved in row-major order.
 * A later encode overwrites content, and resizing/disposal destroys the targets.
 * Consumers must neither destroy them nor retain them as immutable snapshots.
 */
interface OpticalImage {
  readonly stokes: GPUTexture;
  readonly domains: GPUTexture;
}

/**
 * Optical pipeline owner borrowing a device; callers serialize encodes and readbacks.
 */
export interface Optics {
  /** In progressive mode await the requested path before encoding its first frame. */
  readonly prepare: (scene: Scene, view: Presentation["diagnostic"]) => Promise<void>;
  /**
   * Trace an unjittered normalized image point, defaulting to the center.
   *
   * @remarks
   * Uses the last encoded frame. Keep frame uniforms and targets unchanged until
   * the promise settles; rejects if no frame has been encoded.
   */
  inspect(point?: readonly [number, number]): Promise<RayPath>;
  /**
   * Encode one sample batch into interleaved targets; the caller submits the encoder.
   *
   * @remarks
   * Requires positive supported raster dimensions and validated settings. Uniform
   * uploads are immediate queue writes: submit before another encode changes them.
   * The returned image is borrowed and is overwritten by later work.
   */
  encode(
    encoder: GPUCommandEncoder,
    scene: Scene,
    width: number,
    height: number,
    settings: OpticalSettings,
  ): OpticalImage;
  /**
   * Encode a full center-sampled frame. The borrowed I/Q/U texture remains
   * valid until the next encode or disposal. Submit before reusing uniforms.
   */
  encodeLive(
    encoder: GPUCommandEncoder,
    scene: Scene,
    width: number,
    height: number,
    settings: Omit<OpticalSettings, "batch" | "tile">,
  ): GPUTexture;
  /**
   * Release owned buffers/textures; the caller retains the borrowed device.
   */
  dispose(): void;
}

/**
 * Create the optical pipelines, source data, and lazily sized image targets.
 *
 * @param options - Replacement point sources in the bundled sky's flux units,
 * a compilation policy and a signal to cancel the bundled catalogue download.
 * The default waits for all specializations.
 * @returns An owner that must be disposed before releasing the borrowed device.
 * Partial initialization releases acquired resources; shader/catalogue/GPU failures reject.
 */
export async function createOptics(
  device: GPUDevice,
  options: {
    readonly catalogue?: readonly Star[];
    readonly compilation?: Compilation;
    readonly signal?: AbortSignal;
  } = {},
): Promise<Optics> {
  const { catalogue, compilation = "eager", signal } = options;
  using owned = new DisposableStack();
  const [module, starsModule, celestial] = await Promise.all([
    compileShader(device, opticalSource, "optical flow"),
    compileShader(device, starsSource, "stellar footprints"),
    catalogue ? createStarTree(catalogue) : createCelestialData(signal),
  ]);
  const { stars, wideStars, indexing, groupLayout, inspection, path, prepare } =
    await createPipelines(device, module, starsModule, compilation);
  signal?.throwIfAborted();
  const buffer = (size: number, usage: GPUBufferUsageFlags) =>
    owned.adopt(device.createBuffer({ size, usage }), (value) => value.destroy());
  const uniform = buffer(
    opticalFrameLanes * Float32Array.BYTES_PER_ELEMENT,
    GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  );
  const pathBuffer = buffer(pathBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const atmosphereData = createAtmosphereTable();
  const atmosphere = buffer(
    atmosphereData.byteLength,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  );
  device.queue.writeBuffer(atmosphere, 0, atmosphereData);
  const thermal = createBlackbodyTable();
  const blackbody = buffer(thermal.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(blackbody, 0, thermal);
  const index = owned.adopt(
    createCatalogue(device, indexing, celestial, uniform, blackbody),
    (value) => value.dispose(),
  );
  const { dispatch } = index;
  // One temperature table followed by four streamline lanes per radius.
  const disk = buffer(
    diskProfileSize * 5 * Float32Array.BYTES_PER_ELEMENT,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  );
  const jetTable = buffer(
    jetTableSize ** 2 * Float32Array.BYTES_PER_ELEMENT,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  );
  const field = owned.adopt(createStructureField(device), (value) => value.dispose());
  const sky = owned.adopt(await createSkyTexture(device, field), (value) => value.destroy());
  const sampler = device.createSampler({
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "linear",
    maxAnisotropy: 8,
  });
  const values = new Float32Array(opticalFrameLanes);
  const words = new Int32Array(values.buffer);
  let epoch = 0;
  let rasterWidth = 0;
  let rasterHeight = 0;
  // Structured clone changes object identity, but the normalized disk
  // profile depends only on the geometry, circular annulus and emitting edge.
  let uploaded: Scene | undefined;
  const spectra = new Map<JetSpectrum["band"], Float32Array<ArrayBuffer>>();
  let activeBand: JetSpectrum["band"] | undefined;

  const bindings = (pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[]) =>
    device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });

  function createTarget(width: number, height: number) {
    using next = new DisposableStack();
    const texture = (label: string, format: GPUTextureFormat, layers = 1) =>
      next.adopt(
        device.createTexture({
          label,
          size: [width, height, layers],
          format,
          usage:
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
        }),
        (value) => value.destroy(),
      );
    const image: OpticalImage = {
      stokes: texture("Stokes I/Q/U and foreground", "rgba16float", 4),
      domains: texture("source domains", "rgba16sint"),
    };
    const arrivals = texture("asymptotic directions and energy", "rgba32float");
    const transmissions = texture("material transmission", "rg32float");
    // All groups borrow the active tile's target views, including its stellar halo.
    const common: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: uniform } },
      { binding: 2, resource: { buffer: blackbody } },
    ];
    const diffuse: GPUBindGroupEntry[] = [
      { binding: 3, resource: sky.createView({ dimension: "cube" }) },
      { binding: 4, resource: sampler },
    ];
    // The sky samples only layer 3. Binding 0–2 separately keeps its source
    // and destination disjoint even though both belong to the same texture.
    const result = image.stokes.createView({ arrayLayerCount: 3 });
    const paths: GPUBindGroupEntry[] = [
      ...common,
      ...diffuse,
      { binding: 5, resource: { buffer: disk } },
      { binding: 6, resource: image.domains.createView() },
      { binding: 7, resource: { buffer: atmosphere } },
      { binding: 10, resource: { buffer: pathBuffer } },
      { binding: 11, resource: arrivals.createView() },
      { binding: 12, resource: transmissions.createView() },
      { binding: 19, resource: { buffer: jetTable } },
      { binding: 20, resource: field.texture.createView() },
      { binding: 21, resource: field.sampler },
    ];
    const stellar: GPUBindGroupEntry[] = [
      ...common,
      ...index.entries,
      { binding: 1, resource: result },
      { binding: 8, resource: image.stokes.createView({ baseArrayLayer: 3, dimension: "2d" }) },
    ];
    const pathGroup = (output: GPUTextureView) =>
      device.createBindGroup({
        layout: groupLayout,
        entries: [...paths, { binding: 1, resource: output }],
      });
    const groups = {
      path: pathGroup(result),
      foreground: pathGroup(image.stokes.createView()),
      stars: bindings(stars, [
        ...stellar,
        ...diffuse,
        { binding: 15, resource: arrivals.createView() },
        { binding: 16, resource: transmissions.createView() },
        { binding: 17, resource: image.domains.createView() },
        { binding: 23, resource: { buffer: dispatch } },
      ]),
      wideStars: bindings(wideStars, stellar),
    };
    return { image, groups, lifetime: next.move() };
  }

  let target: ReturnType<typeof createTarget> | undefined;
  let live: ReturnType<typeof createLiveRaster> | undefined;
  owned.defer(() => target?.lifetime.dispose());
  owned.defer(() => live?.dispose());
  const lifetime = owned.move();

  function beginFrame(
    encoder: GPUCommandEncoder,
    scene: Scene,
    fullWidth: number,
    fullHeight: number,
    settings: OpticalSettings,
  ) {
    const { appearance, view, tile = live?.first, batch = centerSample } = settings;
    const pathPipeline = path(scene, view).pipeline;
    rasterWidth = fullWidth;
    rasterHeight = fullHeight;
    const { side } = batch;
    const width = (tile?.traceWidth ?? fullWidth) * side;
    const height = (tile?.traceHeight ?? fullHeight) * side;
    if (!target || target.image.stokes.width !== width || target.image.stokes.height !== height) {
      target?.lifetime.dispose();
      target = createTarget(width, height);
    }
    const { image, groups } = target;
    const reference = isReference(view);
    if (
      !reference &&
      (uploaded?.space.spin !== scene.space.spin ||
        uploaded.space.charge !== scene.space.charge ||
        uploaded.prepared.emittingEdge !== scene.prepared.emittingEdge ||
        uploaded.prepared.disk.inner !== scene.prepared.disk.inner ||
        uploaded.prepared.disk.outer !== scene.prepared.disk.outer)
    ) {
      uploaded = scene;
      const { temperature, streamlines } = scene.prepared.disk;
      device.queue.writeBuffer(disk, 0, temperature);
      if (streamlines) {
        device.queue.writeBuffer(disk, temperature.byteLength, streamlines);
      }
    }
    const band = scene.prepared.spectrum?.band;
    if (!reference && band && band !== activeBand) {
      const table = spectra.get(band) ?? createJetTable(band);
      spectra.set(band, table);
      device.queue.writeBuffer(jetTable, 0, table);
      activeBand = band;
    }
    epoch = writeOpticalFrame(values, words, scene, settings, fullWidth, fullHeight);
    device.queue.writeBuffer(uniform, 0, values);
    const compose =
      ((view === "image" && !scene.plasma) || view === "vacuum") && appearance.skyBrightness > 0;
    if (compose) {
      index.update(encoder, scene, values, fullWidth, fullHeight);
    }
    function trace() {
      const pass = encoder.beginComputePass({ label: "optical flow" });
      pass.setPipeline(pathPipeline);
      pass.setBindGroup(0, compose ? groups.foreground : groups.path);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      if (compose) {
        encoder.clearBuffer(dispatch, 0, 4);
        const backgroundPass = encoder.beginComputePass({ label: "stellar beam footprints" });
        backgroundPass.setPipeline(stars);
        backgroundPass.setBindGroup(0, groups.stars);
        backgroundPass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
        backgroundPass.setPipeline(wideStars);
        backgroundPass.setBindGroup(0, groups.wideStars);
        backgroundPass.dispatchWorkgroupsIndirect(dispatch, 0);
        backgroundPass.end();
      }
    }
    return { image, trace };
  }

  return {
    prepare,
    async inspect(point = [0.5, 0.5]) {
      if (!target) {
        throw new Error("Render a frame before inspecting a ray.");
      }
      const inspectionPipeline = await inspection.load();
      values[opticalOffsets] = ((point[0] - 0.5) * rasterWidth) / rasterHeight;
      values[opticalOffsets + 1] = point[1] - 0.5;
      device.queue.writeBuffer(uniform, 0, values);
      return inspectRay(device, inspectionPipeline, target.groups.path, pathBuffer, epoch);
    },
    encode(encoder, scene, width, height, settings) {
      live?.dispose();
      live = undefined;
      const { image, trace } = beginFrame(encoder, scene, width, height, settings);
      trace();
      return image;
    },
    encodeLive(encoder, scene, width, height, settings) {
      if (live && (live.image.width !== width || live.image.height !== height)) {
        live.dispose();
        live = undefined;
      }
      if (width * height > tileSide ** 2) {
        live ??= createLiveRaster(device, width, height);
      }
      const { image, trace } = beginFrame(encoder, scene, width, height, settings);
      if (!live) {
        trace();
        return image.stokes;
      }
      live.encode(encoder, uniform, image.stokes, trace);
      return live.image;
    },
    dispose() {
      lifetime.dispose();
    },
  };
}
