import { starCount } from "../../physics/stars.ts";
import type { Scene } from "../../scene/scene.ts";
import { opticalProjection } from "./frame.ts";

interface IndexPipelines {
  readonly project: GPUComputePipeline;
  readonly reserve: GPUComputePipeline;
  readonly scatter: GPUComputePipeline;
}

// One cell for extended arcs after the wrapped 256 × 256 grid. Counts,
// offsets and a reservation counter precede the eight-byte-aligned spots.
const cells = 256 * 256 + 1;
const headerBytes = 8 * (cells + 1);
const jobCapacity = 65_535;

/**
 * Create both stellar indices and the shared cooperative work queue.
 *
 * @remarks
 * Copy the tree once. Borrow the temperature table and frame for the index lifetime.
 * Each projection pass writes at most four 24-byte records per leaf. Its last
 * dispatch copies them into cell order. The same scratch space then holds
 * 144-byte jobs. Bind exact ranges because WGSL uses arrayLength for both.
 */
export function createCatalogue(
  device: GPUDevice,
  pipelines: IndexPipelines,
  catalogue: Float32Array<ArrayBuffer>,
  frame: GPUBuffer,
  blackbody: GPUBuffer,
) {
  using owned = new DisposableStack();
  const buffer = (size: number, usage: GPUBufferUsageFlags) =>
    owned.adopt(device.createBuffer({ size, usage }), (value) => value.destroy());
  const upload = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const tree = buffer(catalogue.byteLength, upload);
  device.queue.writeBuffer(tree, 0, catalogue);
  const count = starCount(catalogue);
  const spotBytes = 4 * count * 24;
  const jobBytes = jobCapacity * 144;
  const scratch = buffer(Math.max(spotBytes, jobBytes), GPUBufferUsage.STORAGE);
  const grid = buffer(headerBytes + spotBytes, upload);
  const dispatch = buffer(12, upload | GPUBufferUsage.INDIRECT);
  device.queue.writeBuffer(dispatch, 0, new Uint32Array([0, 1, 1]));

  const nodes = { binding: 18, resource: { buffer: tree } };
  const index = { binding: 24, resource: { buffer: grid } };
  const spots = { binding: 25, resource: { buffer: scratch, size: spotBytes } };
  const group = (pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[]) =>
    device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const project = group(pipelines.project, [
    { binding: 0, resource: { buffer: frame } },
    { binding: 2, resource: { buffer: blackbody } },
    nodes,
    index,
    spots,
  ]);
  const reserve = group(pipelines.reserve, [index]);
  const scatter = group(pipelines.scatter, [index, spots]);
  const projection = new Float32Array(16);
  let previous:
    | { radius: number; inclination: number; azimuth: number; width: number; height: number }
    | undefined;
  const lifetime = owned.move();
  return {
    dispatch,
    entries: [nodes, index, { binding: 22, resource: { buffer: scratch, size: jobBytes } }],
    /** Record the three dispatches only when the full detector projection changes. */
    update(
      encoder: GPUCommandEncoder,
      scene: Scene,
      values: Float32Array,
      width: number,
      height: number,
    ) {
      const { lens, geometry } = scene.prepared;
      if (!lens) {
        return;
      }
      const { radius } = lens;
      const { inclination, azimuth } = geometry.point;
      if (
        previous?.radius === radius &&
        previous.inclination === inclination &&
        previous.azimuth === azimuth &&
        previous.width === width &&
        previous.height === height &&
        projection.every((entry, i) => entry === values[opticalProjection + i])
      ) {
        return;
      }
      previous = { radius, inclination, azimuth, width, height };
      projection.set(values.subarray(opticalProjection, opticalProjection + projection.length));
      encoder.clearBuffer(grid, 0, headerBytes);
      const pass = encoder.beginComputePass({ label: "project Schwarzschild star images" });
      pass.setPipeline(pipelines.project);
      pass.setBindGroup(0, project);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
      pass.setPipeline(pipelines.reserve);
      pass.setBindGroup(0, reserve);
      pass.dispatchWorkgroups(Math.ceil(cells / 64));
      pass.setPipeline(pipelines.scatter);
      pass.setBindGroup(0, scatter);
      pass.dispatchWorkgroups(Math.ceil((4 * count) / 64));
      pass.end();
    },
    dispose() {
      lifetime.dispose();
    },
  };
}
