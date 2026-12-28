import { latticeByte, latticeSize } from "../../physics/lattice.ts";

/**
 * Owner of the generated lattice texture with sampler bindings borrowed by consumers.
 *
 * @remarks
 * Call `dispose` after dependent work is submitted; consumers must not destroy
 * the borrowed texture independently. The generating device is not owned.
 */
export interface StructureField {
  readonly texture: GPUTexture;
  readonly sampler: GPUSampler;
  dispose(): void;
}

/** Enqueue the lattice once. Subsequent work on the same queue observes the upload. */
export function createStructureField(device: GPUDevice): StructureField {
  using owned = new DisposableStack();
  const size = latticeSize;
  const texture = owned.adopt(
    device.createTexture({
      label: "material structure",
      dimension: "3d",
      size: [size, size, size],
      format: "rg8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }),
    (value) => value.destroy(),
  );
  const sampler = device.createSampler({
    addressModeU: "repeat",
    addressModeV: "repeat",
    addressModeW: "repeat",
    minFilter: "linear",
    magFilter: "linear",
  });
  // Disjoint lattice indices give density and heating distinct fluctuations
  // from one filtered lookup. The sky uses only the original red channel.
  const data = new Uint8Array(2 * size ** 3);
  for (let index = 0; index < size ** 3; index++) {
    data[2 * index] = latticeByte(index);
    data[2 * index + 1] = latticeByte(index + size ** 3);
  }
  device.queue.writeTexture({ texture }, data, { bytesPerRow: 2 * size, rowsPerImage: size }, [
    size,
    size,
    size,
  ]);
  const lifetime = owned.move();
  return { texture, sampler, dispose: () => lifetime.dispose() };
}
