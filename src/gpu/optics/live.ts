import { detectorTiles } from "../imaging/tiles.ts";
import { opticalRaster } from "./frame.ts";

/**
 * Assemble one large live detector from direct, unjittered tiles. The worker
 * still submits one frame at a time. Only I/Q/U outlive each tile.
 */
export function createLiveRaster(device: GPUDevice, width: number, height: number) {
  using owned = new DisposableStack();
  const tiles = detectorTiles(width, height);
  const image = owned.adopt(
    device.createTexture({
      label: "Live Stokes image",
      size: [width, height, 3],
      format: "rgba16float",
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    }),
    (texture) => texture.destroy(),
  );
  // A queue.writeBuffer inside the loop would precede the entire submission.
  // Record each origin change between dispatches instead.
  const origins = owned.adopt(
    device.createBuffer({
      label: "Live tile origins",
      size: tiles.length * 8,
      usage: GPUBufferUsage.COPY_SRC,
      mappedAtCreation: true,
    }),
    (buffer) => buffer.destroy(),
  );
  const coordinates = new Float32Array(origins.getMappedRange());
  for (const [i, tile] of tiles.entries()) {
    coordinates[2 * i] = tile.originX;
    coordinates[2 * i + 1] = tile.originY;
  }
  origins.unmap();
  const lifetime = owned.move();
  return {
    image,
    first: tiles[0],
    /** Update the shared raster origin, trace each halo and copy only the disjoint core. */
    encode(encoder: GPUCommandEncoder, uniform: GPUBuffer, source: GPUTexture, trace: () => void) {
      for (const [i, tile] of tiles.entries()) {
        encoder.copyBufferToBuffer(origins, i * 8, uniform, (opticalRaster + 2) * 4, 8);
        trace();
        const { x, y, originX, originY } = tile;
        encoder.copyTextureToTexture(
          { texture: source, origin: [x - originX, y - originY] },
          { texture: image, origin: [x, y] },
          [tile.width, tile.height, 3],
        );
      }
    },
    dispose() {
      lifetime.dispose();
    },
  };
}
