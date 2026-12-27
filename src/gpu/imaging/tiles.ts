/** Maximum core side in optical samples, before adding the stellar halo. */
export const tileSide = 1024;

/** A disjoint detector core surrounded by the one-pixel halo needed by stellar differences. */
export interface DetectorTile {
  readonly rasterWidth: number;
  readonly rasterHeight: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly originX: number;
  readonly originY: number;
  readonly traceWidth: number;
  readonly traceHeight: number;
}

/**
 * Partition the detector into equal-sized trace allocations. Edge tiles shift
 * their trace region inward so neighbors at the actual image edge stay absent.
 * The optical pass uses global detector coordinates, including the halo. Only
 * the disjoint cores reach the live raster or the accumulated history.
 */
export function detectorTiles(
  width: number,
  height: number,
  limit = tileSide,
): readonly DetectorTile[] {
  const columns = Math.ceil(width / limit);
  const rows = Math.ceil(height / limit);
  const coreWidth = Math.ceil(width / columns);
  const coreHeight = Math.ceil(height / rows);
  const traceWidth = Math.min(width, coreWidth + 2);
  const traceHeight = Math.min(height, coreHeight + 2);
  return Array.from({ length: columns * rows }, (_, index) => {
    const x = (index % columns) * coreWidth;
    const y = Math.floor(index / columns) * coreHeight;
    return {
      rasterWidth: width,
      rasterHeight: height,
      x,
      y,
      width: Math.min(coreWidth, width - x),
      height: Math.min(coreHeight, height - y),
      originX: Math.max(0, Math.min(width - traceWidth, x - 1)),
      originY: Math.max(0, Math.min(height - traceHeight, y - 1)),
      traceWidth,
      traceHeight,
    };
  });
}
