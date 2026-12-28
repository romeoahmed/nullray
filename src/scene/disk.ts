import { finite, oneOf, record } from "./decode.ts";
import type { Result } from "./decode.ts";

export const diskModels = ["prescribed", "steady", "plunge", "flare"] as const;
type DiskModel = (typeof diskModels)[number];

/** Circular annulus in M. Only a steady surface takes a rest-mass rate in kg/s. */
export type Disk = {
  readonly inner: number | "isco";
  readonly outer: number;
} & (
  | { readonly model: Exclude<DiskModel, "steady"> }
  | { readonly model: "steady"; readonly accretionRate: number }
);

/** The same models enable the structure control, animate the disk and sample the lattice. */
export const hasDiskStructure = (model: DiskModel) => model === "prescribed" || model === "plunge";

/** Keep field order stable for URL comparisons. Preparation checks the annulus against the metric. */
export function decodeDisk(input: unknown): Result<Disk> {
  if (
    !record(input) ||
    !oneOf(input.model, diskModels) ||
    (input.inner !== "isco" && !finite(input.inner)) ||
    !finite(input.outer)
  ) {
    return { ok: false, error: "Invalid disk model or radii." };
  }
  const inner = input.inner === "isco" ? "isco" : Math.fround(input.inner);
  const outer = Math.fround(input.outer);
  const { model, accretionRate } = input;
  if (model !== "steady") {
    return { ok: true, value: { inner, outer, model } };
  }
  if (!finite(accretionRate) || accretionRate <= 0) {
    return { ok: false, error: "Accretion rate must be positive and finite." };
  }
  return { ok: true, value: { inner, outer, model, accretionRate } };
}
