import { record } from "./decode.ts";
import { decodeViewInput, viewInput } from "./view-codec.ts";
import type { SavedView } from "./view.ts";

export const bookmarkLimits = { count: 100, nameLength: 80 } as const;

/** A named, accepted view. Persistence belongs to the browser adapter. */
export interface Bookmark {
  readonly name: string;
  readonly view: SavedView;
}

/** Serialize only the editor inputs, without retaining prepared buffers. */
export function encodeBookmarks(entries: readonly Bookmark[]): string {
  return JSON.stringify(entries.map(({ name, view }) => ({ name, view: viewInput(view) })));
}

/**
 * Decode a saved-view collection atomically.
 *
 * @param serialized - Stored JSON; null alone means no library has been stored.
 * @returns Fresh validated entries with unique names; corrupt storage is not an empty library.
 * @throws SyntaxError - If the stored text is not JSON.
 * @throws Error - If collection limits, names, or views fail validation.
 */
export function decodeBookmarks(serialized: string | null): readonly Bookmark[] {
  if (serialized === null) {
    return [];
  }
  const values: unknown = JSON.parse(serialized);
  if (!Array.isArray(values) || values.length > bookmarkLimits.count) {
    throw new Error("Invalid saved-view collection.");
  }
  const entries: Bookmark[] = [];
  const names = new Set<string>();
  const items: readonly unknown[] = values;
  for (const value of items) {
    if (
      !record(value) ||
      typeof value.name !== "string" ||
      !value.name.trim() ||
      value.name.length > bookmarkLimits.nameLength ||
      names.has(value.name)
    ) {
      throw new Error("Invalid saved view.");
    }
    const decoded = decodeViewInput(value.view);
    if (decoded.kind !== "view") {
      throw new Error(decoded.error);
    }
    names.add(value.name);
    entries.push({ name: value.name, view: decoded.value });
  }
  return entries;
}
