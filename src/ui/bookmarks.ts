import { bookmarkLimits, decodeBookmarks, encodeBookmarks } from "../scene/bookmarks.ts";
import type { Bookmark } from "../scene/bookmarks.ts";
import type { SavedView } from "../scene/view.ts";
import { element } from "./elements.ts";

const storageKey = "nullray.bookmarks.v1";

/**
 * Bind the browser-local view library under the caller's abort signal.
 *
 * @remarks
 * Reads validate the entire collection. Storage failures are shown in the panel;
 * corrupt contents are not silently replaced with an empty library.
 *
 * @param snapshot - Supplies an accepted view for serialization; this adapter trusts it.
 * @param restore - Applies a prepared view after the stored collection passes decoding.
 */
export function bindBookmarks(
  root: HTMLElement,
  snapshot: () => SavedView,
  restore: (view: SavedView) => void,
  signal: AbortSignal,
): void {
  // Compare the stored string before each mutation. A different tab can
  // change it before the storage event arrives. Reuse unchanged preparation.
  let serialized: string | null = null;
  let accepted: readonly Bookmark[] = [];
  function read() {
    const stored = localStorage.getItem(storageKey);
    if (stored !== serialized) {
      accepted = decodeBookmarks(stored);
      serialized = stored;
    }
    return accepted;
  }
  const name = element(root, "#saved-name", HTMLInputElement);
  const list = element(root, "#saved-views", HTMLSelectElement);
  const form = element(root, "#bookmarks", HTMLFormElement);
  const load = element(root, "#load-view", HTMLButtonElement);
  const remove = element(root, "#delete-view", HTMLButtonElement);
  const undo = element(root, "#undo-view", HTMLButtonElement);
  const status = element(root, "#saved-status", HTMLElement);
  let removed: Bookmark | undefined;
  name.maxLength = bookmarkLimits.nameLength;
  undo.hidden = true;
  status.textContent = "";
  function render(entries: readonly Bookmark[], selected?: string) {
    list.replaceChildren(...entries.map((entry) => new Option(entry.name, entry.name)));
    // A deleted selection falls back to the native first option.
    if (selected !== undefined && entries.some((entry) => entry.name === selected)) {
      list.value = selected;
    }
    list.disabled = load.disabled = remove.disabled = entries.length === 0;
  }
  function commit(entries: readonly Bookmark[], selected?: string) {
    const value = encodeBookmarks(entries);
    localStorage.setItem(storageKey, value);
    accepted = entries;
    serialized = value;
    render(entries, selected);
  }
  function act(action: () => void) {
    try {
      action();
    } catch {
      status.textContent =
        "Saved views could not be read or written. Use Share view to keep a link.";
    }
  }
  const options = { signal };
  form.addEventListener(
    "submit",
    (event) => {
      event.preventDefault();
      act(() => {
        const title = name.value.trim();
        const entries = read();
        if (entries.some((entry) => entry.name === title)) {
          status.textContent = "That name is already saved. Choose another name.";
          return;
        }
        if (entries.length >= bookmarkLimits.count) {
          status.textContent = "The library is full. Delete a view before saving another.";
          return;
        }
        commit([...entries, { name: title, view: snapshot() }], title);
        status.textContent = `Saved “${title}” in this browser.`;
        name.value = "";
      });
    },
    options,
  );
  load.addEventListener(
    "click",
    () =>
      act(() => {
        const entries = read();
        const entry = entries.find((item) => item.name === list.value);
        if (entry) {
          restore(entry.view);
          status.textContent = `Opened “${entry.name}”.`;
        } else {
          render(entries);
          status.textContent = "This view is no longer saved.";
        }
      }),
    options,
  );
  remove.addEventListener(
    "click",
    () =>
      act(() => {
        const entries = read();
        const entry = entries.find((item) => item.name === list.value);
        if (!entry) {
          render(entries);
          return;
        }
        commit(entries.filter((item) => item.name !== entry.name));
        removed = entry;
        undo.hidden = false;
        status.textContent = `Deleted “${entry.name}”. You can undo this deletion.`;
      }),
    options,
  );
  undo.addEventListener(
    "click",
    () =>
      act(() => {
        if (!removed) {
          return;
        }
        const entries = read();
        if (
          entries.length >= bookmarkLimits.count ||
          entries.some((entry) => entry.name === removed?.name)
        ) {
          status.textContent = "Cannot restore this name into the current library.";
          return;
        }
        commit([...entries, removed], removed.name);
        status.textContent = `Restored “${removed.name}”.`;
        removed = undefined;
        undo.hidden = true;
      }),
    options,
  );
  window.addEventListener(
    "storage",
    (event) => {
      if (event.key === storageKey || event.key === null) {
        act(() => render(read(), list.value));
      }
    },
    options,
  );
  act(() => render(read()));
}
