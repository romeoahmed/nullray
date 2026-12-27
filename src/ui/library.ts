import { framePreset, presets } from "../scene/presets.ts";
import { decodeView, encodeView } from "../scene/view-codec.ts";
import { initialView } from "../scene/view.ts";
import type { SavedView } from "../scene/view.ts";
import { bindBookmarks } from "./bookmarks.ts";
import { element } from "./elements.ts";

/** Route links, presets and browser-local bookmarks through one accepted view. */
export function bindLibrary(
  root: HTMLElement,
  snapshot: () => SavedView,
  restore: (view: SavedView) => void,
  signal: AbortSignal,
) {
  const text = (id: string) => element(root, `#${id}`, HTMLElement);
  const button = (id: string) => element(root, `#${id}`, HTMLButtonElement);
  const shareDialog = element(root, "#view-dialog", HTMLDialogElement);
  const shareInput = element(root, "#view-link", HTMLInputElement);
  const copyStatus = text("copy-status");
  const feedback = text("feedback");
  const presetControls = text("presets");
  const canvas = element(root, "canvas", HTMLCanvasElement);
  const framed = (view: SavedView) => framePreset(view, canvas.clientWidth, canvas.clientHeight);
  function fromURL() {
    const decoded = decodeView(location.hash);
    switch (decoded.kind) {
      case "empty":
        restore(framed(initialView));
        return;
      case "invalid":
        feedback.textContent = decoded.error;
        return;
      case "view":
        restore(decoded.value);
        return;
    }
  }
  function open(view: SavedView) {
    // Save the actual camera and epoch being left. Back should recover
    // edits made since opening the current preset, including its framing.
    const previous = encodeView(snapshot()),
      next = encodeView(view);
    if (location.hash !== previous) {
      history.replaceState(null, "", previous);
    }
    if (next !== previous) {
      history.pushState(null, "", next);
    }
    restore(view);
  }
  presetControls.replaceChildren(
    ...Object.entries(presets).map(([id, { name, description, view }]) => {
      const preset = document.createElement("button");
      preset.type = "button";
      preset.dataset.preset = id;
      const title = document.createElement("strong");
      title.textContent = name;
      const caption = document.createElement("small");
      caption.textContent = description;
      preset.append(title, caption);
      preset.addEventListener("click", () => open(framed(view)), { signal });
      return preset;
    }),
  );
  bindBookmarks(root, snapshot, open, signal);
  button("share-view").addEventListener(
    "click",
    () => {
      const url = new URL(location.href);
      url.hash = encodeView(snapshot());
      shareInput.value = url.href;
      copyStatus.textContent = "";
    },
    { signal },
  );
  shareDialog.addEventListener(
    "toggle",
    (event) => {
      if (event.newState === "open") {
        shareInput.select();
      }
    },
    { signal },
  );
  button("copy-view").addEventListener(
    "click",
    async () => {
      const link = shareInput.value;
      let copied = false;
      try {
        await navigator.clipboard.writeText(link);
        copied = true;
      } catch {
        // Clipboard access can be missing or denied by the browser.
      }
      if (!signal.aborted && shareDialog.open && shareInput.value === link) {
        copyStatus.textContent = copied ? "Link copied." : "Select the link and copy it manually.";
        if (!copied) {
          shareInput.select();
        }
      }
    },
    { signal },
  );
  window.addEventListener("hashchange", fromURL, { signal });
  return { open, fromURL };
}
