import { assert, expect } from "vitest";
import { page, userEvent } from "vitest/browser";

import type { SavedView } from "../../src/scene/view.ts";
import { initialView } from "../../src/scene/view.ts";
import { bindAudio } from "../../src/ui/audio.ts";
import { bindBookmarks } from "../../src/ui/bookmarks.ts";
import { element } from "../../src/ui/elements.ts";
import { button, section, test } from "./interface.ts";

/** Silent mono PCM exercises native decoding and playback. */
function silentAudio(seconds: number): File {
  const samples = Math.round(seconds * 8000);
  const bytes = new Uint8Array(44 + samples * 2);
  const data = new DataView(bytes.buffer);
  const ascii = new TextEncoder();
  ascii.encodeInto("RIFF", bytes);
  data.setUint32(4, bytes.byteLength - 8, true);
  ascii.encodeInto("WAVEfmt ", bytes.subarray(8));
  data.setUint32(16, 16, true);
  data.setUint16(20, 1, true);
  data.setUint16(22, 1, true);
  data.setUint32(24, 8000, true);
  data.setUint32(28, 16000, true);
  data.setUint16(32, 2, true);
  data.setUint16(34, 16, true);
  ascii.encodeInto("data", bytes.subarray(36));
  data.setUint32(40, samples * 2, true);
  return new File([bytes], "silence.wav", { type: "audio/wav" });
}

test("local audio waits for a gesture and releases replaced and cleared files", async ({
  root,
  onTestFinished,
}) => {
  let dispose = bindAudio(root);
  onTestFinished(() => dispose());
  await button("Settings").click();
  await section("audio-file").click();
  const media = element(root, "#audio-player", HTMLAudioElement);
  const file = page.getByLabelText("Audio file");
  const clear = button("Clear audio");
  await expect.element(clear).toBeDisabled();
  const short = silentAudio(0.3);
  await file.upload(short);
  await expect.poll(() => media.duration).toBe(0.3);
  await expect.element(element(root, "#audio-status", HTMLElement)).toHaveTextContent(short.name);
  expect(media.paused).toBe(true);
  const replaced = media.src;

  await file.upload(silentAudio(10));
  await expect.poll(() => media.duration).toBe(10);
  await expect(fetch(replaced)).rejects.toThrow(TypeError);
  const playing = media.src;
  expect(media.paused).toBe(true);
  media.focus();
  await userEvent.keyboard(" ");
  await expect.poll(() => media.paused).toBe(false);
  await clear.click();
  await expect(fetch(playing)).rejects.toThrow(TypeError);
  expect(media.paused).toBe(true);
  await expect.element(media).not.toHaveAttribute("src");
  await expect.element(media).not.toBeVisible();
  await expect.element(clear).toBeDisabled();

  dispose();
  dispose = bindAudio(root);
  await file.upload(short);
  await expect.poll(() => media.duration).toBe(0.3);
  await expect.element(media).toBeVisible();
});

test("bookmarks survive remount, undo and changes in another tab without overwriting bad data", async ({
  root,
  onTestFinished,
}) => {
  const key = "nullray.bookmarks.v1";
  const previous = localStorage.getItem(key);
  localStorage.removeItem(key);
  let subscription = new AbortController();
  onTestFinished(() => {
    subscription.abort();
    if (previous === null) {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, previous);
    }
  });
  let restored: SavedView | undefined;
  const snapshot = { ...initialView, time: 37, exposureEV: -2 };
  const bind = () =>
    bindBookmarks(
      root,
      () => snapshot,
      (view) => {
        restored = view;
      },
      subscription.signal,
    );
  bind();
  await button("Views").click();
  await section("saved-name").click();
  const name = page.getByRole("textbox", { name: "Name this view" });
  const list = page.getByRole("combobox", { name: "Saved view" });
  const save = button("Save current view");
  const load = button("Open saved view");
  const remove = button("Delete saved view");
  const undo = button("Undo deletion");
  const status = element(root, "#saved-status", HTMLElement);
  const title = "Wide view";
  await name.fill(title);
  await userEvent.keyboard("{Enter}");
  await expect.element(list).toHaveValue(title);
  const persisted = localStorage.getItem(key);
  assert(persisted);
  const saved = status.textContent;
  await name.fill(title);
  await save.click();
  expect(localStorage.getItem(key)).toBe(persisted);
  await expect.element(name).toHaveValue(title);
  expect(status.textContent).not.toBe(saved);

  subscription.abort();
  subscription = new AbortController();
  bind();
  await load.click();
  expect(restored).toEqual(snapshot);
  await remove.click();
  await expect.element(load).toBeDisabled();
  await undo.click();
  expect(localStorage.getItem(key)).toBe(persisted);

  await name.fill("Temporary view");
  await save.click();
  await expect.element(list).toHaveValue("Temporary view");
  // Another tab deletes the selected entry. The remaining view must still be usable.
  localStorage.setItem(key, persisted);
  window.dispatchEvent(new StorageEvent("storage", { key, storageArea: localStorage }));
  await expect.element(list).toHaveValue(title);
  await remove.click();
  await expect.element(undo).toBeVisible();
  subscription.abort();
  subscription = new AbortController();
  bind();
  await expect.element(element(root, "#undo-view", HTMLButtonElement)).not.toBeVisible();
  localStorage.setItem(key, "malformed");
  await name.fill("Another view");
  await save.click();
  expect(localStorage.getItem(key)).toBe("malformed");
  await expect.element(status).not.toBeEmptyDOMElement();
});
