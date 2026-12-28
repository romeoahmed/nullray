import { assert, expect, test as base } from "vitest";

import { createRenderClient } from "../../src/runtime/client.ts";
import type { RenderEvent, RenderRequest } from "../../src/runtime/protocol.ts";
import { renderIntent } from "../../src/runtime/worker/intent.ts";
import { presentationOf } from "../../src/scene/presentation.ts";
import { presets } from "../../src/scene/presets.ts";
import { initialSession } from "../../src/scene/session.ts";

const { scene, appearance } = initialSession.view;
const display = {
  type: "update",
  presentation: presentationOf(initialSession.view),
  motion: "paused",
  resolution: 1,
  hdr: false,
  visible: true,
  width: 64,
  height: 48,
} as const;

const test = base.extend("renderer", ({ task }, { onCleanup }) => {
  const worker = new Worker(new URL("../../src/runtime/worker/main.ts", import.meta.url), {
    name: task.name,
    type: "module",
  });
  onCleanup(() => worker.terminate());
  const events: RenderEvent[] = [];
  worker.addEventListener("message", ({ data }: MessageEvent<RenderEvent>) => events.push(data));
  const canvas = new OffscreenCanvas(display.width, display.height);
  worker.postMessage({ type: "initialize", canvas } satisfies RenderRequest, [canvas]);
  const send = (request: RenderRequest) => worker.postMessage(request, []);
  const firstFrame = (revision: number) =>
    events.filter((event) => event.type === "frame").find((event) => event.revision === revision);
  return { events, send, firstFrame };
});

test("frequency maps animate for changing extinction but ignore an opaque surface flare", () => {
  const shift = {
    ...display,
    motion: "playing",
    presentation: { ...display.presentation, diagnostic: "frequency" },
  } as const;
  const flare = renderIntent(undefined, {
    ...shift,
    revision: 1,
    scene: presets.echo.view.scene,
    appearance: presets.echo.view.appearance,
  });
  expect(flare.animated).toBe(false);
  const volume = renderIntent(flare, { ...shift, revision: 2, scene, appearance });
  expect(volume.animated).toBe(true);
});

test("worker recovers, preserves settled rays and resumes playback at the suspended epoch", async ({
  renderer: { events, send, firstFrame },
}) => {
  // A delta without an initial snapshot must fail and release the old generation.
  send({ ...display, revision: 1 });
  send({ type: "retry", time: 7 });
  send({ ...display, revision: 2, scene, appearance });
  const settled = { samples: 16, targetSamples: 16 };
  await expect
    .poll(() => events.at(-1), { timeout: 10_000 })
    .toMatchObject({ type: "frame", revision: 2, time: 7, ...settled });
  expect(events.filter((event) => event.type === "error")).toHaveLength(1);
  send({
    ...display,
    revision: 3,
    presentation: { ...display.presentation, exposureEV: -1.5, analyzer: 0.73 },
  });
  await expect.poll(() => firstFrame(3)).toMatchObject(settled);
  send({
    ...display,
    revision: 4,
    presentation: { ...display.presentation, diagnostic: "angle" },
  });
  await expect.poll(() => firstFrame(4)).toMatchObject(settled);

  send({ ...display, revision: 5, time: 12, width: 1025, height: 17 });
  await expect.poll(() => firstFrame(5)).toMatchObject({ samples: 1, time: 12 });
  const live = { ...display, motion: "playing", width: 1024, height: 768 } as const;
  send({ ...live, revision: 6 });
  await expect
    .poll(() => firstFrame(6))
    .toMatchObject({
      samples: 1,
      targetSamples: 1,
      width: live.width,
      height: live.height,
      time: 12,
      animated: true,
    });
  // Without a tick, time spent suspended must not enter the first restored frame.
  send({ ...live, revision: 7, width: 0 });
  send({ ...live, revision: 8, resolution: "auto" });
  await expect.poll(() => firstFrame(8)).toMatchObject({ time: 12, animated: true });
  expect(firstFrame(7)).toBeUndefined();
  const adaptive = firstFrame(8);
  assert(adaptive);
  expect(adaptive.width * adaptive.height).toBeLessThan(live.width * live.height);

  send({ type: "dispose" });
  await expect.poll(() => events.at(-1)).toMatchObject({ type: "disposed" });
}, 20_000);

test("only the completed photograph can be saved, even during inspection", async ({
  renderer: { events, send, firstFrame },
}) => {
  const photo = { ...display, motion: "refining", width: 289 } as const;
  send({ ...photo, revision: 1, scene, appearance });
  send({ type: "export", revision: 1 });
  await expect
    .poll(() => events.at(-1), { timeout: 10_000 })
    .toMatchObject({ type: "frame", revision: 1, samples: 64, targetSamples: 64 });
  const fractions = events.flatMap((event) => {
    if (event.type === "progress") {
      expect(event.revision).toBe(1);
      const rays = event.fraction * 64 * photo.width * photo.height;
      expect(rays).toBeCloseTo(Math.round(rays), 7);
      return [event.fraction];
    }
    return event.type === "frame" ? [event.samples / event.targetSamples] : [];
  });
  // Unequal tile widths give whole rays but fractional samples per pixel.
  expect(fractions.some((fraction) => !Number.isInteger(fraction * 64))).toBe(true);
  expect(fractions.every((fraction, i) => fraction > (fractions[i - 1] ?? 0))).toBe(true);
  expect(events).toContainEqual(expect.objectContaining({ type: "export-error", revision: 1 }));

  // An exposure edit retains all samples but invalidates the earlier export.
  const revision = 2;
  const presentation = { ...photo.presentation, exposureEV: -2 };
  send({ ...photo, revision, presentation });
  await expect
    .poll(() => firstFrame(revision))
    .toMatchObject({ samples: 64, coverage: { pixels: photo.width * photo.height } });
  send({ type: "export", revision: 1 });
  await expect.poll(() => events.at(-1)).toMatchObject({ type: "export-error", revision: 1 });

  // Saving during a readback must wait for the image and preserve both replies.
  send({ type: "inspect", revision, selection: 1, point: [0.5, 0.5] });
  send({ type: "export", revision });
  await expect
    .poll(() => events.at(-1), { timeout: 10_000 })
    .toMatchObject({ type: "exported", revision });
  expect(events.find((event) => event.type === "ray-path")).toMatchObject({
    revision,
    selection: 1,
    point: [0.5, 0.5],
  });
  const exported = events.at(-1);
  assert(exported?.type === "exported");
  expect(exported.blob.type).toBe("image/png");
  const image = await createImageBitmap(exported.blob);
  const dimensions = [image.width, image.height];
  image.close();
  expect(dimensions).toEqual([photo.width, photo.height]);

  // A different shutter changes the launch epochs and invalidates the sample history.
  send({ ...photo, revision: 3, presentation: { ...presentation, shutter: 2 } });
  await expect.poll(() => firstFrame(3)?.samples).toBeLessThan(64);
  send({ type: "dispose" });
  await expect.poll(() => events.at(-1)).toMatchObject({ type: "disposed" });
}, 20_000);

test("client coalesces revisions and restored epochs, then closes its public lifecycle", async ({
  onTestFinished,
}) => {
  const canvas = document.createElement("canvas");
  const events: RenderEvent[] = [];
  const client = createRenderClient(canvas, (event) => events.push(event));
  onTestFinished(() => client.dispose());
  const session = { ...initialSession, motion: "paused" } as const;
  const update = (value: typeof initialSession, epoch?: number) =>
    client.update(value, false, true, 32, 20, epoch);
  update(session, 7);
  const revision = update({ ...session, view: { ...session.view, exposureEV: 1 } });
  const frames = () => events.filter((event) => event.type === "frame");
  await expect.poll(frames, { timeout: 10_000 }).not.toHaveLength(0);
  expect(frames().every((event) => event.revision === revision && event.time === 7)).toBe(true);
  expect(events.some((event) => event.type === "error")).toBe(false);

  const point = [0.25, 0.75] as const;
  client.inspect([0.1, 0.1]);
  client.cancelInspection();
  client.inspect([0.4, 0.1]);
  client.inspect(point);
  await expect
    .poll(() => events.filter((event) => event.type === "ray-path"))
    .toMatchObject([{ revision, point, time: 7 }]);
  const playing = update(initialSession, 7);
  await expect
    .poll(() => frames().find((event) => event.revision === playing && event.time > 7))
    .toBeDefined();
  const frozen = update(session, 7);
  await expect
    .poll(() => frames().find((event) => event.revision === frozen))
    .toMatchObject({ time: 7, animated: false });
  client.dispose();
  const count = events.length;
  expect(client.retry(7)).toBe(false);
  expect(update(session, 9)).toBe(frozen);
  client.inspect();
  client.exportPhoto();
  client.dispose();
  await new Promise(requestAnimationFrame);
  expect(events).toHaveLength(count);
}, 15_000);

test("disposal during initialization publishes no frame", async ({
  renderer: { events, send },
}) => {
  send({ ...display, revision: 1, scene, appearance });
  send({ type: "dispose" });
  await expect.poll(() => events.at(-1), { timeout: 10_000 }).toMatchObject({ type: "disposed" });
  expect(events.map((event) => event.type)).toEqual(["starting", "disposed"]);
}, 15_000);
