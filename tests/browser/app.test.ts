import { assert, expect } from "vitest";
import { page, userEvent } from "vitest/browser";

import { presets } from "../../src/scene/presets.ts";
import { createScene } from "../../src/scene/scene.ts";
import { initialSession } from "../../src/scene/session.ts";
import type { Session } from "../../src/scene/session.ts";
import { decodeView, viewInput } from "../../src/scene/view-codec.ts";
import { mountApp } from "../../src/ui/app.ts";
import { element } from "../../src/ui/elements.ts";
import { button, section, test as base } from "./interface.ts";

const test = base.extend(
  "mount",
  ({ root }, { onCleanup }) =>
    async (width: number, height: number, overrides: Partial<Session> = {}) => {
      await page.viewport(width, height);
      let dispose = mountApp(root, { ...initialSession, motion: "paused", ...overrides });
      onCleanup(() => {
        dispose();
      });
      return {
        canvas: element(root, "canvas", HTMLCanvasElement),
        remount: () => {
          dispose = mountApp(root, dispose());
          return element(root, "canvas", HTMLCanvasElement);
        },
      };
    },
);

const input = (id: string) => element(document, `#${id}`, HTMLInputElement);
const select = (name: string) => page.getByRole("combobox", { name, exact: true });
const exposure = page.getByRole("slider", { name: "Exposure" });

async function setQuantity(name: RegExp, value: number) {
  await page.getByRole("spinbutton", { name }).fill(String(value));
  await userEvent.keyboard("{Enter}");
}

async function sharedView() {
  await button("Share view").click();
  const link = input("view-link");
  await expect.element(link).toHaveFocus();
  const { hash } = new URL(link.value);
  const decoded = decodeView(hash);
  assert(decoded.kind === "view");
  await userEvent.keyboard("{Escape}");
  await expect.element(button("Share view")).toHaveFocus();
  return { hash, view: decoded.value };
}

function expectSettingsToFit() {
  const panel = element(document, "#controls", HTMLElement);
  const { left, top, right, bottom } = panel.getBoundingClientRect();
  expect(left).toBeGreaterThanOrEqual(0);
  expect(top).toBeGreaterThanOrEqual(0);
  expect(right).toBeLessThanOrEqual(innerWidth);
  expect(bottom).toBeLessThanOrEqual(innerHeight);
  const fields = element(panel, ".panel-body", HTMLElement);
  expect(fields.scrollWidth).toBeLessThanOrEqual(fields.clientWidth);
}

test("picking moves by detector pixels and closing panels restores keyboard navigation", async ({
  mount,
  root,
}) => {
  // Separate detector and CSS pixels even at devicePixelRatio = 1.
  const { canvas } = await mount(1440, 900, { resolution: 0.25 });
  await expect
    .element(element(root, "#observation-state", HTMLElement), { timeout: 15_000 })
    .toHaveAttribute("aria-busy", "false");
  const navigation = canvas.ariaDescribedByElements;
  await button("Inspect").click();
  const reading = element(root, "#ray-reading", HTMLElement);
  async function readRay() {
    await expect.element(reading).not.toHaveAttribute("aria-busy", "true");
    await expect.element(reading).not.toBeEmptyDOMElement();
    return reading.textContent;
  }
  const centered = await readRay();
  await expect.element(canvas).toHaveFocus();
  await expect.element(canvas).toHaveAccessibleDescription();
  expect(canvas.ariaDescribedByElements).not.toEqual(navigation);
  await page.elementLocator(canvas).click({ position: { x: 715, y: 189 } });
  const picked = await readRay();
  expect(picked).not.toBe(centered);
  const marker = element(root, "#ray-marker", HTMLElement);
  const detectorX = () => (marker.getBoundingClientRect().left * canvas.width) / canvas.clientWidth;
  const start = detectorX();
  await userEvent.keyboard("{ArrowRight}");
  expect(detectorX() - start).toBeCloseTo(1, 1);
  await userEvent.keyboard("{Shift>}{ArrowRight}{/Shift}");
  expect(detectorX() - start).toBeCloseTo(11, 1);
  expect(await readRay()).not.toBe(picked);
  await userEvent.keyboard("{Escape}");
  await expect.element(button("Inspect")).toHaveFocus();
  expect(canvas.ariaDescribedByElements).toEqual(navigation);

  await button("Hide controls").click();
  await expect.element(element(root, "#toggle-controls", HTMLButtonElement)).not.toBeVisible();
  await expect.element(button("Show controls")).toBeVisible();
  await userEvent.keyboard("{Escape}");
  await expect.element(canvas).toHaveFocus();
  await button("Settings").click();
  await expect.element(page.getByRole("slider", { name: "Charge", exact: true })).toBeVisible();
  await userEvent.keyboard("{Escape}");
  await expect.element(button("Settings")).toHaveFocus();
  await page.viewport(844, 390);
  await button("Settings").click();
  await section("distance").click();
  expectSettingsToFit();
}, 30_000);

test("narrow controls change the raster and free navigation stops on blur", async ({ mount }) => {
  const { canvas } = await mount(320, 844);
  const toolbar = page.getByRole("navigation");
  await expect.element(toolbar).toBeVisible();
  for (const control of toolbar.getByRole("button").elements()) {
    expect(control.scrollWidth).toBeLessThanOrEqual(control.clientWidth);
    expect(control.getBoundingClientRect().width).toBeGreaterThanOrEqual(44);
  }
  expect(toolbar.element().getBoundingClientRect().right).toBeLessThanOrEqual(innerWidth);
  expect(document.documentElement.scrollWidth).toBeLessThanOrEqual(innerWidth);
  const native = Math.round(innerWidth * devicePixelRatio);
  await expect.poll(() => canvas.width, { timeout: 10_000 }).toBe(native);
  await button("Settings").click();
  await section("exploration-resolution").click();
  expectSettingsToFit();
  const resolution = select("Exploration detail");
  await expect.element(resolution).toHaveValue("1");
  await resolution.selectOptions("0.25");
  await expect.poll(() => canvas.width).toBe(Math.floor(native / 4));
  // Escape closes the native picker without dismissing its enclosing popover.
  await resolution.click();
  await expect.element(resolution.getByRole("option", { selected: true })).toBeVisible();
  await userEvent.keyboard("{Escape}");
  await expect.element(resolution).toHaveFocus();
  await expect.element(resolution).toHaveValue("0.25");
  await resolution.selectOptions("auto");
  await expect.poll(() => canvas.width).toBe(native);
  await section("navigation").click();
  await select("Navigation").selectOptions("free");
  await button("Close settings").click();
  const distance = input("distance");
  const initialDistance = distance.valueAsNumber;
  canvas.focus();
  await userEvent.keyboard("{w>}");
  await expect.poll(() => distance.valueAsNumber).toBeLessThan(initialDistance);
  window.dispatchEvent(new Event("blur"));
  const stopped = distance.value;
  await new Promise(requestAnimationFrame);
  await userEvent.keyboard("{/w}");
  expect(distance.value).toBe(stopped);
}, 20_000);

test("rejected observer edits leave the accepted view and keyboard focus accessible", async ({
  mount,
  root,
}) => {
  await mount(390, 844, { resolution: 0.25 });
  await button("Settings").click();
  await section("distance").click();
  const disk = initialSession.view.scene.prepared.disk;
  const radius = (disk.inner + disk.outer) / 2;
  await setQuantity(/^Signed radius/, radius);
  const inclination = input("inclination");
  const before = inclination.value;
  await setQuantity(/^Inclination/, 90);
  expect(inclination.value).toBe(before);
  const feedback = element(root, "#feedback", HTMLElement);
  await expect.element(feedback).toBeVisible();
  await expect.element(feedback).not.toBeEmptyDOMElement();
  const bounds = feedback.getBoundingClientRect();
  expect(document.elementFromPoint(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2)).toBe(
    feedback,
  );
  expectSettingsToFit();

  await section("exposure").click();
  await userEvent.keyboard("{Shift>}{Tab}{/Shift}");
  const medium = section("plasma-mode");
  await expect.element(medium).toHaveFocus();
  expect(medium.element().getBoundingClientRect().top).toBeGreaterThanOrEqual(bounds.bottom);
  await exposure.click();
  await userEvent.keyboard("{Home}");
  const minimum = input("exposure").min;
  await expect.element(exposure).toHaveValue(minimum);
  await button("Close settings").click();
  const { view } = await sharedView();
  expect(view.exposureEV).toBe(Number(minimum));
  expect(view.scene.observer.radius).toBe(radius);
  expect(view.scene.observer.inclination).toBe(initialSession.view.scene.observer.inclination);
});

test("switching to coordinate velocity uses the launch event even after a chart change", async ({
  mount,
}) => {
  const { view } = initialSession;
  const placement = { ...view.scene.observer, radius: 3 };
  function falling(properTime: number) {
    const result = createScene({
      ...view.scene,
      observer: {
        ...placement,
        motion: { kind: "freefall", velocity: [0.8, 0, 0.3], properTime, orientation: "local" },
      },
    });
    assert(result.ok);
    return result.value;
  }
  const scene = falling(1);
  expect(scene.prepared.geometry.point.chart).not.toBe(placement.chart);
  await mount(800, 600, { view: { ...view, scene }, resolution: 0.25 });
  await button("Settings").click();
  await section("observer-model").click();
  await select("Observer").selectOptions("custom");
  await button("Close settings").click();
  const { observer, prepared } = (await sharedView()).view.scene;
  expect(observer).toMatchObject({ ...placement, motion: { kind: "custom" } });
  const launch = falling(0).prepared.frame.velocity;
  expect(prepared.frame.velocity).toEqual(launch.map((x) => expect.closeTo(x, 5)));
});

test("editing the flare clock pauses playback and shares the exact shutter midpoint", async ({
  mount,
}) => {
  await mount(390, 844, { view: presets.echo.view, motion: "playing", resolution: 0.25 });
  const epoch = input("epoch");
  const midpoint = 147.99719;
  await page.getByRole("spinbutton", { name: /^Epoch/ }).fill(String(midpoint));
  // A visibility update during an edit must leave the pending number alone.
  document.dispatchEvent(new Event("visibilitychange"));
  await userEvent.keyboard("{Enter}");
  await expect.element(button("Play")).toBeVisible();
  await expect.element(epoch).toHaveFocus();
  await button("Settings").click();
  await section("shutter").click();
  await setQuantity(/^Shutter time/, 2.5);
  await button("Close settings").click();
  const { view } = await sharedView();
  expect(view).toMatchObject({ time: midpoint, shutter: 2.5 });
  await select("Diagnostic view").selectOptions("vacuum");
  await expect.element(epoch).not.toBeVisible();
  await select("Diagnostic view").selectOptions("image");
  await expect.element(epoch).toBeVisible();
  expect((await sharedView()).view.time).toBe(midpoint);
});

test("a preset supersedes a pending file read and Back restores the shared view atomically", async ({
  mount,
  root,
  onTestFinished,
}) => {
  const url = location.href;
  onTestFinished(() => history.replaceState(null, "", url));
  const { canvas } = await mount(390, 844, { view: presets.blue.view, resolution: 0.25 });
  const { hash } = await sharedView();
  await button("Views").click();
  await expect.element(button("Close views")).toHaveFocus();
  await userEvent.keyboard("{Shift>}{Tab}{/Shift}");
  await expect.element(button("Views")).toHaveFocus();
  const panel = element(root, "#views-panel", HTMLElement);
  await expect.element(panel).not.toBeVisible();
  await userEvent.keyboard("{Enter}");
  await expect.element(panel).toBeVisible();

  // File selection and the newer preset must happen in the same task.
  const file = input("load-photo");
  const transfer = new DataTransfer();
  const record = { format: "nullray-photograph", version: 1, view: viewInput(presets.jets.view) };
  transfer.items.add(
    new File([JSON.stringify(record)], "observation.json", { type: "application/json" }),
  );
  file.files = transfer.files;
  file.dispatchEvent(new Event("change", { bubbles: true }));
  element(root, "[data-preset=echo]", HTMLButtonElement).click();
  await expect.poll(() => file.value).toBe("");
  await expect.element(canvas).toHaveFocus();
  await expect.element(panel).not.toBeVisible();

  // Back must discard the draft even when focus moves after the clock disappears.
  await page.getByRole("spinbutton", { name: /^Epoch/ }).fill("147.99719");
  history.back();
  await expect.element(input("epoch")).not.toBeVisible();
  expect(location.hash).toBe(hash);
  location.hash = "#view=invalid";
  await expect.element(element(root, "#feedback", HTMLElement)).not.toBeEmptyDOMElement();
  expect((await sharedView()).hash).toBe(hash);
});

test("photography uses native pixels and retains completed samples through display edits and inspection", async ({
  mount,
  root,
}) => {
  const { canvas } = await mount(390, 540, { resolution: 0.5 });
  const native = Math.round(innerWidth * devicePixelRatio);
  await expect.poll(() => canvas.width, { timeout: 10_000 }).toBe(Math.floor(native / 2));
  await button("Photograph").click();
  const save = button("Save PNG");
  await expect.element(save, { timeout: 20_000 }).toBeEnabled();
  expect(canvas.width).toBe(native);
  await button("Settings").click();
  await section("exposure").click();
  await exposure.click();
  await userEvent.keyboard("{Home}");
  await button("Close settings").click();
  await expect.element(save).toBeEnabled();
  const progress = element(root, "#photo-progress", HTMLProgressElement);
  expect(progress.value).toBe(progress.max);
  const card = element(root, "#photo-status", HTMLElement);
  await button("Inspect").click();
  await expect.element(element(root, "#ray-reading", HTMLElement)).not.toBeEmptyDOMElement();
  await expect.element(card).not.toBeVisible();
  await userEvent.keyboard("{Escape}");
  await expect.element(save).toBeEnabled();
  await button("Close photograph").click();
  await expect.element(button("Photograph")).toHaveFocus();
  await expect.poll(() => canvas.width).toBe(Math.floor(native / 2));
  await button("Photograph").click();
  await userEvent.keyboard("{Escape}");
  await expect.element(card).not.toBeVisible();
  await expect.element(button("Photograph")).toHaveFocus();
}, 40_000);

test("remount closes the inspector and resumes rendering on a fresh, resizable canvas", async ({
  mount,
  root,
}) => {
  const { canvas: first, remount } = await mount(568, 320);
  await expect
    .poll(() => first.width, { timeout: 10_000 })
    .toBe(Math.round(innerWidth * devicePixelRatio));
  await button("Inspect").click();
  await expect.element(first).toHaveFocus();
  await page.elementLocator(element(root, "#move-inspector", HTMLButtonElement)).click();
  // This direction was behind the inspector in short landscape windows.
  const position = { x: 426, y: 160 };
  await page.elementLocator(first).click({ position });
  const marker = element(root, "#ray-marker", HTMLElement);
  const { left, top, width, height } = marker.getBoundingClientRect();
  expect([left + width / 2, top + height / 2]).toEqual([position.x, position.y]);
  const canvas = remount();
  expect(canvas).not.toBe(first);
  await expect.element(marker).not.toBeVisible();
  await expect
    .poll(() => canvas.width, { timeout: 10_000 })
    .toBe(Math.round(innerWidth * devicePixelRatio));
  await expect.element(button("Play")).toBeVisible();

  canvas.style.display = "none";
  await expect.poll(() => canvas.clientWidth).toBe(0);
  await new Promise(requestAnimationFrame);
  canvas.style.display = "";
  await page.viewport(480, 568);
  await expect.poll(() => canvas.width).toBe(Math.round(innerWidth * devicePixelRatio));
  await button("Play").click();
  await expect
    .element(element(root, "#observation-state", HTMLElement))
    .toHaveAttribute("aria-busy", "false");
  await button("Pause").click();
  await expect.element(button("Play")).toHaveFocus();
}, 25_000);

test("comparison keeps the camera, epoch and fixed radii through invalid and cancelled edits", async ({
  mount,
  root,
}) => {
  const original = { ...initialSession.view, time: 39.25 };
  const { remount } = await mount(1000, 700, { view: original, resolution: 0.25 });
  await button("Compare").click();
  await setQuantity(/^Spin B/, -0.3);
  const feedback = element(root, "#compare-feedback", HTMLElement);
  await expect.element(feedback).toBeVisible();
  await expect.element(feedback).not.toBeEmptyDOMElement();
  await expect
    .element(page.getByRole("spinbutton", { name: /^Spin B/ }))
    .toHaveValue(original.scene.space.spin);
  await setQuantity(/^Spin B/, 0.7135);
  await expect.element(feedback).toBeEmptyDOMElement();
  await select("Both views").selectOptions("shadow");
  const boundary = element(root, "#critical-curve path", SVGPathElement);
  await expect.element(boundary).toBeVisible();
  await page.viewport(640, 320);
  await button("Comparison parameters").click();
  const a = input("variant-a"),
    b = input("variant-b");
  await page.elementLocator(a).click();
  await expect.element(a).toBeChecked();
  const status = element(root, "#compare-status", HTMLElement);
  await expect.element(status).toHaveAttribute("aria-busy", "false");
  const first = boundary.getBoundingClientRect();
  expect(
    element(root, "#comparison", HTMLDialogElement).getBoundingClientRect().top,
  ).toBeGreaterThan(first.bottom);
  await userEvent.keyboard("{ArrowRight}");
  await expect.element(b).toBeChecked();
  await expect.element(status).toHaveAttribute("aria-busy", "false");
  expect(boundary.getBoundingClientRect().x).not.toBe(first.x);
  await button("Keep B").click();

  await button("Compare").click();
  await setQuantity(/^Spin B/, 0.1);
  await userEvent.keyboard("{Escape}");
  const { view } = await sharedView();
  expect(view.scene.space.spin).toBe(Math.fround(0.7135));
  expect(view.scene.observer).toEqual(original.scene.observer);
  expect(view.scene.camera).toEqual(original.scene.camera);
  expect(view.scene.disk).toEqual(original.scene.disk);
  expect([view.time, view.diagnostic, view.exposureEV]).toEqual([
    original.time,
    "shadow",
    original.exposureEV,
  ]);
  await button("Compare").click();
  // Closing the dialog blurs a dirty input after the original preview is restored.
  await page.getByRole("spinbutton", { name: /^Spin B/ }).fill("0.5");
  remount();
  expect((await sharedView()).view.scene.space.spin).toBe(view.scene.space.spin);
}, 20_000);
