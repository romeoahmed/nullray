import { oneOf } from "../scene/decode.ts";
import { createScene } from "../scene/scene.ts";
import type { Scene } from "../scene/scene.ts";
import { shadowCurve, shadowUnavailable } from "../scene/shadow.ts";
import type { SavedView } from "../scene/view.ts";
import { element } from "./elements.ts";
import { bindQuantity, decimal } from "./quantity.ts";

const modes = ["image", "vacuum", "shadow"] as const;
type Mode = (typeof modes)[number];

/** Cartesian KS components of the comoving sight line depend on the local tetrad. */
function metrics({ space, prepared, camera }: Scene) {
  const {
    geometry: { point },
    frame,
    emittingEdge,
    timeOffset,
  } = prepared;
  const [r, t, p] = camera.forward;
  const axis = ([0, 1, 2, 3] as const).map(
    (i) => r * frame.radial[i] + t * frame.polar[i] + p * frame.azimuthal[i],
  );
  const { roots } = space;
  const orbit =
    prepared.isco === null
      ? roots.kind === "extremal"
        ? "1 (limit)"
        : "—"
      : decimal(prepared.isco);
  const horizons = { pair: "Pair", extremal: "Extremal", single: "Single", none: "None" } as const;
  const values: [string, string][] = [
    ["Spin", decimal(space.spin)],
    ["Charge", decimal(space.charge)],
    ["Horizons", horizons[roots.kind]],
    ["Outer r+ (M)", roots.kind === "none" ? "—" : decimal(roots.outer, 8)],
    ["Inner r− (M)", roots.kind === "pair" ? decimal(roots.inner, 8) : "—"],
    ["ISCO (M)", orbit],
    ["Inner edge (M)", decimal(emittingEdge)],
    ["Observer r (M)", decimal(point.radius)],
    ["Observer θ (°)", decimal((point.inclination * 180) / Math.PI)],
    ["Clock offset (M)", decimal(timeOffset)],
    ["Chart", point.chart],
  ];
  for (const [name, vector] of [
    ["Velocity", frame.velocity],
    ["Sight", axis],
  ] as const) {
    for (const [i, component] of vector.entries()) {
      values.push([`${name} ${"TXYZ"[i]}`, decimal(component, 6)]);
    }
  }
  return values;
}

/**
 * Preview a pair derived from one frozen input record. The modal keeps
 * navigation and source controls inert. Cancel restores the original view.
 */
export function bindComparison(
  root: HTMLElement,
  snapshot: () => SavedView,
  preview: (view: SavedView) => void,
  signal: AbortSignal,
) {
  const dialog = element(root, "#comparison", HTMLDialogElement);
  const a = element(dialog, "#variant-a", HTMLInputElement);
  const b = element(dialog, "#variant-b", HTMLInputElement);
  const mode = element(dialog, "#comparison-view", HTMLSelectElement);
  const toggle = element(dialog, "#toggle-parameters", HTMLButtonElement);
  const body = element(dialog, ".panel-body", HTMLElement);
  const parameters = element(dialog, "#comparison-parameters", HTMLElement);
  const keep = element(dialog, "#keep-comparison", HTMLButtonElement);
  const feedback = element(dialog, "#compare-feedback", HTMLElement);
  const status = element(dialog, "#compare-status", HTMLElement);
  const table = element(dialog, "tbody", HTMLTableSectionElement);
  let original: SavedView;
  let adjusted: Scene;
  let diagnostic: Mode;
  let committed = false;
  const options = { signal };
  const setSpin = bindQuantity(dialog, "compare-spin", (value) => change("spin", value), signal);
  const setCharge = bindQuantity(
    dialog,
    "compare-charge",
    (value) => change("charge", value),
    signal,
  );

  function expand(open: boolean) {
    parameters.hidden = !open;
    toggle.ariaExpanded = String(open);
    toggle.title = open ? "Hide parameters" : "Show parameters";
    body.scrollTop = 0;
  }
  toggle.addEventListener("click", () => expand(parameters.hidden === true), options);
  function updateStatus(ready: boolean) {
    status.ariaBusy = String(!ready);
    status.textContent = `${a.checked ? "A" : "B"} · ${ready ? "Settled" : "Tracing"} · ${decimal(original.time)} M`;
  }
  function show() {
    feedback.textContent = "";
    mode.value = diagnostic;
    keep.textContent = a.checked ? "Keep A" : "Keep B";
    updateStatus(false);
    preview({ ...original, diagnostic, scene: a.checked ? original.scene : adjusted });
  }
  function syncMetrics() {
    setSpin(adjusted.space.spin);
    setCharge(adjusted.space.charge);
    const other = metrics(adjusted);
    table.replaceChildren(
      ...metrics(original.scene).map(([key, value], index) => {
        const row = document.createElement("tr");
        const heading = document.createElement("th");
        heading.scope = "row";
        heading.textContent = key;
        row.append(heading);
        row.insertCell().textContent = value;
        row.insertCell().textContent = other[index]?.[1] ?? "";
        return row;
      }),
    );
  }
  function change(key: "spin" | "charge", value: number) {
    // Closing the dialog can commit the focused number after rollback.
    if (!dialog.open) {
      return;
    }
    const result = createScene(
      { ...original.scene, space: { ...adjusted.space, [key]: value } },
      adjusted,
    );
    if (!result.ok) {
      feedback.textContent = result.error;
    } else if (diagnostic === "shadow" && !shadowCurve(result.value)) {
      feedback.textContent = shadowUnavailable;
    } else {
      adjusted = result.value;
      b.checked = true;
      show();
    }
    syncMetrics();
  }
  dialog.addEventListener(
    "beforetoggle",
    (event) => {
      if (event.newState === "open") {
        expand(true);
        original = snapshot();
        adjusted = original.scene;
        diagnostic = oneOf(original.diagnostic, modes) ? original.diagnostic : "image";
        b.checked = true;
        committed = false;
        syncMetrics();
        show();
      } else if (!committed) {
        preview(original);
      }
    },
    options,
  );
  mode.addEventListener(
    "change",
    () => {
      const choice = mode.value;
      if (choice === "shadow" && (!shadowCurve(original.scene) || !shadowCurve(adjusted))) {
        mode.value = diagnostic;
        feedback.textContent = shadowUnavailable;
      } else if (oneOf(choice, modes)) {
        diagnostic = choice;
        show();
      }
    },
    options,
  );
  a.addEventListener("change", show, options);
  b.addEventListener("change", show, options);
  function commit() {
    committed = true;
    dialog.close();
  }
  keep.addEventListener("click", commit, options);
  return {
    close: () => dialog.close(),
    update(ready: boolean) {
      if (dialog.open) {
        updateStatus(ready);
      }
    },
  };
}
