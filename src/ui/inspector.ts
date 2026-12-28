import { chartPrimitives } from "../physics/atlas.ts";
import type { RayPath, RayPoint } from "../physics/ray-path.ts";
import type { RenderEvent } from "../runtime/protocol.ts";
import type { Scene } from "../scene/scene.ts";
import { watchClose } from "./close-request.ts";
import { element } from "./elements.ts";
import { decimal } from "./quantity.ts";
import { drawTopology } from "./topology.ts";

const endings = {
  infinity: "Distant sky",
  surface: "Disk surface",
  singularity: "Singularity",
  opacity: "Volume extinction",
  "source-free": "No source reachable",
  unresolved: "Unresolved",
  horizon: "Outer horizon",
} satisfies Record<RayPath["kind"], string>;
const emitters = { sky: "Distant sky", surface: "Disk surface", disk: "Disk volume", jet: "Jet" };

type Selection = Extract<RenderEvent, { type: "ray-path" | "inspect-error" }>;
type Point = readonly [number, number];

function blockLabel({ block, universe, side }: RayPoint): string {
  switch (block) {
    case "naked":
      return "Horizonless";
    case "disconnected":
      return "Disconnected";
    case "black-hole":
      return `Black hole ${universe}`;
    case "white-hole":
      return `White hole ${universe}`;
    case "exterior":
    case "interior":
      return `${block} ${universe} · ${side === 1 ? "+" : "−"}`;
  }
}

/** Show block visits in order. A trapped ray can traverse hundreds of blocks. */
function blockSequence(points: readonly RayPoint[]) {
  const blocks: string[] = [];
  for (const point of points) {
    const label = blockLabel(point);
    if (label !== blocks.at(-1)) {
      blocks.push(label);
    }
  }
  const line = document.createElement("p");
  line.className = "hint";
  line.textContent = blocks.join(" → ");
  if (blocks.length <= 5) {
    return line;
  }
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = `${blocks.length} recorded block visits`;
  details.append(summary, line);
  return details;
}

function readings({ path, time, point }: Extract<Selection, { type: "ray-path" }>, scene: Scene) {
  const { frequency, transmission, points, equatorialCrossings, kind } = path;
  const last = points.at(-1);
  const prefix = kind === "unresolved" || kind === "source-free";
  const values: [string, string][] = [
    [
      "Trace result",
      kind === "infinity" && last && last.radius < 0 ? "Negative infinity" : endings[kind],
    ],
    ["Frequency source", frequency ? emitters[frequency.source] : "None"],
  ];
  if (frequency) {
    values.push(["Frequency shift", `${decimal(frequency.shift, 6)}×`]);
    if (frequency.source !== "sky") {
      values.push(["Source radius", `${decimal(frequency.radius, 6)} M`]);
    }
  }
  if (last && kind === "surface") {
    // The frequency readout may refer to foreground material on this ray.
    if (last.chart === "ingoing") {
      values.push(["Surface time w", `${decimal(last.time, 6)} M`]);
    } else if (last.chart === "outgoing") {
      const shift = chartPrimitives(scene.space, last.radius);
      if (shift) {
        values.push(["Surface time w", `${decimal(last.time + 2 * shift[1], 6)} M`]);
      }
    }
  }
  values.push(["Transmission", kind === "opacity" ? "Rounded to zero" : decimal(transmission, 5)]);
  if (last && (last.block === "exterior" || last.block === "interior")) {
    values.push([prefix ? "Last sampled block" : "Final block", blockLabel(last)]);
  }
  values.push(
    [prefix ? "Crossings so far" : "Equatorial crossings", String(equatorialCrossings)],
    ["Epoch", `${decimal(time)} M`],
    ["Image point", point.map((x) => `${decimal(100 * x, 4)}%`).join(" · ")],
  );
  return values.flatMap(([title, value]) => {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = title;
    dd.textContent = value;
    return [dt, dd];
  });
}

/**
 * Inspect one unjittered ray at a time. A manual popover survives canvas
 * pointer-up and the client discards superseded results within one revision.
 */
export function bindInspector(
  root: HTMLElement,
  canvas: HTMLCanvasElement,
  freeze: () => void,
  client: { inspect(point: Point): void; cancelInspection(): void },
  signal: AbortSignal,
) {
  const panel = element(root, "#inspector", HTMLElement);
  const body = element(panel, ".panel-body", HTMLElement);
  const opener = element(root, "#inspect-ray", HTMLButtonElement);
  const movePanel = element(panel, "#move-inspector", HTMLButtonElement);
  const center = element(root, "#center-ray", HTMLButtonElement);
  const marker = element(root, "#ray-marker", HTMLElement);
  const status = element(root, "#ray-status", HTMLElement);
  const route = element(root, "#ray-route", HTMLElement);
  const reading = element(root, "#ray-reading", HTMLElement);
  const map = element(root, "#topology-map", SVGSVGElement);
  const details = element(panel, "#ray-map", HTMLDetailsElement);
  const navigation = canvas.getAttribute("aria-describedby") ?? "";
  const active = () => panel.matches(":popover-open");
  details.addEventListener(
    "toggle",
    () => {
      if (details.open) {
        map.scrollIntoView({ block: "nearest" });
      }
    },
    { signal },
  );
  const closeRequests = watchClose(signal, () => {
    panel.hidePopover();
    opener.focus({ preventScroll: true });
  });
  let point: Point = [0.5, 0.5];
  const select = (next: Point) => {
    point = next;
    marker.style.left = `${point[0] * 100}%`;
    marker.style.top = `${point[1] * 100}%`;
    marker.hidden = false;
    // Keep the previous row heights while tracing so the map stays in view.
    reading.ariaBusy = "true";
    status.textContent = "Tracing one ray…";
    route.textContent = "";
    map.replaceChildren();
    client.inspect(point);
  };
  const dismiss = () => {
    client.cancelInspection();
    reading.replaceChildren();
    marker.hidden = true;
    canvas.classList.remove("inspecting");
    canvas.setAttribute("aria-describedby", navigation);
  };
  panel.addEventListener(
    "beforetoggle",
    (event) => {
      closeRequests(event.newState === "open");
      if (event.newState === "open") {
        panel.removeAttribute("data-opposite");
        freeze();
        details.open = false;
        body.scrollTop = 0;
        select([0.5, 0.5]);
      } else {
        dismiss();
        if (panel.contains(document.activeElement)) {
          opener.focus({ preventScroll: true });
        }
      }
    },
    { signal },
  );
  panel.addEventListener(
    "toggle",
    () => {
      if (active()) {
        canvas.classList.add("inspecting");
        canvas.setAttribute("aria-describedby", "pick-hint");
        canvas.focus({ preventScroll: true });
      }
    },
    { signal },
  );
  signal.addEventListener("abort", dismiss, { once: true });
  movePanel.addEventListener(
    "click",
    () => {
      panel.toggleAttribute("data-opposite");
      canvas.focus({ preventScroll: true });
    },
    { signal },
  );
  center.addEventListener(
    "click",
    () => {
      body.scrollTop = 0;
      select([0.5, 0.5]);
      canvas.focus({ preventScroll: true });
    },
    { signal },
  );
  canvas.addEventListener(
    "pointerdown",
    (event) => {
      if (!active()) {
        return;
      }
      event.stopImmediatePropagation();
      if (event.button === 0 && event.isPrimary) {
        event.preventDefault();
        const box = canvas.getBoundingClientRect();
        select([(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height]);
        canvas.focus({ preventScroll: true });
      }
    },
    { signal, capture: true },
  );
  canvas.addEventListener(
    "keydown",
    (event) => {
      if (!active() || event.altKey || event.metaKey || event.ctrlKey) {
        return;
      }
      const dx = Number(event.key === "ArrowRight") - Number(event.key === "ArrowLeft");
      const dy = Number(event.key === "ArrowDown") - Number(event.key === "ArrowUp");
      if (dx || dy) {
        event.preventDefault();
        event.stopImmediatePropagation();
        const move = (p: number, delta: number, size: number) =>
          Math.min(1, Math.max(0, p + (delta * (event.shiftKey ? 10 : 1)) / size));
        select([move(point[0], dx, canvas.width), move(point[1], dy, canvas.height)]);
      }
    },
    { signal, capture: true },
  );
  return {
    close() {
      if (active()) {
        panel.hidePopover();
      }
    },
    refresh() {
      if (active()) {
        select(point);
      }
    },
    receive(event: Selection, scene: Scene) {
      if (!active()) {
        return;
      }
      reading.ariaBusy = null;
      if (event.type === "inspect-error") {
        reading.replaceChildren();
        status.textContent = event.message;
        return;
      }
      const { path } = event;
      drawTopology(map, scene, path);
      reading.replaceChildren(...readings(event, scene));
      const source = path.frequency?.source;
      status.textContent =
        source === "disk" || source === "jet"
          ? "One unjittered ray. Shift at the strongest local contribution per affine length."
          : "One unjittered ray through the selected point.";
      route.replaceChildren(blockSequence(path.points));
      if (details.open && body.scrollTop > 0) {
        map.scrollIntoView({ block: "nearest" });
      }
    },
  };
}
