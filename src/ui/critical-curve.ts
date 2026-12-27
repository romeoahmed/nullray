import type { CompletedFrame } from "../runtime/protocol.ts";
import type { Scene } from "../scene/scene.ts";
import { criticalSegments } from "../scene/shadow.ts";
import type { SavedView } from "../scene/view.ts";
import { element } from "./elements.ts";

const coordinates = ([x, y]: readonly [number, number]) => `${x.toFixed(3)} ${y.toFixed(3)}`;

/** Align the analytic locus with the completed raster, including aspect rounding at fixed scales. */
export function bindCriticalCurve(root: HTMLElement) {
  const svg = element(root, "#critical-curve", SVGSVGElement);
  const path = element(svg, "path", SVGPathElement);
  let scene: Scene | undefined;
  let width = 0;
  let height = 0;
  return (view: SavedView, frame?: CompletedFrame) => {
    const visible = view.diagnostic === "shadow" && frame;
    svg.toggleAttribute("hidden", !visible);
    if (!visible || (scene === view.scene && frame.width === width && frame.height === height)) {
      return;
    }
    scene = view.scene;
    width = frame.width;
    height = frame.height;
    svg.setAttribute("viewBox", `${-width / 2} ${-height / 2} ${width} ${height}`);
    let d = "";
    let previous: readonly [number, number] | undefined;
    for (const [a, b] of criticalSegments(scene, width, height)) {
      if (previous !== a) {
        d += `M${coordinates(a)}`;
      }
      d += `L${coordinates(b)}`;
      previous = b;
    }
    path.setAttribute("d", d);
  };
}
