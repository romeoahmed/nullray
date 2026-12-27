import { horizonRadii, stationaryLimits } from "../physics/geometry.ts";
import type { RayPath, RayPoint } from "../physics/ray-path.ts";
import type { Scene } from "../scene/scene.ts";
import { decimal } from "./quantity.ts";

const namespace = "http://www.w3.org/2000/svg";
const ticks = [
  [-Infinity, "−∞"],
  [-3, "−3 M"],
  [0, "0"],
  [3, "3 M"],
  [Infinity, "+∞"],
] as const;
// Compactify both infinities while keeping a finite slope at r = 0.
// Radii ±3 M lie halfway between the origin and the corresponding end.
const x = (r: number) => 174 + 144 * Math.sign(r) * (1 - 1 / Math.sqrt(1 + Math.abs(r)));
const y = (theta: number) => 28 + (theta / Math.PI) * 156;

/**
 * Replace SVG contents with a signed-radius/polar-angle coordinate diagram.
 *
 * @remarks
 * The nonlinear radial scale preserves signed infinity. Segments join
 * accepted samples and only approximate horizon intersections. A dashed
 * continuation shows the computed angular limit for a Schwarzschild capture.
 */
export function drawTopology(target: SVGSVGElement, scene: Scene, ray: RayPath): void {
  const { space, prepared } = scene;
  const radius = prepared.geometry.point.radius;
  const nodes: SVGElement[] = [];
  const add = (name: string, attributes: Record<string, string | number>, content?: string) => {
    const node = document.createElementNS(namespace, name);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, String(value));
    }
    if (content !== undefined) {
      node.textContent = content;
    }
    nodes.push(node);
  };
  add("rect", {
    x: x(-Infinity),
    y: y(0),
    width: x(0) - x(-Infinity),
    height: 156,
    class: "negative-sheet",
  });
  for (const theta of [0, Math.PI / 2, Math.PI]) {
    add("path", { d: `M${x(-Infinity)},${y(theta)}H${x(Infinity)}`, class: "map-grid" });
  }
  for (const [r] of ticks) {
    add("path", { d: `M${x(r)},${y(0)}V${y(Math.PI)}`, class: "map-grid" });
  }
  if (space.roots.kind === "none") {
    // A horizonless ergoregion can span less than one degree. Follow
    // the circle in (r−1, |a| cos θ) through both joins instead of
    // clipping two independent curves at a fixed angular interval.
    const equator = stationaryLimits(space, Math.PI / 2);
    if (equator) {
      const extent = equator[1] - 1;
      // With a real equatorial root, a horizonless metric has nonzero spin.
      const span = Math.min(1, extent / Math.abs(space.spin));
      // Mark a point when the loop fits inside one diagram stroke.
      if (x(equator[1]) - x(equator[0]) < 1.5 && y(Math.acos(-span)) - y(Math.acos(span)) < 1.5) {
        add("circle", { cx: x(1), cy: y(Math.PI / 2), r: 2, class: "stationary-point" });
      } else {
        let d = "";
        for (let i = 0; i < 360; i++) {
          const phase = (i / 180) * Math.PI;
          const r = 1 + extent * Math.sin(phase);
          const theta = Math.acos(span * Math.cos(phase));
          d += `${i ? "L" : "M"}${x(r)},${y(theta)}`;
        }
        add("path", { d: d + "Z", class: "stationary-surface" });
      }
    }
  } else if (space.spin !== 0) {
    // For a spherical black hole the horizon strokes cover these limits.
    const curves = ["", ""];
    for (let i = 0; i <= 180; i++) {
      const theta = (i / 180) * Math.PI;
      const limits = stationaryLimits(space, theta);
      if (limits) {
        for (const branch of [0, 1] as const) {
          curves[branch] += `${i ? "L" : "M"}${x(limits[branch])},${y(theta)}`;
        }
      }
    }
    for (const d of curves) {
      add("path", { d, class: "stationary-surface" });
    }
  }
  for (const r of horizonRadii(space.roots)) {
    add("path", { d: `M${x(r)},${y(0)}V${y(Math.PI)}`, class: "horizon-surface" });
  }
  if (space.spin === 0) {
    add("path", { d: `M${x(0)},${y(0)}V${y(Math.PI)}`, class: "singular-surface" });
  } else {
    add("circle", { cx: x(0), cy: y(Math.PI / 2), r: 4, class: "singular-surface" });
  }
  const curve = (points: readonly Pick<RayPoint, "radius" | "inclination">[]) =>
    points
      .map(({ radius: r, inclination }, i) => `${i === 0 ? "M" : "L"}${x(r)},${y(inclination)}`)
      .join("");
  add("path", { d: curve(ray.points), class: "map-ray" });
  if (ray.captureArc.length) {
    add("path", { d: curve(ray.captureArc), class: "map-ray map-arc" });
  }
  add("circle", {
    cx: x(radius),
    cy: y(prepared.geometry.point.inclination),
    r: 4,
    class: "map-observer",
  });
  add("text", { x: 30, y: 16 }, "Negative r");
  add("text", { x: 254, y: 16 }, "Positive r");
  add("text", { x: 10, y: 32 }, "N");
  add("text", { x: 10, y: 110 }, "Eq");
  add("text", { x: 10, y: 188 }, "S");
  for (const [r, label] of ticks) {
    add("text", { x: x(r), y: 204, "text-anchor": "middle" }, label);
  }
  add("text", { x: 174, y: 225, "text-anchor": "middle" }, `Observer r = ${decimal(radius)} M`);
  target.replaceChildren(...nodes);
}
