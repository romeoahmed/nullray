import {
  createElement,
  ArrowLeftRight,
  Camera,
  Columns2,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  Images,
  Pause,
  Play,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  X,
} from "lucide";

const icons = {
  ArrowLeftRight,
  Camera,
  Columns2,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  Images,
  Pause,
  Play,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  X,
};

/** Fill decorative slots once per mount. The button owns its accessible name. */
export function mountIcons(root: HTMLElement): void {
  for (const [name, icon] of Object.entries(icons)) {
    for (const slot of root.querySelectorAll(`[data-icon="${name}"]`)) {
      slot.replaceChildren(
        createElement(icon, {
          width: 18,
          height: 18,
          "stroke-width": 2,
          "aria-hidden": "true",
          focusable: "false",
        }),
      );
    }
  }
}
