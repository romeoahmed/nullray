import { element } from "./elements.ts";

/** Keep adjacent f32 controls distinct unless the caller requests a shorter reading. */
export function decimal(value: number, digits?: number): string {
  const scaled = Math.abs(value);
  let precision = digits ?? 7;
  let rounded = Number(value.toPrecision(precision));
  if (digits === undefined && Math.fround(value) === value) {
    while (Math.fround(rounded) !== value && precision < 9) {
      rounded = Number(value.toPrecision(++precision));
    }
  }
  return scaled >= 1e6 || (scaled > 0 && scaled < 1e-4) ? rounded.toExponential() : String(rounded);
}

/**
 * Pair a native slider with an unconstrained numeric entry in physical units.
 *
 * @remarks
 * Only the slider uses nonlinear scales or step rounding. The domain owner accepts
 * or rejects an edit and calls the returned setter with the accepted value.
 * The exact field exposes the unrounded number on focus.
 */
export function bindQuantity(
  root: HTMLElement,
  id: string,
  change: (value: number) => void,
  signal: AbortSignal,
) {
  const slider = element(root, `#${id}`, HTMLInputElement);
  const row = slider.closest(".quantity");
  if (!row) {
    throw new Error(`Missing quantity for ${id}`);
  }
  const input = element(row, "input[type=number]", HTMLInputElement);
  const name = element(row, "label", HTMLLabelElement).textContent.trim();
  const unit = element(row, ".value", HTMLElement).textContent.trim();
  const spoken =
    unit === "rg"
      ? "gravitational radii"
      : unit === "cm−3"
        ? "per cubic centimeter"
        : unit === "M☉"
          ? "solar masses"
          : unit;
  input.ariaLabel = `${name}, exact value${spoken ? " in " + spoken : ""}`;
  const scale = slider.dataset.scale;
  const low = Number(slider.min),
    high = Number(slider.max);
  // A fourth-power slider reaches zero, yet leaves room for faint skies.
  const fromSlider = (x: number) =>
    scale === "log" ? 10 ** x : scale === "quartic" ? high * (x / high) ** 4 : x;
  const toSlider = (x: number) =>
    scale === "log" ? Math.log10(x) : scale === "quartic" ? high * (x / high) ** 0.25 : x;
  let accepted: number;
  const options = { signal };
  slider.addEventListener(
    "input",
    () => {
      change(fromSlider(slider.valueAsNumber));
    },
    options,
  );
  input.addEventListener(
    "focus",
    () => {
      input.value = String(accepted);
      input.select();
    },
    options,
  );
  input.addEventListener("change", () => change(input.valueAsNumber), options);
  input.addEventListener(
    "blur",
    () => {
      input.value = decimal(accepted);
    },
    options,
  );
  input.addEventListener(
    "keydown",
    (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        input.value = String(accepted);
        input.blur();
        slider.focus({ preventScroll: true });
      } else if (event.key === "Enter") {
        event.preventDefault();
        input.blur();
        slider.focus({ preventScroll: true });
      }
    },
    options,
  );
  return (value: number) => {
    accepted = value;
    const coordinate = toSlider(value);
    // A value typed beyond the usual range extends the track. Keep that
    // scale fixed while a pointer drags the thumb back into range.
    if (!slider.matches(":active") && !row.hasAttribute("data-adjusting")) {
      slider.min = String(Math.min(low, coordinate));
      slider.max = String(Math.max(high, coordinate));
    }
    slider.value = String(coordinate);
    slider.ariaValueText = `${decimal(value)} ${spoken}`.trim();
    input.value = input === document.activeElement ? String(value) : decimal(value);
  };
}
