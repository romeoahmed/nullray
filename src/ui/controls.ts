import { matchingAccretionRate } from "../physics/disk.ts";
import type { Jet } from "../physics/jet.ts";
import { oneOf } from "../scene/decode.ts";
import { diskModels, hasDiskStructure } from "../scene/disk.ts";
import type { Disk } from "../scene/disk.ts";
import { initialJet } from "../scene/jet.ts";
import { initialPlasma } from "../scene/plasma.ts";
import type { PhysicalObserver } from "../scene/preparation.ts";
import { viewChoices, isReference, isPhotographic } from "../scene/presentation.ts";
import type { Observer } from "../scene/scene.ts";
import type { Action, Session } from "../scene/session.ts";
import { element } from "./elements.ts";
import { bindQuantity, decimal } from "./quantity.ts";
import { diskLimitText } from "./readouts.ts";

const degrees = (radians: number) => (radians * 180) / Math.PI;
const radians = (angle: number) => (angle * Math.PI) / 180;

const emissionHints = {
  prescribed:
    "Zero height gives an opaque surface. A disk with finite thickness emits and absorbs light throughout its volume.",
  plunge:
    "The gas drifts inward across the ISCO under finite stress. Peak temperature refers to the circular disk.",
  flare:
    "The pulse peaks halfway across the annulus at ingoing time zero. Scrub Epoch to follow its images.",
};

// Touch drags on a native range can continue without matching :active.
// Follow capture on both panels, including release after pointercancel.
function adjustment({ target, type }: PointerEvent) {
  if (target instanceof HTMLInputElement && target.type === "range") {
    target.closest(".quantity")?.toggleAttribute("data-adjusting", type === "gotpointercapture");
  }
}

/**
 * Bind native controls to domain actions under the caller's abort signal.
 *
 * @returns A synchronizer that restores controls from accepted state after either
 * success or rejection, using one session snapshot for every control. Action
 * transforms receive the current session explicitly; the DOM never owns scene state.
 */
export function bindControls(
  root: HTMLElement,
  current: () => Session,
  dispatch: (action: Action) => void,
  signal: AbortSignal,
): () => void {
  root.addEventListener("gotpointercapture", adjustment, { signal });
  root.addEventListener("lostpointercapture", adjustment, { signal });
  signal.addEventListener(
    "abort",
    () => {
      for (const row of root.querySelectorAll("[data-adjusting]")) {
        row.removeAttribute("data-adjusting");
      }
    },
    { once: true },
  );

  const sync: ((state: Session) => void)[] = [];
  const range = (
    id: string,
    read: (state: Session) => number | null,
    action: (state: Session, value: number) => Action,
  ) => {
    const set = bindQuantity(root, id, (value) => dispatch(action(current(), value)), signal);
    sync.push((state) => {
      const value = read(state);
      if (value !== null) {
        set(value);
      }
    });
  };
  const select = <T extends string>(
    id: string,
    choices: readonly T[],
    read: (state: Session) => T,
    action: (state: Session, value: T) => Action,
  ) => {
    const input = element(root, `#${id}`, HTMLSelectElement);
    input.addEventListener(
      "change",
      () => {
        const value = input.value;
        if (oneOf(value, choices)) {
          dispatch(action(current(), value));
        }
      },
      { signal },
    );
    sync.push((state) => {
      input.value = read(state);
    });
  };
  for (const key of ["spin", "charge"] as const) {
    range(
      key,
      ({ view }) => view.scene.space[key],
      ({ view }, value) => ({
        type: "scene",
        value: {
          ...view.scene,
          space: { ...view.scene.space, [key]: value },
        },
      }),
    );
  }
  select(
    "navigation",
    viewChoices.navigation,
    ({ view }) => view.navigation,
    (_, value) => ({ type: "navigation", value }),
  );
  select(
    "observer-model",
    ["zamo", "static", "regular", "freefall", "custom"],
    ({ view }) => view.scene.observer.motion.kind,
    ({ view: { scene } }, kind) => {
      const u = scene.prepared.initialVelocity;
      const motion: PhysicalObserver =
        kind === "freefall"
          ? { kind, velocity: [0, 0, 0], properTime: 0, orientation: "gyroscope" }
          : kind === "custom"
            ? { kind, velocity: [u[1] / u[0], u[2] / u[0], u[3] / u[0]] }
            : { kind };
      return { type: "scene", value: { ...scene, observer: { ...scene.observer, motion } } };
    },
  );
  select(
    "observer-chart",
    ["ingoing", "outgoing"],
    ({ view }) => view.scene.observer.chart,
    ({ view: { scene } }, chart) => {
      return { type: "scene", value: { ...scene, observer: { ...scene.observer, chart } } };
    },
  );
  select(
    "orientation",
    ["gyroscope", "local"] as const,
    ({ view }) => {
      const { motion } = view.scene.observer;
      return motion.kind === "freefall" ? motion.orientation : "gyroscope";
    },
    ({ view: { scene } }, orientation) => {
      const { motion } = scene.observer;
      return {
        type: "scene",
        value: {
          ...scene,
          observer: {
            ...scene.observer,
            motion: motion.kind === "freefall" ? { ...motion, orientation } : motion,
          },
        },
      };
    },
  );
  const velocityGroup = element(root, "#observer-velocity", HTMLDivElement);
  const clockGroup = element(root, "#observer-clock", HTMLDivElement);
  const velocityHint = element(root, "#velocity-hint", HTMLParagraphElement);
  for (const axis of [0, 1, 2] as const) {
    const input = element(root, `#velocity-${axis}`, HTMLInputElement);
    const label = element(root, `#velocity-${axis}-label`, HTMLLabelElement);
    input.addEventListener(
      "change",
      () => {
        const { scene } = current().view;
        const motion = scene.observer.motion;
        if (motion.kind !== "custom" && motion.kind !== "freefall") {
          return;
        }
        const velocity: [number, number, number] = [...motion.velocity];
        velocity[axis] = input.valueAsNumber;
        dispatch({
          type: "scene",
          value: {
            ...scene,
            observer: {
              ...scene.observer,
              motion: { ...motion, velocity },
            },
          },
        });
      },
      { signal },
    );
    sync.push(({ view }) => {
      const motion = view.scene.observer.motion;
      input.value = String(
        motion.kind === "custom" || motion.kind === "freefall" ? motion.velocity[axis] : 0,
      );
      label.textContent =
        motion.kind === "freefall"
          ? (
              ["Local radial velocity", "Local polar velocity", "Local azimuthal velocity"] as const
            )[axis]
          : (["Velocity X", "Velocity Y", "Velocity Z"] as const)[axis];
    });
  }
  sync.push(({ view }) => {
    const motion = view.scene.observer.motion;
    velocityGroup.hidden = motion.kind !== "custom" && motion.kind !== "freefall";
    clockGroup.hidden = motion.kind !== "freefall";
    velocityHint.textContent =
      motion.kind === "freefall"
        ? "Enter velocity in units of c in the regular frame at launch. A gyroscope carries the camera axes along the path. The local rest frame sets them at arrival."
        : "d(X,Y,Z)/dT in the selected Cartesian Kerr–Schild chart. The complete velocity must be future timelike.";
  });
  range(
    "proper-time",
    ({ view }) =>
      view.scene.observer.motion.kind === "freefall" ? view.scene.observer.motion.properTime : 0,
    ({ view }, properTime) => {
      const motion = view.scene.observer.motion;
      return {
        type: "scene",
        value: {
          ...view.scene,
          observer: {
            ...view.scene.observer,
            motion: motion.kind === "freefall" ? { ...motion, properTime } : motion,
          },
        },
      };
    },
  );
  const observerRange = (
    id: string,
    read: (observer: Observer) => number,
    write: (value: number) => Partial<Observer>,
  ) =>
    range(
      id,
      ({ view }) => read(view.scene.observer),
      ({ view }, value) => ({
        type: "scene",
        value: { ...view.scene, observer: { ...view.scene.observer, ...write(value) } },
      }),
    );
  observerRange(
    "distance",
    (o) => o.radius,
    (radius) => ({ radius }),
  );
  for (const [id, key] of [
    ["inclination", "inclination"],
    ["azimuth", "azimuth"],
    ["fov", "fieldOfView"],
  ] as const) {
    observerRange(
      id,
      (observer) => degrees(observer[key]),
      (value) => ({ [key]: radians(value) }),
    );
  }
  range(
    "mass",
    ({ view }) => view.scene.massSolar,
    ({ view }, massSolar) => ({ type: "scene", value: { ...view.scene, massSolar } }),
  );
  select(
    "disk-mode",
    diskModels,
    ({ view }) => view.scene.disk.model,
    ({ view: { scene, appearance } }, model) => {
      const { outer } = scene.disk;
      const inner = model === "plunge" ? "isco" : scene.disk.inner;
      const disk: Disk =
        model === "steady"
          ? {
              model,
              inner,
              outer,
              accretionRate: matchingAccretionRate(
                scene.prepared.disk,
                scene.massSolar,
                appearance.diskTemperature,
              ),
            }
          : { model, inner, outer };
      return { type: "scene", value: { ...scene, disk } };
    },
  );
  select(
    "inner-mode",
    ["fixed", "isco"],
    ({ view }) => (view.scene.disk.inner === "isco" ? "isco" : "fixed"),
    ({ view: { scene } }, mode) => ({
      type: "scene",
      value: {
        ...scene,
        disk: { ...scene.disk, inner: mode === "isco" ? "isco" : scene.prepared.disk.inner },
      },
    }),
  );
  for (const [id, key] of [
    ["disk-inner", "inner"],
    ["disk-outer", "outer"],
    ["accretion-rate", "accretionRate"],
  ] as const) {
    range(
      id,
      ({ view: { scene } }) =>
        key === "accretionRate"
          ? scene.disk.model === "steady"
            ? scene.disk.accretionRate
            : null
          : scene.prepared.disk[key],
      ({ view: { scene } }, value) => ({
        type: "scene",
        value: { ...scene, disk: { ...scene.disk, [key]: value } },
      }),
    );
  }
  for (const [id, key, scale] of [
    ["disk-temperature", "diskTemperature", 1],
    ["disk-structure", "diskStructure", 100],
    ["disk-thickness", "diskThickness", 100],
    ["disk-optical-depth", "diskOpticalDepth", 1],
    ["other-universes", "otherUniverses", 100],
    ["sky-brightness", "skyBrightness", 1],
  ] as const) {
    range(
      id,
      ({ view }) => view.appearance[key] * scale,
      ({ view }, value) => ({
        type: "appearance",
        value: { ...view.appearance, [key]: value / scale },
      }),
    );
  }
  select(
    "jet-mode",
    ["off", "on"],
    ({ view }) => (view.scene.jet ? "on" : "off"),
    ({ view }, value) => ({
      type: "scene",
      value: { ...view.scene, jet: value === "on" ? initialJet : null },
    }),
  );
  const jetControls = element(root, "#jet-controls", HTMLDivElement);
  sync.push(({ view }) => {
    jetControls.hidden = view.scene.jet === null;
  });
  select(
    "plasma-mode",
    ["off", "on"],
    ({ view }) => (view.scene.plasma ? "on" : "off"),
    ({ view }, value) => ({
      type: "scene",
      value: { ...view.scene, plasma: value === "on" ? initialPlasma : null },
    }),
  );
  const plasmaControls = element(root, "#plasma-controls", HTMLDivElement);
  sync.push(({ view }) => {
    plasmaControls.hidden = view.scene.plasma === null;
  });
  for (const key of ["density", "frequencyGHz", "radius", "heating"] as const) {
    range(
      `plasma-${key}`,
      ({ view }) => (view.scene.plasma ?? initialPlasma)[key],
      ({ view: { scene } }, value) => ({
        type: "scene",
        value: { ...scene, plasma: { ...(scene.plasma ?? initialPlasma), [key]: value } },
      }),
    );
  }
  for (const [id, key] of [
    ["speed", "speed"],
    ["opening", "openingAngle"],
    ["energy", "gammaMin"],
    ["density", "density"],
    ["field", "field"],
    ["inner", "inner"],
    ["outer", "outer"],
  ] as const satisfies readonly (readonly [string, keyof Jet])[]) {
    range(
      `jet-${id}`,
      ({ view }) => {
        const value = (view.scene.jet ?? initialJet)[key];
        return key === "openingAngle" ? degrees(value) : value;
      },
      ({ view: { scene } }, value) => ({
        type: "scene",
        value: {
          ...scene,
          jet: {
            ...(scene.jet ?? initialJet),
            [key]: key === "openingAngle" ? radians(value) : value,
          },
        },
      }),
    );
  }
  range(
    "exposure",
    ({ view }) => view.exposureEV,
    (_, value) => ({ type: "exposure", value }),
  );
  range(
    "shutter",
    ({ view }) => view.shutter,
    (_, value) => ({ type: "shutter", value }),
  );
  range(
    "white-balance",
    ({ view }) => view.whiteBalance,
    (_, value) => ({ type: "white-balance", value }),
  );
  range(
    "bloom",
    ({ view }) => view.bloom * 100,
    (_, value) => ({ type: "bloom", value: value / 100 }),
  );
  select(
    "display-mode",
    viewChoices.display,
    ({ view }) => view.display,
    (_, value) => ({ type: "display", value }),
  );
  select(
    "diagnostic",
    viewChoices.diagnostic,
    ({ view }) => view.diagnostic,
    (_, value) => ({ type: "diagnostic", value }),
  );
  select(
    "analyzer-mode",
    ["off", "linear"],
    ({ view }) => (view.analyzer === null ? "off" : "linear"),
    (_, value) => ({ type: "analyzer", value: value === "off" ? null : 0 }),
  );
  range(
    "analyzer-angle",
    ({ view }) => degrees(view.analyzer ?? 0),
    (_, value) => ({ type: "analyzer", value: radians(value) }),
  );
  const text = (id: string) => element(root, `#${id}`, HTMLElement);
  const row = (id: string) => element(root, `.quantity:has(#${id})`, HTMLDivElement);
  const angle = row("analyzer-angle");
  const edgeMode = element(root, "#inner-mode", HTMLSelectElement);
  const inner = row("disk-inner");
  const depth = row("disk-optical-depth");
  const structure = row("disk-structure");
  const thickness = row("disk-thickness");
  const emissionHint = text("emission-hint");
  const prescribed = text("prescribed");
  const steady = text("steady");
  const diskHint = text("disk-hint");
  const steadyHint = text("steady-hint");
  const detectorHint = text("detector-hint");
  const sourceHint = text("source-override");
  const endpoint = text("endpoint");
  const controls = (selector: string) =>
    root.querySelectorAll<HTMLInputElement | HTMLSelectElement>(selector);
  const shutter = controls(".quantity:has(#shutter) input");
  const colors = controls(".quantity:has(#white-balance) input");
  const photo = controls(".quantity:has(#exposure,#bloom) input");
  const polarimetry = root.querySelectorAll<HTMLOptionElement>(
    '#diagnostic option:is([value="polarization"],[value="angle"])',
  );
  const analyzer = controls("#analyzer-mode,.quantity:has(#analyzer-angle) input");
  sync.push(({ view }) => {
    const { prepared, disk, plasma } = view.scene;
    const { outer } = prepared.disk;
    const { point } = prepared.geometry;
    endpoint.textContent = `Observer at r = ${decimal(point.radius)} M, θ = ${decimal(degrees(point.inclination))}° in the ${point.chart} chart.`;
    inner.hidden = disk.inner === "isco";
    edgeMode.disabled = disk.model === "plunge";
    structure.hidden = !hasDiskStructure(disk.model);
    thickness.hidden = disk.model !== "prescribed";
    depth.hidden = thickness.hidden || view.appearance.diskThickness === 0;
    const isSteady = disk.model === "steady";
    prescribed.hidden = isSteady;
    steady.hidden = !isSteady;
    if (!isSteady) {
      emissionHint.textContent = emissionHints[disk.model];
    }
    diskHint.textContent = `Emitting from ${decimal(prepared.emittingEdge)} to ${decimal(outer)} M. ${diskLimitText(view.scene)}`;
    if (prepared.peakTemperature !== null) {
      steadyHint.textContent = `Peak effective temperature ${decimal(prepared.peakTemperature, 5)} K. The smooth opaque surface has zero torque at the inner edge. Lower exposure for hot disks.`;
    }
    const reference = isReference(view.diagnostic);
    sourceHint.hidden = !reference;
    if (reference) {
      sourceHint.textContent =
        "This reference view omits disk, jets and plasma. Edits are kept for the image.";
    }
    const photograph = isPhotographic(view.diagnostic);
    const radio = view.diagnostic === "image" && plasma !== null;
    for (const input of shutter) {
      input.disabled = view.diagnostic !== "image";
    }
    for (const input of colors) {
      input.disabled = !photograph || radio;
    }
    for (const input of photo) {
      input.disabled = !photograph;
    }
    for (const input of analyzer) {
      input.disabled = view.diagnostic !== "image" || radio;
    }
    for (const option of polarimetry) {
      option.disabled = plasma !== null;
    }
    angle.hidden = view.analyzer === null;
    detectorHint.textContent = !photograph
      ? "Diagnostic maps use their own scale. Return to Image for exposure and analyzer controls."
      : radio
        ? "Radio bypasses white balance and the analyzer. Polarization maps require vacuum."
        : reference
          ? "The vacuum reference shows unpolarized sky light only."
          : "Exposure and analyzer changes reuse the accumulated Stokes image.";
  });
  select(
    "exploration-resolution",
    ["1", "0.75", "0.5", "0.25", "auto"],
    ({ resolution }) => String(resolution),
    (_, value) => ({ type: "resolution", value: value === "auto" ? "auto" : Number(value) }),
  );
  return () => {
    const state = current();
    for (const update of sync) {
      update(state);
    }
  };
}
