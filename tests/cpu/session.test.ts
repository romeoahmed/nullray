import * as fc from "fast-check";
import { expect, test } from "vitest";

import { initialAppearance } from "../../src/scene/appearance.ts";
import { turnCamera } from "../../src/scene/camera.ts";
import { initialJet } from "../../src/scene/jet.ts";
import { initialPlasma } from "../../src/scene/plasma.ts";
import { viewChoices } from "../../src/scene/presentation.ts";
import { presets } from "../../src/scene/presets.ts";
import { initialScene } from "../../src/scene/scene.ts";
import { initialSession, transition } from "../../src/scene/session.ts";
import type { Action, Session } from "../../src/scene/session.ts";
import { encodeView, decodeView, viewInput, decodeViewInput } from "../../src/scene/view-codec.ts";
import { signedAngle } from "./arbitraries.ts";

function apply(session: Session, action: Action): Session {
  const result = transition(session, action);
  if (!result.ok) {
    throw new Error(result.error);
  }
  return result.value;
}

test("view links replay a free-fall launch, sources, detector and epoch exactly", async () => {
  const state = apply(initialSession, {
    type: "appearance",
    value: { ...initialAppearance, diskThickness: 0.2, diskOpticalDepth: 100, skyBrightness: 0 },
  });
  const motion = {
    kind: "freefall",
    orientation: "gyroscope",
    velocity: [-0.03, 0.02, 0.17],
    properTime: 8,
  } as const;
  await fc.assert(
    fc.property(signedAngle, signedAngle, signedAngle, (azimuth, yaw, pitch) => {
      const { view } = apply(state, {
        type: "scene",
        value: {
          ...initialScene,
          space: { spin: 0.5, charge: 0.25 },
          massSolar: 10,
          disk: { inner: "isco", outer: 26, model: "steady", accretionRate: 1e14 },
          jet: initialJet,
          plasma: { ...initialPlasma, heating: 6 },
          observer: { ...initialScene.observer, azimuth, motion },
          camera: turnCamera(initialScene.camera, yaw, pitch),
        },
      });
      const snapshot = {
        ...view,
        display: "sdr",
        time: 123.5,
        navigation: "free",
        analyzer: Math.PI / 3,
        exposureEV: -7,
      } as const;
      const link = encodeView(snapshot);
      expect(viewInput(snapshot)).not.toHaveProperty("prepared");
      const restored = decodeView(link);
      expect.assert(restored.kind === "view");
      expect(encodeView(restored.value)).toBe(link);
      expect(restored.value.scene.camera.right).toEqual(view.scene.camera.right);
      expect(restored.value.scene.prepared.frame).toEqual(view.scene.prepared.frame);
      expect(restored.value.scene.prepared.peakTemperature).toBe(
        view.scene.prepared.peakTemperature,
      );
    }),
    { examples: [[-0.2, 1.3, -0.7]] },
  );
});

test("reopening any preset preserves its URL in the view history", () => {
  for (const { view } of Object.values(presets)) {
    const link = encodeView(view);
    const restored = decodeView(link);
    expect.assert(restored.kind === "view");
    expect(encodeView(restored.value)).toBe(link);
  }
});

test("malformed links, missing schema fields and coupled failures yield no partial view", () => {
  const valid = viewInput(initialSession.view);
  for (const data of [
    null,
    [],
    {},
    { ...valid, version: 2 },
    { ...valid, camera: undefined },
    { ...valid, jet: undefined },
    { ...valid, shutter: undefined },
    { ...valid, disk: undefined },
    { ...valid, disk: { ...valid.disk, model: "steady" } },
    { ...valid, disk: { inner: "isco", outer: 6, model: "prescribed" } },
    { ...valid, camera: { forward: [1, 0, 0], up: [1, 0, 0] } },
    {
      ...valid,
      observer: {
        ...valid.observer,
        motion: { kind: "freefall", properTime: 0, velocity: [0, 0, 0] },
      },
    },
    { ...valid, observer: { ...valid.observer, radius: 1 } },
    { ...valid, space: { spin: "1", charge: 0.2 } },
    { ...valid, time: 1e308 },
    { ...valid, diagnostic: "unsupported" },
    { ...valid, appearance: { ...valid.appearance, diskThickness: 1e-100 } },
    { ...valid, appearance: { ...valid.appearance, diskOpticalDepth: 1e-100 } },
    { ...valid, appearance: { ...valid.appearance, skyBrightness: -1 } },
  ]) {
    expect(decodeViewInput(data).kind).toBe("invalid");
  }
  for (const fragment of ["#view=%", "#view={", "#unknown"]) {
    expect(decodeView(fragment).kind).toBe("invalid");
  }
  // Trailing JSON whitespace isolates the fragment limit from parsing failures.
  const limit = encodeView(initialSession.view).padEnd(4096);
  expect(decodeView(limit).kind).toBe("view");
  expect(decodeView(limit + " ").kind).toBe("invalid");
  expect(decodeView("")).toEqual({ kind: "empty" });
});

type Diagnostic = Session["view"]["diagnostic"];
const fixtures = ["classic", "interior", "naked", "refraction"] as const;
type Model = { preset: (typeof fixtures)[number]; diagnostic: Diagnostic };
type Step = fc.Command<Model, { session: Session }>;
const analyzer = 0.37;

// The preset supplies only geometry and sources. The session keeps the user's detector.
const unavailable: Record<Model["preset"], readonly Diagnostic[]> = {
  classic: [],
  interior: ["shadow"],
  naked: ["shadow"],
  refraction: ["polarization", "angle"],
};

function edit(change: Pick<Model, "preset"> | Pick<Model, "diagnostic">): Step {
  return {
    check: (model) =>
      "preset" in change ? model.preset !== change.preset : model.diagnostic !== change.diagnostic,
    toString: () => JSON.stringify(change),
    run(model, real) {
      const { preset, diagnostic } = { ...model, ...change };
      const scene = presets[preset].view.scene;
      const allowed = !unavailable[preset].includes(diagnostic);
      const result = transition(
        real.session,
        "preset" in change
          ? { type: "scene", value: scene }
          : { type: "diagnostic", value: diagnostic },
      );
      const replay = decodeViewInput(viewInput({ ...real.session.view, scene, diagnostic }));
      expect(result.ok).toBe(allowed);
      expect(replay.kind).toBe(allowed ? "view" : "invalid");
      if (result.ok) {
        real.session = result.value;
        Object.assign(model, change);
      }
      const expected = viewInput({
        ...initialSession.view,
        analyzer,
        scene: presets[model.preset].view.scene,
        diagnostic: model.diagnostic,
      });
      expect(viewInput(real.session.view)).toEqual(expected);
      if (replay.kind === "view") {
        expect(viewInput(replay.value)).toEqual(expected);
      }
    },
  };
}

function runEdits(steps: Iterable<Step>) {
  fc.modelRun(
    () => ({
      model: { preset: "classic", diagnostic: "image" } satisfies Model,
      real: { session: apply(initialSession, { type: "analyzer", value: analyzer }) },
    }),
    steps,
  );
}

test("scene and diagnostic edits agree with replay and preserve dormant detector settings", async () => {
  // Exercise each forbidden combination in both edit orders, even on a short random run.
  for (const preset of fixtures) {
    for (const diagnostic of unavailable[preset]) {
      const scene = edit({ preset });
      const mode = edit({ diagnostic });
      runEdits([scene, mode]);
      runEdits([mode, scene]);
    }
  }
  const commands = fc.commands(
    [
      fc.constantFrom(...fixtures).map((preset) => edit({ preset })),
      fc.constantFrom(...viewChoices.diagnostic).map((diagnostic) => edit({ diagnostic })),
    ],
    { maxCommands: 12 },
  );
  await fc.assert(fc.property(commands, runEdits));
});

test("photography freezes motion, diagnostics stop refinement, and restored views stay paused", () => {
  const photo = apply(initialSession, { type: "refine" });
  expect(photo.motion).toBe("refining");
  const diagnostic = apply(photo, { type: "diagnostic", value: "frequency" });
  expect(diagnostic.motion).toBe("paused");
  expect(transition(diagnostic, { type: "refine" }).ok).toBe(false);
  const restored = apply(diagnostic, {
    type: "restore",
    value: { ...initialSession.view, time: 123 },
  });
  expect(restored.motion).toBe("paused");
  expect(restored.view.time).toBe(123);
  expect(apply(restored, { type: "toggle-motion" }).motion).toBe("playing");
});

test("display actions and persisted values agree at closed and half-open boundaries", () => {
  const state = initialSession;
  const input = viewInput(state.view);
  for (const [type, field, minimum, maximum] of [
    ["exposure", "exposureEV", -18, 6],
    ["shutter", "shutter", 0, 32],
    ["white-balance", "whiteBalance", 2500, 12000],
    ["bloom", "bloom", 0, 1],
  ] as const) {
    for (const value of [minimum, maximum]) {
      const next = apply(state, { type, value });
      expect(next.view[field]).toBe(value);
      expect(next.view.scene).toBe(state.view.scene);
      expect(next.view.appearance).toBe(state.view.appearance);
      expect(decodeViewInput(viewInput(next.view)).kind).toBe("view");
    }
    for (const value of [minimum - 1, maximum + 1, NaN, Infinity, -Infinity]) {
      expect(transition(state, { type, value }).ok).toBe(false);
      expect(decodeViewInput({ ...input, [field]: value }).kind).toBe("invalid");
    }
  }
  for (const value of [null, 0, Math.PI / 2]) {
    const next = apply(state, { type: "analyzer", value });
    expect(decodeViewInput(viewInput(next.view)).kind).toBe("view");
  }
  for (const value of [-1, Math.PI, Infinity, NaN]) {
    expect(transition(state, { type: "analyzer", value }).ok).toBe(false);
    expect(decodeViewInput({ ...input, analyzer: value }).kind).toBe("invalid");
  }
  expect(viewInput(state.view)).toEqual(input);
});
