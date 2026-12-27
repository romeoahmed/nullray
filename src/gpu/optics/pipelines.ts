import type { Presentation } from "../../scene/presentation.ts";
import type { Scene } from "../../scene/scene.ts";

/** Eager waits for all programs. Progressive prioritizes the first requested path. */
export type Compilation = "eager" | "progressive";

/** One device-local compilation. A failed prefetch rejects again on demand. */
function variant(compile: () => Promise<GPUComputePipeline>) {
  let pending: Promise<GPUComputePipeline> | undefined;
  let ready: GPUComputePipeline | undefined;
  return {
    load() {
      pending ??= compile().then((pipeline) => {
        ready = pipeline;
        return pipeline;
      });
      return pending;
    },
    get pipeline() {
      if (!ready) {
        throw new Error("Prepare the optical pipeline before encoding.");
      }
      return ready;
    },
  };
}

/** All image variants and single-ray inspection borrow the same group. */
function pathLayout(device: GPUDevice) {
  const visibility = GPUShaderStage.COMPUTE;
  const table = { type: "read-only-storage" } as const;
  return device.createBindGroupLayout({
    label: "optical path",
    entries: [
      { binding: 0, visibility, buffer: {} },
      {
        binding: 1,
        visibility,
        storageTexture: { format: "rgba16float", viewDimension: "2d-array" },
      },
      { binding: 2, visibility, buffer: table },
      { binding: 3, visibility, texture: { viewDimension: "cube" } },
      { binding: 4, visibility, sampler: {} },
      { binding: 5, visibility, buffer: table },
      { binding: 6, visibility, storageTexture: { format: "rgba16sint" } },
      { binding: 7, visibility, buffer: table },
      { binding: 10, visibility, buffer: { type: "storage" } },
      { binding: 11, visibility, storageTexture: { format: "rgba32float" } },
      { binding: 12, visibility, storageTexture: { format: "rg32float" } },
      { binding: 19, visibility, buffer: table },
      { binding: 20, visibility, texture: { viewDimension: "3d" } },
      { binding: 21, visibility, sampler: {} },
    ],
  });
}

/**
 * Compile the path and stellar kernels for one optical engine.
 *
 * @remarks
 * Eager construction validates every specialization. Progressive callers must
 * await prepare before encoding a new view. Background compilation touches
 * no targets, frame uniforms or submission state.
 */
export async function createPipelines(
  device: GPUDevice,
  module: GPUShaderModule,
  starsModule: GPUShaderModule,
  compilation: Compilation,
) {
  const groupLayout = pathLayout(device);
  const layout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });
  // Color kernels omit per-cell peak selection. Maps and inspection
  // resolve the source switches at run time from the same frame.
  function optical(
    label: string,
    entryPoint: "render_image" | "inspect_ray",
    constants: Record<string, number>,
  ) {
    return variant(() =>
      device.createComputePipelineAsync({
        label,
        layout,
        compute: { module, entryPoint, constants },
      }),
    );
  }
  function image(flow: "vacuum" | "Schwarzschild" | "plasma") {
    const compile = (jet: boolean) =>
      optical(`${flow}${jet ? " with jet" : ""}`, "render_image", {
        readout_mode: 0,
        plasma_mode: Number(flow === "plasma"),
        jet_mode: Number(jet),
        schwarzschild_mode: Number(flow === "Schwarzschild"),
        extremal_mode: 0,
      });
    return { disk: compile(false), jet: compile(true) };
  }
  const vacuum = image("vacuum");
  const schwarzschild = image("Schwarzschild");
  const plasma = image("plasma");
  // Keep the long vacuum clock and extremal Kerr chart off the common
  // path. Both jet settings can share this program.
  const extremal = optical("near-extremal vacuum", "render_image", {
    readout_mode: 0,
    plasma_mode: 0,
  });
  const capture = optical("vacuum capture", "render_image", {
    capture_only: 1,
    readout_mode: 0,
    plasma_mode: 0,
    jet_mode: 0,
  });
  const maps = optical("scalar diagnostics", "render_image", { readout_mode: 1 });
  const inspection = optical("ray inspection", "inspect_ray", {});
  const sky = (entryPoint: string) =>
    device.createComputePipelineAsync({
      label: entryPoint,
      layout: "auto",
      compute: { module: starsModule, entryPoint },
    });

  function path(scene: Scene, view: Presentation["diagnostic"]) {
    const { roots, spin } = scene.space;
    const clear = roots.kind === "single" ? schwarzschild : vacuum;
    // Match the centered radial chart in atlas.wgsl at GPU precision.
    const longClock =
      (roots.kind === "pair" && Math.fround(roots.discriminant) <= 1 / 16) ||
      (roots.kind === "extremal" && Math.abs(spin) === 1);
    switch (view) {
      case "frequency":
      case "domain":
      case "order":
        return maps;
      case "shadow":
        return capture;
      case "vacuum":
        return longClock ? extremal : clear.disk;
      case "image":
      case "polarization":
      case "angle": {
        if (longClock && !scene.plasma) {
          return extremal;
        }
        const medium = scene.plasma ? plasma : clear;
        return scene.jet ? medium.jet : medium.disk;
      }
    }
  }

  // Compile every preset path alongside the current request so the first
  // preset switch need not wait for inspection and the combined plasma jet.
  const loadPresets = () => [
    schwarzschild.disk.load(),
    vacuum.jet.load(),
    vacuum.disk.load(),
    schwarzschild.jet.load(),
    plasma.disk.load(),
    capture.load(),
  ];
  const loadOthers = () => [maps.load(), inspection.load(), plasma.jet.load(), extremal.load()];
  let started = compilation === "eager";
  const [stars, wideStars, project, reserve, scatter] = await Promise.all([
    sky("composite_stars"),
    sky("resolve_stars"),
    sky("project_stars"),
    sky("reserve_cells"),
    sky("scatter_stars"),
    ...(started ? [...loadPresets(), ...loadOthers()] : []),
  ]);
  return {
    stars,
    wideStars,
    indexing: { project, reserve, scatter },
    groupLayout,
    inspection,
    path,
    prepare: async (scene: Scene, view: Presentation["diagnostic"]) => {
      const selected = path(scene, view).load();
      if (started) {
        await selected;
        return;
      }
      started = true;
      void Promise.allSettled(loadPresets());
      await selected;
      void Promise.allSettled(loadOthers());
    },
  };
}
