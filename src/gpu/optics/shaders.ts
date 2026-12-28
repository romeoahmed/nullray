import atlas from "../wgsl/geodesics/atlas.wgsl?raw";
import barriers from "../wgsl/geodesics/barriers.wgsl?raw";
import events from "../wgsl/geodesics/events.wgsl?raw";
import geometry from "../wgsl/geodesics/geometry.wgsl?raw";
import inner from "../wgsl/geodesics/inner.wgsl?raw";
import medium from "../wgsl/geodesics/medium.wgsl?raw";
import geodesics from "../wgsl/geodesics/orbit.wgsl?raw";
import series from "../wgsl/geodesics/series.wgsl?raw";
import shell from "../wgsl/geodesics/shell.wgsl?raw";
import step from "../wgsl/geodesics/step.wgsl?raw";
import throat from "../wgsl/geodesics/throat.wgsl?raw";
import trace from "../wgsl/geodesics/trace.wgsl?raw";
import vacuum from "../wgsl/geodesics/vacuum.wgsl?raw";
import emitters from "../wgsl/imaging/emitters.wgsl?raw";
import frameSource from "../wgsl/imaging/frame.wgsl?raw";
import jet from "../wgsl/imaging/jet.wgsl?raw";
import march from "../wgsl/imaging/march.wgsl?raw";
import polarization from "../wgsl/imaging/polarization.wgsl?raw";
import radiation from "../wgsl/imaging/radiation.wgsl?raw";
import structure from "../wgsl/imaging/structure.wgsl?raw";
import surface from "../wgsl/imaging/surface.wgsl?raw";
import synchrotron from "../wgsl/imaging/synchrotron.wgsl?raw";
import transfer from "../wgsl/imaging/transfer.wgsl?raw";
import transport from "../wgsl/imaging/transport.wgsl?raw";
import imaging from "../wgsl/passes/image.wgsl?raw";
import projectionPass from "../wgsl/passes/projection.wgsl?raw";
import starsPass from "../wgsl/passes/stars.wgsl?raw";
import arcs from "../wgsl/sources/arcs.wgsl?raw";
import deflection from "../wgsl/sources/deflection.wgsl?raw";
import fieldSource from "../wgsl/sources/field.wgsl?raw";
import foldSource from "../wgsl/sources/fold.wgsl?raw";
import spots from "../wgsl/sources/spots.wgsl?raw";
import stellarSource from "../wgsl/sources/stars.wgsl?raw";

/** Names follow the WGSL files for source-located shader diagnostics. */
export const geodesicSources = {
  "geodesics/geometry.wgsl": geometry,
  "geodesics/orbit.wgsl": geodesics,
  "geodesics/atlas.wgsl": atlas,
  "geodesics/shell.wgsl": shell,
  "geodesics/inner.wgsl": inner,
  "geodesics/throat.wgsl": throat,
  "geodesics/step.wgsl": step,
  "geodesics/vacuum.wgsl": vacuum,
  "geodesics/series.wgsl": series,
};

export const opticalSource = {
  "imaging/frame.wgsl": frameSource,
  ...geodesicSources,
  "geodesics/medium.wgsl": medium,
  "geodesics/events.wgsl": events,
  "geodesics/barriers.wgsl": barriers,
  "imaging/radiation.wgsl": radiation,
  "sources/field.wgsl": fieldSource,
  "imaging/structure.wgsl": structure,
  "imaging/transfer.wgsl": transfer,
  "imaging/transport.wgsl": transport,
  "imaging/polarization.wgsl": polarization,
  "imaging/jet.wgsl": jet,
  "imaging/synchrotron.wgsl": synchrotron,
  "imaging/emitters.wgsl": emitters,
  "imaging/march.wgsl": march,
  "geodesics/trace.wgsl": trace,
  "imaging/surface.wgsl": surface,
  "passes/image.wgsl": imaging,
};
export const starsSource = {
  "imaging/frame.wgsl": frameSource,
  "imaging/radiation.wgsl": radiation,
  "sources/fold.wgsl": foldSource,
  "sources/deflection.wgsl": deflection,
  "sources/stars.wgsl": stellarSource,
  "sources/arcs.wgsl": arcs,
  "passes/projection.wgsl": projectionPass,
  "sources/spots.wgsl": spots,
  "passes/stars.wgsl": starsPass,
};
