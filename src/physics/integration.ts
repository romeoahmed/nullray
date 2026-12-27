import { crossExtremalHorizon, crossHorizon } from "./atlas.ts";
import type { SpacetimeBlock } from "./atlas.ts";
import { changeOrbitChart, conditionOrbit, orbitDerivative } from "./geodesic.ts";
import type { Geodesic, OrbitState } from "./geodesic.ts";
import { scaleFour } from "./geometry.ts";
import type { FourVector } from "./geometry.ts";
import { scale } from "./vector.ts";
import type { Vec3 } from "./vector.ts";

type Components = [number, number, number, number];
type Parameter = "mino" | "proper";

/** Advance the atlas across the horizons crossed by one monotone radial segment. */
function continuationBlock(path: Geodesic, end: OrbitState, step: number): SpacetimeBlock {
  if (path.block.kind === "disconnected") {
    return path.block;
  }
  if (path.bifurcation) {
    if (
      path.state.radial[1] === 0 ||
      Math.sign(path.state.radial[1]) === Math.sign(end.radial[1])
    ) {
      return path.block;
    }
    const block = path.block;
    if (block.kind !== "black-hole" && block.kind !== "white-hole") {
      throw new RangeError("A zero-energy bifurcation joins two dynamical blocks.");
    }
    return {
      kind: block.kind === "black-hole" ? "white-hole" : "black-hole",
      universe:
        block.universe +
        (path.bifurcation.horizon === "outer" ? 0 : block.kind === "black-hole" ? 1 : -1),
    };
  }
  const { roots } = path.space;
  const before = path.state.radial[0];
  const after = end.radial[0];
  if (before === after || roots.kind === "none") {
    return path.block;
  }
  const inverse = path.radialChart === "inverse";
  const outward = inverse ? after < before : after > before;
  const radialSign = outward === step > 0 ? 1 : -1;
  let block: SpacetimeBlock = path.block;

  function cross(radius: number, horizon: "inner" | "outer" | "extremal") {
    const at = inverse ? 1 / radius : radius;
    if (before === at) {
      // A prior step can end exactly on a horizon. Cross on departure only
      // when the retained block lies across the surface from the new point.
      const stationary = horizon === "inner" ? !outward : outward;
      if (stationary === (path.block.kind === (horizon === "inner" ? "interior" : "exterior"))) {
        return;
      }
    } else if (Math.sign(before - at) === Math.sign(after - at)) {
      return;
    }
    const p =
      path.constants.energy * (radius * radius + path.space.spin ** 2) -
      path.space.spin * path.constants.angularMomentum;
    const side = p >= 0 ? 1 : -1;
    block =
      horizon === "extremal"
        ? crossExtremalHorizon(block, radialSign, side)
        : crossHorizon(block, horizon, radialSign, side);
  }
  // A monotone leg meets at most two distinct horizons, in radial order.
  if (roots.kind === "pair" && outward) {
    cross(roots.inner, "inner");
  }
  cross(roots.outer, roots.kind === "extremal" ? "extremal" : "outer");
  if (roots.kind === "pair" && !outward) {
    cross(roots.inner, "inner");
  }
  return block;
}

function copyVector(v: Vec3): [number, number, number] {
  return [v[0], v[1], v[2]];
}

function copyComponents(v: FourVector): Components {
  return [v[0], v[1], v[2], v[3]];
}

/** Combine one RK stage in local buffers, avoiding intermediate vector records for every coefficient. */
function weightedState(
  base: OrbitState,
  derivatives: readonly OrbitState[],
  weights: readonly number[],
  step: number,
): OrbitState {
  const radial = copyComponents(base.radial);
  const direction = copyVector(base.direction);
  const angular = copyVector(base.angular);
  const triad: [Components, Components, Components] | undefined = base.triad
    ? [copyComponents(base.triad[0]), copyComponents(base.triad[1]), copyComponents(base.triad[2])]
    : undefined;
  for (let i = 0; i < weights.length; i++) {
    const weight = weights[i];
    const derivative = derivatives[i];
    if (weight === undefined || !derivative) {
      throw new Error("Incomplete Runge–Kutta stage.");
    }
    if (weight === 0) {
      continue;
    }
    const coefficient = step * weight;
    for (const axis of [0, 1, 2] as const) {
      radial[axis] += coefficient * derivative.radial[axis];
      direction[axis] += coefficient * derivative.direction[axis];
      angular[axis] += coefficient * derivative.angular[axis];
    }
    radial[3] += coefficient * derivative.radial[3];
    if (triad && derivative.triad) {
      for (const axis of [0, 1, 2] as const) {
        const target = triad[axis];
        const rate = derivative.triad[axis];
        target[0] += coefficient * rate[0];
        target[1] += coefficient * rate[1];
        target[2] += coefficient * rate[2];
        target[3] += coefficient * rate[3];
      }
    }
  }
  return triad ? { radial, direction, angular, triad } : { radial, direction, angular };
}

/** Dormand–Prince 5(4) pair; coefficients define the numerical method, not physical tuning. */
const stages = [
  [1 / 5],
  [3 / 40, 9 / 40],
  [44 / 45, -56 / 15, 32 / 9],
  [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
  [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
  [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
] as const;
const lowerOrder = [
  5179 / 57600,
  0,
  7571 / 16695,
  393 / 640,
  -92097 / 339200,
  187 / 2100,
  1 / 40,
] as const;

/** Reparameterize all transported components by the same proper-time rate. */
function rateAt(path: Geodesic, state: OrbitState, parameter: Parameter): OrbitState | undefined {
  const derivative = orbitDerivative(path, state);
  if (!derivative || parameter === "mino") {
    return derivative;
  }
  const rate = derivative.radial[3];
  if (!(rate > 0)) {
    return undefined;
  }
  const inverseRate = 1 / rate;
  const physical = {
    radial: scaleFour(derivative.radial, inverseRate),
    direction: scale(derivative.direction, inverseRate),
    angular: scale(derivative.angular, inverseRate),
  };
  const axes = derivative.triad;
  if (!axes) {
    return physical;
  }
  return {
    ...physical,
    triad: [
      scaleFour(axes[0], inverseRate),
      scaleFour(axes[1], inverseRate),
      scaleFour(axes[2], inverseRate),
    ],
  };
}

/** Mixed absolute and relative error, scaled by the accepted-order solution. */
function scaledDifference(high: number, low: number): number {
  return Math.abs(high - low) / (1 + Math.abs(high));
}

/** The final stage evaluates the derivative at the fifth-order endpoint. */
function orbitStep(path: Geodesic, first: OrbitState, step: number, parameter: Parameter) {
  const derivatives = [first];
  let state = path.state;
  let last = first;
  for (const weights of stages) {
    state = weightedState(path.state, derivatives, weights, step);
    const derivative = rateAt(path, state, parameter);
    if (!derivative) {
      return undefined;
    }
    derivatives.push(derivative);
    last = derivative;
  }
  const comparison = weightedState(path.state, derivatives, lowerOrder, step);
  let error = scaledDifference(state.radial[3], comparison.radial[3]);
  for (const i of [0, 1, 2] as const) {
    error = Math.max(
      error,
      scaledDifference(state.radial[i], comparison.radial[i]),
      scaledDifference(state.angular[i], comparison.angular[i]),
      Math.abs(state.direction[i] - comparison.direction[i]),
    );
    if (state.triad && comparison.triad) {
      for (const j of [0, 1, 2, 3] as const) {
        error = Math.max(error, scaledDifference(state.triad[i][j], comparison.triad[i][j]));
      }
    }
  }
  if (!Number.isFinite(error)) {
    return undefined;
  }
  return { state, error, last };
}

/**
 * Advance a finite signed interval with adaptive steps and ordered radial events.
 *
 * @remarks
 * `options.tolerance` bounds the embedded local estimate; `maxSteps` counts
 * attempts, including rejected steps. Turn and endpoint searches reintegrate
 * partial steps. The input is not mutated and unfinished work is not capture.
 *
 * @param duration - Signed Mino interval, or proper time in M for a massive path.
 * @returns The terminal classification, retained path, and signed elapsed parameter.
 * Only `complete` means the requested interval finished. Proper-time stepping
 * requires a massive path.
 */
export function advanceGeodesic(
  initial: Geodesic,
  duration: number,
  options: {
    readonly tolerance?: number;
    readonly maxSteps?: number;
    readonly parameter?: Parameter;
  } = {},
): {
  readonly kind: "complete" | "unresolved" | "infinity" | "singularity";
  readonly path: Geodesic;
  readonly elapsed: number;
} {
  const { tolerance = 1e-10, maxSteps = 10000, parameter = "mino" } = options;
  let path = initial;
  let first: OrbitState | undefined;
  let elapsed = 0;
  const direction = Math.sign(duration);
  let step =
    direction * Math.min(Math.abs(duration), 0.01 / Math.max(1, Math.hypot(...path.state.angular)));
  for (let attempt = 0; attempt < maxSteps && direction * (duration - elapsed) > 0; attempt++) {
    const conditioned = conditionOrbit(path);
    if (!conditioned) {
      break;
    }
    // Rejected steps and event searches share a starting derivative. A chart
    // change replaces the coordinate components, invalidating that derivative.
    if (conditioned !== path) {
      first = undefined;
    }
    path = conditioned;
    first ??= rateAt(path, path.state, parameter);
    if (!first) {
      break;
    }
    step = direction * Math.min(Math.abs(step), Math.abs(duration - elapsed));
    if (elapsed + step === elapsed) {
      break;
    }
    let trial = orbitStep(path, first, step, parameter);
    if (
      trial &&
      trial.error <= tolerance &&
      path.state.radial[1] !== 0 &&
      Math.sign(path.state.radial[1]) !== Math.sign(trial.state.radial[1])
    ) {
      // End just after the bracketed turn so subsequent boundary searches see one radial leg.
      let left = 0;
      let right = 1;
      for (let iteration = 0; iteration < 60; iteration++) {
        const middle = (left + right) / 2;
        if (middle === left || middle === right) {
          break;
        }
        const candidate = orbitStep(path, first, step * middle, parameter);
        if (!candidate) {
          return { kind: "unresolved", path, elapsed };
        }
        if (Math.sign(path.state.radial[1]) === Math.sign(candidate.state.radial[1])) {
          left = middle;
        } else {
          right = middle;
          trial = candidate;
        }
      }
      step *= right;
    }
    if (trial && trial.error <= tolerance) {
      const boundary =
        path.radialChart === "inverse"
          ? "infinity"
          : path.space.spin === 0 ||
              (path.state.direction[2] === 0 &&
                path.state.angular[0] === 0 &&
                path.state.angular[1] === 0)
            ? "singularity"
            : undefined;
      const side = Math.sign(path.state.radial[0]);
      if (boundary && side * Math.sign(trial.state.radial[0]) <= 0) {
        // Infinity is a conformal endpoint, not an overlap with the negative-r sheet.
        let left = 0;
        let right = step;
        let endpoint = trial.state;
        for (let iteration = 0; iteration < 60; iteration++) {
          const middle = (left + right) / 2;
          if (middle === left || middle === right) {
            break;
          }
          const candidate = orbitStep(path, first, middle, parameter);
          if (!candidate) {
            return { kind: "unresolved", path, elapsed };
          }
          if (side * Math.sign(candidate.state.radial[0]) > 0) {
            left = middle;
          } else {
            right = middle;
            endpoint = candidate.state;
          }
        }
        return {
          kind: boundary,
          path: {
            ...path,
            block: continuationBlock(path, endpoint, right),
            state: {
              ...endpoint,
              radial: [0, endpoint.radial[1], endpoint.radial[2], endpoint.radial[3]],
            },
          },
          elapsed: elapsed + right,
        };
      }
      const bifurcationTurn =
        path.bifurcation &&
        path.state.radial[1] !== 0 &&
        Math.sign(path.state.radial[1]) !== Math.sign(trial.state.radial[1]);
      path = { ...path, block: continuationBlock(path, trial.state, step), state: trial.state };
      first = trial.last;
      if (bifurcationTurn) {
        const changed = changeOrbitChart(path);
        if (!changed) {
          return { kind: "unresolved", path, elapsed };
        }
        path = changed;
        first = undefined;
      }
      elapsed += step;
    }
    step *= trial
      ? trial.error === 0
        ? 2
        : Math.min(2, Math.max(0.1, 0.9 * (tolerance / trial.error) ** 0.2))
      : 0.25;
  }
  return { kind: elapsed === duration ? "complete" : "unresolved", path, elapsed };
}
