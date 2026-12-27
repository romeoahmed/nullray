import { chartPrimitives, initialBlock } from "./atlas.ts";
import type { SpacetimeBlock } from "./atlas.ts";
import { chartSign, scaleFour, kerrGeometry, radialDelta } from "./geometry.ts";
import type { FourVector, KerrChart, KerrGeometry, KerrMetric, KerrPoint } from "./geometry.ts";
import { motionFromTangent } from "./motion.ts";
import type { MotionConstants } from "./motion.ts";
import type { ObserverFrame } from "./observer.ts";
import type { PlasmaProfile } from "./plasma.ts";
import { changeTriadChart, parallelRate } from "./transport.ts";
import type { Triad } from "./transport.ts";
import { cross, linear } from "./vector.ts";
import type { Vec3 } from "./vector.ts";

/** Polynomial coordinate used for radial motion; neither choice changes the spacetime block. */
type RadialChart = "radius" | "inverse";

/**
 * Reduced state in the active radial and null/bifurcation charts.
 *
 * @remarks
 * `radial` packs `(r or 1/r, its future Mino derivative, w or log amplitude, τ)`.
 * `direction` is the angular unit vector n and `angular` is the canonical J.
 * The fourth radial lane accumulates proper time only for timelike motion.
 */
export interface OrbitState {
  readonly radial: FourVector;
  readonly direction: Vec3;
  readonly angular: Vec3;
  /** Optional spacelike gyroscope axes in the active Cartesian chart. */
  readonly triad?: Triad;
}

/** Corotating logarithmic Kruskal amplitude at one nondegenerate bifurcation surface. */
interface BifurcationPatch {
  readonly horizon: "outer" | "inner";
  readonly radius: number;
  readonly other: number;
  readonly kappa: number;
  readonly omega: number;
}

/**
 * Separated vacuum/timelike path, or a massless ray in the stationary plasma profile.
 *
 * @remarks
 * The angular representation avoids polar coordinate poles. Chart, block, and
 * radial-coordinate identities are separate; optional plasma rays are not
 * metric-null geodesics. The time-dependent heated field is GPU-only.
 */
export interface Geodesic {
  readonly space: KerrMetric;
  readonly constants: MotionConstants;
  readonly chart: KerrChart;
  readonly radialChart: RadialChart;
  readonly state: OrbitState;
  readonly block: SpacetimeBlock;
  readonly plasma: PlasmaProfile | null;
  readonly bifurcation: BifurcationPatch | null;
}

/**
 * Initialize separated motion from a tangent in the event's Cartesian KS chart.
 *
 * @param time - Selected null-chart time w in M, not Cartesian time T.
 * @param block - Starting source domain; defaults to the placement convention.
 * @param plasma - Optional stationary separable profile for massless refracted rays.
 * @returns A new path borrowing the supplied spacetime, block, and plasma records.
 * The caller supplies a physically normalized tangent. A plasma profile applies only to massless rays.
 */
export function createGeodesic(
  geometry: KerrGeometry,
  tangent: FourVector,
  massSquared: 0 | 1,
  time = 0,
  block = initialBlock(geometry.space, geometry.point.radius, geometry.point.chart),
  plasma: PlasmaProfile | null = null,
): Geodesic {
  const initial = motionFromTangent(geometry, tangent, massSquared);
  const radius = geometry.point.radius;
  const inverse = Math.abs(radius) > 1;
  const sign = chartSign(geometry.point.chart);
  return {
    space: geometry.space,
    plasma,
    bifurcation: null,
    block,
    constants: initial.constants,
    chart: geometry.point.chart,
    radialChart: inverse ? "inverse" : "radius",
    state: {
      radial: [
        inverse ? 1 / radius : radius,
        inverse ? -initial.radialVelocity / (radius * radius) : initial.radialVelocity,
        time,
        0,
      ],
      direction: [
        sign * geometry.principal[1],
        sign * geometry.principal[2],
        sign * geometry.principal[3],
      ],
      angular: initial.angular,
    },
  };
}

/** Launch a timelike orbit. Only a gyroscope carries orientation between events. */
export function observerWorldline(
  geometry: KerrGeometry,
  frame: ObserverFrame,
  orientation: "local" | "gyroscope",
): Geodesic {
  const orbit = createGeodesic(geometry, frame.velocity, 1);
  if (orientation === "local") {
    return orbit;
  }
  return {
    ...orbit,
    state: { ...orbit.state, triad: [frame.radial, frame.polar, frame.azimuthal] },
  };
}

/** Rotate both angular vectors between a corotating patch and its regular null chart. */
function rotateOrbitState(state: OrbitState, angle: number, time: number): OrbitState {
  const cosine = Math.cos(angle),
    sine = Math.sin(angle);
  const rotate = (v: Vec3): Vec3 => [
    cosine * v[0] - sine * v[1],
    sine * v[0] + cosine * v[1],
    v[2],
  ];
  return {
    radial: [state.radial[0], state.radial[1], time, state.radial[3]],
    direction: rotate(state.direction),
    angular: rotate(state.angular),
  };
}

/** Recover a finite ingoing/outgoing chart after traversing a bifurcation patch; undefined on its sphere. */
export function regularOrbit(path: Geodesic): Geodesic | undefined {
  const patch = path.bifurcation;
  if (!patch) {
    return path;
  }
  const velocity = path.state.radial[1];
  if (velocity === 0) {
    return undefined;
  }
  const time =
    (path.state.radial[2] + Math.log(Math.abs(velocity))) / (chartSign(path.chart) * patch.kappa);
  return {
    ...path,
    bifurcation: null,
    state: rotateOrbitState(path.state, patch.omega * time, time),
  };
}

/** Enter the nearest regular bifurcation patch for the exact E=0, aL=0 family. */
function conditionBifurcation(path: Geodesic): Geodesic | undefined {
  const { energy, angularMomentum } = path.constants;
  if (energy !== 0 || (path.space.spin !== 0 && angularMomentum !== 0)) {
    return undefined;
  }
  const structure = path.space.roots;
  if (structure.kind !== "single" && structure.kind !== "pair") {
    return undefined;
  }
  const coordinate = path.state.radial[0];
  if (coordinate === 0) {
    return undefined;
  }
  const r = path.radialChart === "inverse" ? 1 / coordinate : coordinate;
  const outer = structure.kind === "single" || r >= 1;
  const radius = outer ? structure.outer : structure.inner;
  const other = outer ? (structure.kind === "single" ? 0 : structure.inner) : structure.outer;
  if (path.bifurcation?.radius === radius) {
    return path;
  }
  const regular = regularOrbit(path);
  if (!regular) {
    return undefined;
  }
  const velocity =
    regular.radialChart === "inverse" ? -regular.state.radial[1] * r * r : regular.state.radial[1];
  if (velocity === 0) {
    return undefined;
  }
  const squared = radius * radius + path.space.spin ** 2;
  const patch: BifurcationPatch = {
    horizon: outer ? "outer" : "inner",
    radius,
    other,
    kappa: (radius - 1) / squared,
    omega: path.space.spin / squared,
  };
  const time = regular.state.radial[2];
  const amplitude = chartSign(regular.chart) * patch.kappa * time - Math.log(Math.abs(velocity));
  const state = rotateOrbitState(regular.state, -patch.omega * time, amplitude);
  return {
    ...regular,
    radialChart: "radius",
    bifurcation: patch,
    state: { ...state, radial: [r, velocity, amplitude, state.radial[3]] },
  };
}

/**
 * Recover signed radius and angles without evolving a polar-coordinate singularity.
 *
 * @returns A finite chart point, or `undefined` at reciprocal infinity or an
 * unrecoverable bifurcation point. Axis longitude retains a coordinate choice.
 */
export function orbitPoint(input: Geodesic): KerrPoint | undefined {
  const path = regularOrbit(input);
  if (!path) {
    return undefined;
  }
  const coordinate = path.state.radial[0];
  if (path.radialChart === "inverse" && coordinate === 0) {
    return undefined;
  }
  const n = path.state.direction;
  return {
    radius: path.radialChart === "inverse" ? 1 / coordinate : coordinate,
    inclination: Math.atan2(Math.hypot(n[0], n[1]), n[2]),
    azimuth: Math.atan2(n[1], n[0]),
    chart: path.chart,
  };
}

/**
 * Evaluate future Mino derivatives in the active regular-coordinate representation.
 *
 * @remarks
 * Angular vectors avoid division by sin θ. The transport selects a regular
 * rationalized horizon expression, with separate principal/bifurcation limits.
 *
 * @returns Derivatives, or `undefined` when the current representation cannot be evaluated.
 */
export function orbitDerivative(path: Geodesic, state: OrbitState): OrbitState | undefined {
  const { energy: e, angularMomentum: l, carter: c, massSquared: m } = path.constants;
  const { spin: a, charge: q } = path.space;
  const [x, velocity] = state.radial;
  const sign = chartSign(path.chart);
  const n = state.direction;
  const k = (l - a * e) ** 2 + c;
  const constant = a * (a * e - l);
  const squared = a * a + q * q;
  const quadratic = 2 * e * constant - k - m * squared;
  const central = constant * constant - squared * k;
  const amplitude = path.plasma?.amplitude ?? 0;
  const scaleSquared = path.plasma?.scaleSquared ?? 1;
  const patch = path.bifurcation;
  if (patch) {
    const r2 = x * x;
    const denominator = r2 + scaleSquared;
    const fr = (amplitude * r2) / denominator;
    const profileDerivative = (2 * amplitude * x * scaleSquared) / (denominator * denominator);
    const b = k + m * r2 + fr;
    if (!(b > 0)) {
      return undefined;
    }
    const bDerivative = 2 * m * x + profileDerivative;
    const delta = (x - patch.radius) * (x - patch.other);
    const acceleration = -(x - 1) * b - (delta * bDerivative) / 2;
    const rotation = (-patch.omega * sign * (x + patch.radius) * velocity) / (x - patch.other);
    const amplitudeRate =
      -velocity *
      ((1 - patch.kappa * (x + patch.radius)) / (x - patch.other) + bDerivative / (2 * b));
    const axial: Vec3 = [0, 0, 1];
    return {
      radial: [velocity, acceleration, amplitudeRate, m === 0 ? 0 : r2 + a * a * n[2] * n[2]],
      direction: linear(cross(state.angular, n), 1, cross(axial, n), rotation),
      angular: linear(cross(n, axial), -a * a * m * n[2], cross(axial, state.angular), rotation),
    };
  }
  let acceleration: number;
  let drag: number;
  let nullTime: number;
  let proper: number;
  if (path.radialChart === "inverse") {
    const denominator = e + constant * x * x + sign * velocity;
    if (denominator === 0 || (m !== 0 && x === 0)) {
      return undefined;
    }
    acceleration = m + quadratic * x + 3 * k * x * x + 2 * central * x * x * x;
    const profileDenominator = 1 + scaleSquared * x * x;
    const fr = amplitude / profileDenominator;
    const delta = radialDelta(path.space.roots, x, true);
    acceleration -=
      x * (1 - 3 * x + 2 * squared * x * x) * fr -
      (amplitude * scaleSquared * x ** 3 * delta) / profileDenominator ** 2;
    drag = ((k + fr) * x * x + m) / denominator;
    nullTime =
      a * (l - a * e * (1 - n[2] * n[2])) +
      ((1 + a * a * x * x) * (k + fr + (m === 0 ? 0 : m / (x * x)))) / denominator;
    proper = m === 0 ? 0 : 1 / (x * x) + a * a * n[2] * n[2];
  } else {
    const denominator = e * x * x + constant - sign * velocity;
    const delta = radialDelta(path.space.roots, x);
    if (denominator === 0 && delta === 0) {
      return undefined;
    }
    acceleration = 2 * (e * e - m) * x * x * x + 3 * m * x * x + quadratic * x + k;
    const profileDenominator = x * x + scaleSquared;
    const fr = (amplitude * x * x) / profileDenominator;
    acceleration -= (x - 1) * fr + (delta * amplitude * x * scaleSquared) / profileDenominator ** 2;
    // The rationalized form has 0/0 at a zero of P on a principal null ray.
    drag =
      denominator === 0
        ? (e * x * x + constant + sign * velocity) / delta
        : (k + fr + m * x * x) / denominator;
    nullTime = a * (l - a * e * (1 - n[2] * n[2])) + (x * x + a * a) * drag;
    proper = m === 0 ? 0 : x * x + a * a * n[2] * n[2];
  }
  const rotation = a * (drag - e);
  const axial: Vec3 = [0, 0, 1];
  const rate: OrbitState = {
    radial: [velocity, acceleration, nullTime, proper],
    direction: linear(cross(state.angular, n), 1, cross(axial, n), rotation),
    angular: linear(
      cross(n, axial),
      a * a * (e * e - m) * n[2],
      cross(axial, state.angular),
      rotation,
    ),
  };
  if (!state.triad) {
    return rate;
  }
  const point = orbitPoint({ ...path, state });
  const geometry = point && kerrGeometry(path.space, point);
  if (!geometry) {
    return undefined;
  }
  const tangent = cartesianRate(path, state, rate, geometry);
  return { ...rate, triad: parallelRate(geometry, tangent, state.triad) };
}

function cartesianRate(
  path: Geodesic,
  state: OrbitState,
  rate: OrbitState,
  { point }: KerrGeometry,
): FourVector {
  const radial =
    path.radialChart === "inverse" ? -rate.radial[0] * point.radius ** 2 : rate.radial[0];
  const sign = chartSign(path.chart);
  const spatial = linear(
    linear(state.direction, radial, rate.direction, point.radius),
    1,
    cross([0, 0, 1], rate.direction),
    sign * path.space.spin,
  );
  return [rate.radial[2] - sign * radial, ...spatial];
}

/** Reconstruct the physical Cartesian tangent at a finite regular point. */
export function orbitTangent(input: Geodesic): FourVector | undefined {
  const path = regularOrbit(input);
  if (!path) {
    return undefined;
  }
  const point = orbitPoint(path);
  const geometry = point && kerrGeometry(path.space, point);
  const derivative = orbitDerivative(path, path.state);
  if (!point || !geometry || !derivative) {
    return undefined;
  }
  return scaleFour(cartesianRate(path, path.state, derivative, geometry), 1 / geometry.sigma);
}

/** Change regular spacetime charts in an overlap; this is not a horizon crossing. */
export function changeOrbitChart(path: Geodesic): Geodesic | undefined {
  const patch = path.bifurcation;
  if (patch) {
    const r = path.state.radial[0];
    const k =
      (path.constants.angularMomentum - path.space.spin * path.constants.energy) ** 2 +
      path.constants.carter;
    const fr = path.plasma
      ? (path.plasma.amplitude * r * r) / (r * r + path.plasma.scaleSquared)
      : 0;
    const b = k + path.constants.massSquared * r * r + fr;
    if (!(b > 0) || r === patch.other) {
      return undefined;
    }
    const logarithm = Math.log(Math.abs(r - patch.other));
    const horizonScale = patch.radius * patch.radius + path.space.spin ** 2;
    const otherScale = patch.other * patch.other + path.space.spin ** 2;
    const amplitude =
      -path.state.radial[2] +
      2 * patch.kappa * r -
      (1 + otherScale / horizonScale) * logarithm -
      Math.log(b);
    const angle = 2 * chartSign(path.chart) * patch.omega * (r + 2 * logarithm);
    return {
      ...path,
      chart: path.chart === "ingoing" ? "outgoing" : "ingoing",
      state: rotateOrbitState(path.state, angle, amplitude),
    };
  }
  const point = orbitPoint(path);
  const primitives = point && chartPrimitives(path.space, point.radius);
  if (!primitives) {
    return undefined;
  }
  const sign = chartSign(path.chart);
  const angle = -2 * sign * primitives[0];
  let state = rotateOrbitState(path.state, angle, path.state.radial[2] - 2 * sign * primitives[1]);
  if (path.state.triad) {
    const geometry = kerrGeometry(path.space, point);
    const triad = geometry && changeTriadChart(geometry, path.state.triad, angle);
    if (!triad) {
      return undefined;
    }
    state = { ...state, triad };
  }
  return {
    ...path,
    chart: path.chart === "ingoing" ? "outgoing" : "ingoing",
    state,
  };
}

/** Choose well-conditioned coordinates at the current point, leaving physical data unchanged. */
export function conditionOrbit(path: Geodesic): Geodesic | undefined {
  const bifurcation = conditionBifurcation(path);
  if (bifurcation) {
    // Only ordinary KS overlaps have a tangent map for the carried triad.
    return path.state.triad ? undefined : bifurcation;
  }
  let current = path;
  const [x, velocity, time, proper] = current.state.radial;
  if (Math.abs(x) > 1) {
    current = {
      ...current,
      radialChart: current.radialChart === "radius" ? "inverse" : "radius",
      state: { ...current.state, radial: [1 / x, -velocity / (x * x), time, proper] },
    };
  }
  const [r, v] = current.state.radial;
  const { energy: e, angularMomentum: l } = current.constants;
  const a = current.space.spin;
  const p =
    current.radialChart === "radius" ? e * (r * r + a * a) - a * l : e + a * (a * e - l) * r * r;
  const motion = current.radialChart === "radius" ? v : -v;
  return chartSign(current.chart) * Math.sign(p) * Math.sign(motion) > 0
    ? changeOrbitChart(current)
    : current;
}
