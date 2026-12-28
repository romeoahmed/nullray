import type { Spacetime } from "../../src/physics/geometry.ts";
import type { RayPoint } from "../../src/physics/ray-path.ts";
import { referenceGeodesic } from "./hamiltonian.ts";

/** Bisect a bracket with the lower side selected by the predicate. */
function bisect(low: number, high: number, below: (r: number) => boolean) {
  for (let i = 0; i < 54; i++) {
    const middle = (low + high) / 2;
    if (below(middle)) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

/** Integrate from periapsis. z = r_min/r = 1 − t² removes the turning pole. */
function schwarzschildLeg(periapsis: number, radius: number, clock = false) {
  const k = 2 / periapsis;
  const end = Math.sqrt(1 - periapsis / radius);
  const n = clock ? 2048 : 256;
  const impact = periapsis / Math.sqrt(1 - k);
  let sum = 0;
  for (let i = 0; i <= n; i++) {
    const t = (end * i) / n;
    const z = 1 - t * t;
    const root = Math.sqrt(1 + z - k * (1 + z + z * z));
    const weight = i === 0 || i === n ? 1 : i % 2 === 0 ? 2 : 4;
    const rate = clock ? (periapsis / z) ** 2 / (impact * (1 - k * z)) : 1;
    sum += (weight * rate) / root;
  }
  return (2 * end * sum) / (3 * n);
}

/** Static Schwarzschild detector angle and ingoing arrival epoch for a pulse at w = 0. */
export function flareImage(source: number, observer: number, sweep: number) {
  const turn = bisect(
    3,
    source,
    (r) => schwarzschildLeg(r, source) + schwarzschildLeg(r, observer) > sweep,
  );
  const elapsed = schwarzschildLeg(turn, source, true) + schwarzschildLeg(turn, observer, true);
  const impact = turn / Math.sqrt(1 - 2 / turn);
  return {
    angle: Math.asin((impact * Math.sqrt(1 - 2 / observer)) / observer),
    epoch: elapsed + observer - source + 2 * Math.log((observer - 2) / (source - 2)),
  };
}

/**
 * Refine a particular exterior equator crossing by Newton iteration in
 * backward Mino time. Use the BL Hamiltonian with the recorded launch,
 * then convert the elapsed BL time to the ingoing chart at both ends.
 * Both fixtures are subextremal, initially looking inward from the north.
 */
export function returningDiskHit(space: Spacetime, launch: RayPoint, interval: number) {
  const { spin: a, charge } = space;
  const { inclination, polarMomentum, angularMomentum: l, energy: e, radius } = launch;
  if (polarMomentum === null) {
    throw new Error("An axial launch has no recorded polar momentum.");
  }
  const q2 = charge ** 2;
  const gap = Math.sqrt(1 - a * a - q2);
  const delta = (r: number) => (r - 1) ** 2 - gap ** 2;
  const tortoise = (r: number) =>
    r + Math.log(delta(r)) + ((2 - q2) / (2 * gap)) * Math.log((r - 1 - gap) / (r - 1 + gap));
  const sine = Math.sin(inclination);
  const k = polarMomentum ** 2 + (l / sine - a * e * sine) ** 2;
  const p = e * (radius ** 2 + a ** 2) - a * l;
  const momentum = {
    energy: e,
    angularMomentum: l,
    radialVelocity: Math.sqrt(p * p - delta(radius) * k),
    polarVelocity: polarMomentum,
  };
  let duration = interval;
  for (let i = 0; i < 5; i++) {
    const { state } = referenceGeodesic(space, momentum, radius, inclination, duration);
    const [r, theta, , time, , polar] = state;
    const residual = theta - Math.PI / 2;
    if (Math.abs(residual) < 1e-11) {
      const speed = Math.sqrt(r - q2);
      const norm = r * Math.sqrt(r * r - 3 * r + 2 * q2 + 2 * a * speed);
      return {
        radius: r,
        time: launch.time + time + tortoise(r) - tortoise(radius),
        shift: norm / ((r * r + a * speed) * e - l * speed),
      };
    }
    duration += residual / polar;
  }
  throw new Error("The independent ray did not converge to the equator.");
}

/** Image radius and angular slope for a static Schwarzschild observer at r ≥ 6 M. */
export function schwarzschildImage(radius: number, pixelScale: number, sweep = Math.PI) {
  function angle(periapsis: number) {
    const impact = periapsis / Math.sqrt(1 - 2 / periapsis);
    const alpha = Math.asin((impact * Math.sqrt(1 - 2 / radius)) / radius);
    const pixels = Math.tan(alpha) / pixelScale;
    const phi = schwarzschildLeg(periapsis, Infinity) + schwarzschildLeg(periapsis, radius);
    return { pixels, phi };
  }
  // The sweep diverges at the photon orbit and falls below π for
  // a tangential launch at the observer. The turning radius can be
  // larger than half the observer radius (7.2143 M at 12 M).
  const low = bisect(3, radius, (r) => angle(r).phi > sweep);
  if (!(Math.abs(angle(low).phi - sweep) < 1e-10)) {
    throw new Error("The Schwarzschild reference did not converge to the requested sweep.");
  }
  const step = Math.min(1e-4, (low - 3) * 1e-4);
  const left = angle(low - step);
  const right = angle(low + step);
  const slope = (left.phi - right.phi) / (right.pixels - left.pixels);
  return { pixels: angle(low).pixels, slope };
}

/**
 * Integrate a Gaussian star over the full azimuth of a nearly aligned ring.
 * Across the narrow radial image, keep the deflection slope and detector
 * radius fixed at the aligned ring. Offset and width are in source radians.
 */
export function ringResponse(
  ring: ReturnType<typeof schwarzschildImage>,
  offset: number,
  width: number,
) {
  const count = 1024;
  let azimuth = 0;
  for (let i = 0; i < count; i++) {
    const transverse = offset * Math.sin((2 * Math.PI * i) / count);
    azimuth += Math.exp(-0.5 * (transverse / width) ** 2);
  }
  return (Math.sqrt(2 * Math.PI) * ring.pixels * azimuth) / (ring.slope * width * count);
}

/**
 * Polar motion from the equator in extremal Kerr. Write z = cos θ = ±√u sin χ,
 * where u is the positive root of C − b u − E² u². Then dχ/d(−γ) is positive
 * and the three integrands have period π. Only the last fraction needs inversion.
 */
function polarTransit(e: number, l: number, c: number, gamma: number) {
  const b = c + l * l - e * e;
  const u = (2 * c) / (b + Math.sqrt(b * b + 4 * e * e * c));
  const rate = (z2: number) => Math.sqrt(b + e * e * (u + z2));
  function integrate(end: number) {
    const steps = 128;
    let duration = 0;
    let longitude = 0;
    let time = 0;
    for (let i = 0; i <= steps; i++) {
      const z2 = u * Math.sin((i * end) / steps) ** 2;
      const weight = i === 0 || i === steps ? 1 : i % 2 === 0 ? 2 : 4;
      const dt = (end * weight) / (3 * steps * rate(z2));
      duration += dt;
      longitude -= (l * z2 * dt) / (1 - z2);
      time -= e * z2 * dt;
    }
    return { duration, longitude, time };
  }
  const half = integrate(Math.PI);
  const crossings = Math.floor(gamma / half.duration);
  const remainder = gamma - crossings * half.duration;
  let phase = (remainder / half.duration) * Math.PI;
  for (let i = 0; i < 4; i++) {
    phase += (remainder - integrate(phase).duration) * rate(u * Math.sin(phase) ** 2);
  }
  const last = integrate(phase);
  return {
    crossings,
    z: Math.sqrt(u) * Math.sin(crossings * Math.PI + phase),
    longitude: crossings * half.longitude + last.longitude,
    time: crossings * half.time + last.time,
  };
}

/**
 * Equatorial launch in extremal Kerr, in the outgoing chart at r₀, through a simple
 * turn and out to infinity in the ingoing chart. r₀ > 2, E > 0, aL/E
 * close to 2. Take the outermost accessible zero of R. The
 * near leg uses ρ = ρₜ + |ρₜ| sinh² u so dρ/√R is smooth at the turn.
 */
export function extremalTransit(a: number, radius: number, e: number, l: number, polar = 0) {
  const p = 2 * e - a * l;
  // At θ = π/2 the device stores C as the rounded square of pθ.
  const c = Math.fround(polar * polar);
  const k = c + (l - a * e) ** 2;
  // R = (P + √K ρ)(P − √K ρ). A positive p can still give an outer
  // turn when the second quadratic has two positive roots.
  const root = Math.sqrt(k);
  const gap = root - 2 * e;
  const exterior = gap > 0 && gap * gap > 4 * e * p;
  const signed = exterior || p < 0 ? -root : root;
  const b = 2 * e + signed;
  const span = Math.sqrt(b * b - 4 * e * p);
  const turn = b < 0 ? (span - b) / (2 * e) : (-2 * p) / (b + span);
  const upper = Math.asinh(Math.sqrt((radius - 1 - turn) / Math.abs(turn)));
  const steps = 16384;
  let gamma = 0;
  let longitude = 0;
  let time = 0;
  function add(weight: number, drag: number, clock: number) {
    gamma += weight;
    longitude -= weight * (l - a * e + a * drag);
    time -= weight * (a * (l - a * e) + clock);
  }
  for (let i = 0; i <= steps; i++) {
    const weight = (i === 0 || i === steps ? 1 : i % 2 ? 4 : 2) / (3 * steps);
    const u = (upper * i) / steps;
    const length = Math.sqrt(Math.abs(turn));
    const rho = turn + (length * Math.sinh(u)) ** 2;
    const momentum = p + e * rho * (2 + rho);
    const other = p + rho * (2 * e - signed + e * rho);
    const scale = Math.sqrt((b + e * (rho + turn)) * other);
    const speed = length * Math.sinh(u) * scale;
    const drag = k / (momentum + speed);
    // The turn-to-detector interval occurs on both legs.
    add((4 * upper * length * Math.cosh(u) * weight) / scale, drag, (1 + (1 + rho) ** 2) * drag);

    // The remaining leg from r₀ to infinity is regular in x = 1/r.
    const x = i / (steps * radius);
    const q = e + (p - e) * x * x;
    const radial = Math.sqrt(q * q - k * (x * (1 - x)) ** 2);
    const d = k / (q + radial);
    add(weight / (radius * radial), d * x * x, d * (1 + x * x));
  }
  const latitude = polarTransit(e, l, c, gamma);
  return {
    radius: 1 + turn,
    z: Math.sign(polar) * latitude.z,
    crossings: c === 0 ? 0 : latitude.crossings,
    longitude: longitude - (2 * a) / turn + latitude.longitude,
    time: time + latitude.time + 2 * (1 + turn + 2 * Math.log(Math.abs(turn)) - 2 / turn),
    universe: turn < 0 ? -1 : 0,
  };
}

/**
 * Equatorial subextremal return from r₀ in the outgoing chart to ingoing
 * infinity. Only for exterior launches with one simple turn just below r₋,
 * P(r₀) > 0, nonzero P(r₋) and a forbidden interval at r₋−(r₊−r₋)/16.
 * The impact L/E fixes the entire trajectory.
 * Integrate each ordinary null chart separately, switching at P = 0 and at
 * the turn. This reference never uses the shader’s regular inner coordinates.
 */
export function innerTransit(space: Spacetime, radius: number, impact: number) {
  const { spin: a, charge } = space;
  const d = Math.sqrt(1 - a * a - charge * charge);
  const inner = 1 - d;
  const outer = 1 + d;
  const m = impact - a;
  const k = m * m;
  const momentum = (r: number) => r * r - a * m;
  // Close horizons can put other positive roots below this turning point.
  const turn = bisect(
    inner - d / 8,
    inner,
    (r) => momentum(r) ** 2 < (r - outer) * (r - inner) * k,
  );
  const p = momentum(turn);
  const side = Math.sign(p);
  const length = Math.abs(p);
  let longitude = 0;
  let time = 0;

  function flip(r: number, delta: number, sign: number) {
    const integral = (2 * Math.log(outer - r) - Math.log(delta)) / (2 * d);
    longitude += 2 * sign * a * integral;
    time += 2 * sign * (r + Math.log(delta) + (2 - charge * charge) * integral);
  }

  // r = turn + z² removes the turning pole. z = |P(turn)| sinh u
  // resolves the other short scale where √R becomes comparable to |P|.
  const steps = 1024;
  const weight = (i: number) => (i === 0 || i === steps ? 1 : i % 2 ? 4 : 2) / (3 * steps);
  const coordinate = (r: number) => Math.asinh(Math.sqrt(r - turn) / length);
  function leg(from: number, to: number, sign: number) {
    for (let i = 0; i <= steps; i++) {
      const u = from + ((to - from) * i) / steps;
      const z = length * Math.sinh(u);
      const r = turn + z * z;
      const h = momentum(r);
      const scale = Math.sqrt((r + turn) * (h + p) - (r + turn - 2) * k);
      const drag = k / (h + sign * z * scale);
      const interval = (2 * (to - from) * length * Math.cosh(u) * weight(i)) / scale;
      longitude -= interval * (m + a * drag);
      time -= interval * (a * m + (r * r + a * a) * drag);
    }
  }

  let start = 0;
  if (p < 0) {
    const zero = Math.sqrt(a * m);
    start = coordinate(zero);
    leg(0, start, -1);
    flip(zero, (outer - zero) * (zero - inner), 1);
  }
  leg(start, coordinate(radius), 1);
  const inbound = { longitude, time };
  flip(turn, (p * p) / k, side);
  const closest = { longitude, time };
  longitude += inbound.longitude;
  time += inbound.time;

  // The part beyond r₀ occurs once. Use x = 1/r through infinity.
  for (let i = 0; i <= steps; i++) {
    const x = i / (radius * steps);
    const h = 1 - a * m * x * x;
    const speed = Math.sqrt(h * h - k * x * x * (1 - outer * x) * (1 - inner * x));
    const drag = k / (h + speed);
    const interval = weight(i) / (radius * speed);
    longitude -= interval * (m + a * x * x * drag);
    time -= interval * (a * m + (1 + a * a * x * x) * drag);
  }
  return { turn, side, longitude, time, closest };
}
