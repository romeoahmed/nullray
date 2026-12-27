import {
  chartSign,
  combine,
  contract,
  inner,
  kerrGeometry,
  oblateRates,
  polarTrig,
  pushOblateRates,
  raise,
} from "./geometry.ts";
import type { FourVector, KerrGeometry } from "./geometry.ts";
import type { ObserverFrame } from "./observer.ts";

/** Launch axes carried as Cartesian tangents along the worldline. */
export type Triad = readonly [FourVector, FourVector, FourVector];

/**
 * Levi-Civita transport of three axes for one coordinate rate.
 *
 * @remarks
 * All vectors belong to the same Cartesian KS chart. Contract the connection
 * for g = η + f k ⊗ k before raising the free index. The symmetric part of Dk
 * on the transverse plane is σr/Σ times the identity. Its skew part is a
 * rotation of magnitude a cosθ/Σ. Both are regular on the rotation axis.
 */
export function parallelRate(g: KerrGeometry, u: FourVector, axes: Triad): Triad {
  const { principal: k, polar: t, azimuthal: e, sigma, factor: f, point } = g;
  const sign = chartSign(point.chart);
  const [sine, cosine] = polarTrig(point.inclination);
  const r = point.radius;
  const a = g.space.spin;
  const twist = (a * cosine) / sigma;
  const theta = combine(t, r / sigma, e, sign * twist);
  const longitude = combine(e, r / sigma, t, -sign * twist);
  const radius = combine([0, k[1], k[2], k[3]], sign, longitude, sign * a * sine);
  // df = 2[(1−rf)dr + f a² cosθ sinθ dθ] / Σ.
  const gradient = combine(radius, (2 * (1 - r * f)) / sigma, theta, 2 * f * a * sine * twist);
  const ku = contract(k, u);
  const tu = contract(t, u);
  const eu = contract(e, u);
  const du = contract(gradient, u);
  const rate = (s: FourVector) => {
    const ks = contract(k, s);
    const ts = contract(t, s);
    const es = contract(e, s);
    const coefficient =
      (du * ks + contract(gradient, s) * ku) / 2 + ((f * sign * r) / sigma) * (tu * ts + eu * es);
    const skew = combine(t, eu * ks + es * ku, e, -tu * ks - ts * ku);
    return raise(
      g,
      combine(combine(gradient, (ku * ks) / 2, k, -coefficient), 1, skew, -f * twist),
    );
  };
  return [rate(axes[0]), rate(axes[1]), rate(axes[2])];
}

/** Push carried axes across an ordinary null-chart overlap by its tangent map. */
export function changeTriadChart(
  source: KerrGeometry,
  axes: Triad,
  angle: number,
): Triad | undefined {
  const { point, delta, space } = source;
  const target = kerrGeometry(space, {
    ...point,
    chart: point.chart === "ingoing" ? "outgoing" : "ingoing",
    azimuth: point.azimuth + angle,
  });
  if (!target || delta === 0) {
    return undefined;
  }
  const sign = chartSign(point.chart);
  const [sine] = polarTrig(point.inclination);
  const push = (v: FourVector) => {
    const [time, radial, polar, longitude] = oblateRates(source, v);
    const factor = (-2 * sign * radial) / delta;
    return pushOblateRates(target, [
      time + factor * (2 * point.radius - space.charge ** 2),
      radial,
      polar,
      longitude + factor * space.spin * sine,
    ]);
  };
  return [push(axes[0]), push(axes[1]), push(axes[2])];
}

/** Accept a carried frame only while the metric residual remains within the f32 upload scale. */
export function gyroscopeFrame(
  geometry: KerrGeometry,
  velocity: FourVector,
  axes: Triad,
): ObserverFrame | undefined {
  const basis = [velocity, ...axes] as const;
  for (const [i, u] of basis.entries()) {
    for (const [j, v] of basis.entries()) {
      if (j > i) {
        break;
      }
      const expected = i !== j ? 0 : i === 0 ? -1 : 1;
      if (!(Math.abs(inner(geometry, u, v) - expected) < 1e-6)) {
        return undefined;
      }
    }
  }
  return { velocity, radial: axes[0], polar: axes[1], azimuthal: axes[2] };
}
