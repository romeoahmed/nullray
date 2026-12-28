struct RayOrder {
  // Physical disk-plane crossings for diagnostics and rotating lens branches.
  crossings: u32,
  // Unwrapped orbital angle in radians for spherical vacuum sky filtering.
  sweep: f32,
}

/**
 * Geometric outcome plus ordered foreground transfer.
 * Kinds: 0 unresolved, 1 asymptotic source, 2 opaque disk surface,
 * 3 singularity, 4 proven source-free characteristic, 5 volume opacity,
 * 6 outer horizon (capture mask only). Spectral validity is separate.
 */
struct RayResult {
  path: KerrOrbit,
  block: vec3i,
  kind: u32,
  end_sign: f32,
  order: RayOrder,
  transfer: Transfer,
}

/**
 * Heated-segment outcome: 0 unresolved, 1 return to separated flow,
 * 2 opaque disk surface, 5 volume opacity. Work counts attempted heated steps.
 */
struct HeatSegment {
  path: KerrOrbit,
  kind: u32,
  work: u32,
  crossings: u32,
  transfer: Transfer,
}

/** Coupled canonical flow only inside the compact heated annulus; its boundary remains transparent. */
fn trace_heat_segment(
  initial: KerrOrbit,
  budget: u32,
  recording: bool,
  block: vec3i,
  incoming: Transfer,
  screen: PolarizationScreen
) -> HeatSegment {
  var transport = incoming;
  var radius = initial.state.radial.x + initial.center.x;
  if (initial.inverse) { radius = 1 / radius; }
  let heating = optical_frame.heating;
  let helical = initial.constants.x - (heating.w / 6) * initial.constants.y;
  let period = 6.283185307179586 / heating.w;
  let flow = HeatFlow(initial.space, optical_frame.plasma.xy, heating, initial.chart, helical, period);
  var cycles = round(initial.state.radial.z / period);
  var speed = initial.state.radial.y;
  if (initial.inverse) { speed = -speed * radius * radius; }
  let incoming_momentum = vec4f(speed / sqrt(kerr_delta(radius, false)), initial.state.angular);
  let local_time = initial.state.radial.z - cycles * period;
  let launch = HeatState(vec4f(radius, initial.state.direction), incoming_momentum, local_time);
  let start_stage = heat_stage(flow, launch, true);
  if (!start_stage.valid || heat_projection_error(radius, launch.momentum, start_stage.point.momentum) > optical_frame.work.x) {
    return HeatSegment(initial, 0, 1, 0, transport);
  }
  var state = start_stage.point;
  var rate = start_stage.rate;
  var h = -0.01 / max(1, length(initial.state.angular));
  var crossings = 0u;
  for (var attempt = 0u; attempt < budget; attempt++) {
    // Bound the sixfold pattern variation in the active null chart.
    let winding = heat_winding(flow.space.x, heating, flow.chart, state.position.x);
    let phase_rate = abs(winding * rate.position.x) + 6 * length(rate.position.yzw) + abs(heating.w * rate.time);
    if (phase_rate > 0) { h = -min(abs(h), 1 / phase_rate); }
    // matter_limit budgets two midpoint cells. The coupled step uses one.
    h = matter_limit(state.position.x, state.position.yzw, abs(rate.position.x),
      rate.position.yzw, abs(rate.time), flow.chart, 2 * h) / 2;
    let trial = heat_step(flow, state, rate, h);
    if (trial.valid && trial.error <= optical_frame.work.x) {
      let start = state.position;
      let end = trial.state.position;
      let first = rate.position;
      let last = trial.last.position;
      let q = trial.quartic.position;
      let coplanar = start.w == 0 && all(state.momentum.yz == vec2f(0));
      var split = !heat_direction_regular(start.yzw, end.yzw, first.yzw, last.yzw, h, q.yzw)
        || event_ambiguous(start.w, end.w, first.w, last.w, h, q.w);
      for (var i = 0u; i < 2u; i++) {
        let edge = optical_frame.heating[i];
        split = split || event_ambiguous(start.x - edge, end.x - edge, first.x, last.x, h, q.x);
        if (disk_surface_enabled() && coplanar) {
          let disk_edge = optical_frame.space[2u + i];
          split = split || event_ambiguous(start.x - disk_edge, end.x - disk_edge, first.x, last.x, h, q.x);
        }
      }
      if (split) {
        h *= 0.5;
        if (!(abs(h) >= 0x1p-126)) { break; }
        continue;
      }
      var boundary = HeatSurface(trial.state, 1);
      var kind = 0u;
      if ((end.x <= optical_frame.heating.x && end.x < start.x)
        || (end.x >= optical_frame.heating.y && end.x > start.x)) {
        let edge = select(optical_frame.heating.y, optical_frame.heating.x, end.x < start.x);
        boundary = heat_surface(state, rate, trial, h, false, edge);
        kind = 1u;
      }
      let crossing = crosses_zero(start.w, end.w);
      if (disk_surface_enabled()) {
        if (crossing) {
          let equator = heat_surface(state, rate, trial, h, true, 0);
          let disk = optical_frame.space.zw;
          if (equator.fraction <= boundary.fraction && inside_annulus(start.x - disk, end.x - disk,
              first.x, last.x, h, equator.fraction, q.x)) {
            boundary = equator;
            kind = 2u;
          }
        } else if (coplanar) {
          for (var i = 0u; i < 2u; i++) {
            let edge = optical_frame.space[2u + i];
            if (crosses_zero(start.x - edge, end.x - edge)) {
              let candidate = heat_surface(state, rate, trial, h, false, edge);
              if (candidate.fraction <= boundary.fraction) { boundary = candidate; kind = 2u; }
            }
          }
        }
      }
      if (kind == 1u) {
        // A clipped exit is a new point. Enforce its dispersion constraint
        // before committing light, crossings or a new set of separated data.
        let exit = boundary.state;
        let r = exit.position.x;
        let f = heat_force(flow.space, flow.profile, heating, flow.chart, r, exit.position.yzw, exit.time);
        let projected = heat_project(flow, r, exit.position.yzw, sqrt(kerr_delta(r, false)), exit.momentum, f.value);
        if (!projected.valid || heat_projection_error(r, exit.momentum, projected.momentum) > optical_frame.work.x) {
          h *= 0.5;
          if (!(abs(h) >= 0x1p-126)) { break; }
          continue;
        }
        boundary.state.momentum = projected.momentum;
      }
      if (crossing && crosses_zero(start.w, boundary.state.position.w)) { crossings++; }
      if (has_volume()) {
        let mid = heat_interpolate(state, rate, trial, h, boundary.fraction / 2);
        let support = material_support(initial.space, mid.position.x, mid.position.yzw);
        if (any(support)) {
          let at = kerr_geometry_from_direction(initial.space, mid.position.x, mid.position.yzw, initial.chart);
          let momentum = mid.momentum;
          let constants = vec2f(heat_energy(flow, momentum.yzw), momentum.w);
          let times = vec2f(mid.time + cycles * period, mid.time);
          transport = transfer_cell(transport, at, times, optical_frame.times[time_index].clock, constants,
            heat_tangent(flow, at, momentum), support, abs(h) * boundary.fraction, block, screen);
          if (!transport.valid) { return HeatSegment(initial, 0, attempt + 1, crossings, transport); }
          if (transport.transmission == 0) { kind = 5u; }
        }
      }
      state = boundary.state;
      if (kind != 0u || recording) {
        var path = heat_orbit(flow, state);
        path.state.radial.z += cycles * period;
        if (kind == 1u) {
          path.plasma = optical_frame.plasma.xy;
          path.carter_tail = shell_launch(path);
        }
        if (recording) { record_ray(path, block); }
        if (kind != 0u) { return HeatSegment(path, kind, attempt + 1, crossings, transport); }
      }
      // Only a complete accepted step reaches here. A retry keeps the old derivative.
      let change = round(state.time / period);
      state.time -= change * period;
      cycles += change;
      rate = trial.last;
    }
    h *= kerr_step_scale(trial.valid, trial.error, optical_frame.work.x, 0.2);
    if (!(abs(h) >= 0x1p-126)) { break; }
  }
  return HeatSegment(initial, 0, budget, crossings, transport);
}

/**
 * Trace future momentum backward, preserving ordered sources and source-domain identity.
 * Attempt exhaustion is unresolved unless source exclusion was established independently.
 * Recording retains accepted states; it does not force exact horizon intersections.
 */
fn trace_ray(initial: KerrOrbit, recording: bool, screen: PolarizationScreen) -> RayResult {
  var path = initial;
  var block = optical_frame.block;
  var order: RayOrder;
  var transport = empty_transfer();
  if (capture_only) {
    let kind = extremal_mask(initial);
    if (kind >= 0) {
      return RayResult(initial, block, u32(kind), select(0.0, 1.0, kind == 1), order, transport);
    }
  }
  let angular_rate = length(path.state.angular);
  var h = -0.01 / max(1, angular_rate);
  var medium_entry = false;
  if (recording) { record_ray(path, block); }
  let capture_mask = capture_only || optical_frame.sampling.w == 4;
  // A fixed candidate bound for the vacuum barrier proof, independent of
  // the disabled annulus. Both vacuum references have no material.
  var source_radius = select(optical_frame.space.z, 4, optical_frame.sampling.w >= 4);
  if (has_jet()) { source_radius = min(source_radius, optical_frame.jet.x); }
  if (has_plasma() && optical_frame.heating.z > 0) { source_radius = min(source_radius, optical_frame.heating.x); }
  let generator = !capture_mask && source_free_horizon_generator(path, source_radius);
  let source_free = generator || (!capture_mask && source_free_radial_band(path, optical_frame.position.w, source_radius));
  let count_crossings = recording || (readout_mode == scalar_map && optical_frame.sampling.w == 2);
  let schwarzschild = all(path.space == vec2f(0));
  let vacuum = !capture_only && !has_plasma() && path.constants.x > 0;
  // A barrier proves darkness, not the number of crossings. For a
  // Schwarzschild count we can still reach a finite singular endpoint.
  let follow_excluded = recording || (count_crossings && schwarzschild);
  if (generator || (source_free && !follow_excluded)) {
    return RayResult(path, block, 4, 0, order, transport);
  }
  for (var attempt = 0u; attempt < u32(optical_frame.work.y); attempt++) {
    if (!in_throat(path) && !in_inner_patch(path)) {
      path = kerr_condition(path);
      if (!schwarzschild_mode && !capture_only) { path = inner_entry(path); }
    }
    var series = false;
    if (capture_only) {
      if (path.throat.centered && path.center.y == 0) {
        // No finite Mino crossing at P(1) = 0. An outward past ray
        // escapes directly. An inward one needs a proven simple turn.
        if (path.state.radial.y < 0 || exterior_throat_turn(path)) {
          return RayResult(path, block, 1, 1, order, transport);
        }
        return RayResult(path, block, 0, 0, order, transport);
      }
      // In vacuum the radial first integral closes on (r,v). Bound the
      // Mino step on the local dynamical scale even when v is tiny.
      let rate = capture_rate(path, angular_rate);
      if (rate > 0) { h = max(h, -0.25 / rate); }
    } else if (extremal_mode && path.throat.centered) {
      path = throat_condition(path, source_radius);
      let e = path.constants.x;
      let rho = path.state.radial.x;
      series = path.center.y != 0 && source_radius >= 1.5 && abs(path.throat.gap.x) < e * e / 8
        && abs(rho) < 0.0625 && (rho > 0 || in_throat(path));
      if (series) { h = max(h, -0.5 / e); }
      else if (in_throat(path)) { h = max(h, -0.05 / e); }
    }
    // Strictly radial spherical vacuum rays have R = E²r⁴ even at
    // nonzero charge. They hit r = 0 at finite affine but infinite Mino
    // time. Once below all sources, continue in the regular null chart.
    if (!capture_mask && path.space.x == 0 && !has_plasma() && path.constants.x != 0
      && all(path.constants.yz == vec2f(0)) && all(path.state.angular == vec3f(0))) {
      let radius = path.state.radial.x + path.center.x;
      let speed = select(path.state.radial.y, -path.state.radial.y, path.inverse);
      if ((radius < 0 && speed < 0) || (radius > 0 && speed > 0 && spherical_core(path) && radius < source_radius)) {
        var endpoint = path.state;
        endpoint.radial = vec4f(0, 0, endpoint.radial.zw);
        block = kerr_continue_block(path, endpoint, -1, block);
        if (block.x < 0) { return RayResult(path, block, 0, 0, order, transport); }
        path.inverse = false;
        path.state = endpoint;
        if (recording) { record_ray(path, block); }
        return RayResult(path, block, 3, sign(radius), order, transport);
      }
    }
    // Schwarzschild R=E²r⁴+K r(2-r)>0 inside the horizon: an inward past ray cannot turn.
    // Once below all sources, causal termination avoids numerically reflecting at the singularity.
    if (!capture_mask && schwarzschild) {
      var radius = path.state.radial.x + path.center.x;
      var inward = path.state.radial.y > 0;
      if (path.inverse) { radius = 1 / radius; inward = path.state.radial.y < 0; }
      if (radius > 0 && radius < min(2.0, source_radius) && inward) {
        // The untraced arc is shorter than π. It can still cross the
        // equator once, so complete the angular observable separately.
        let j = path.state.angular;
        let angular = length(j);
        let n = path.state.direction;
        if (count_crossings && n.z != 0 && angular > 0) {
          let angle = schwarzschild_sweep(radius, angular, path.constants.x, path.plasma);
          if (!(angle >= 0)) { return RayResult(path, block, 0, 0, order, transport); }
          let end_z = n.z * cos(angle) - (cross(j, n).z / angular) * sin(angle);
          if (crosses_zero(n.z, end_z)) { order.crossings++; }
        }
        return RayResult(path, block, 3, 1, order, transport);
      }
    }
    if (has_plasma() && optical_frame.heating.z > 0) {
      // Compare coordinates before a reciprocal round trip at an exact boundary.
      let x = path.state.radial.x;
      let band = kerr_span(path, optical_frame.heating.xy);
      let enters = (x > band.x && x < band.y)
        || (x == band.x && path.state.radial.y < 0)
        || (x == band.y && path.state.radial.y > 0);
      if (enters || medium_entry) {
        medium_entry = false;
        let heated = trace_heat_segment(path, u32(optical_frame.work.y) - attempt, recording, block, transport, screen);
        order.crossings += heated.crossings;
        path = heated.path;
        transport = heated.transfer;
        if (heated.kind != 1u) {
          return RayResult(path, block, heated.kind, select(0.0, 1.0, heated.kind != 0u), order, transport);
        }
        attempt += heated.work - 1u;
        h = -0.01 / max(1, length(path.state.angular));
        continue;
      }
    }
    var trial: KerrStep;
    if (series) { trial = throat_step(path, h, optical_frame.work.x); }
    else if (vacuum && (path.center.x == 0 || kerr_roots().kind == HORIZON_PAIR)
             && (path.inverse || path.space.x != 0)) {
      // The spherical core and the extremal throat have their own flow.
      trial = vacuum_step(path, h, optical_frame.work.x, schwarzschild_mode || schwarzschild);
    } else { trial = kerr_step(path, h, optical_frame.work.x); }
    let accepted = trial.valid && trial.error <= optical_frame.work.x;
    if (accepted && !orbit_events_isolated(path.state, trial, h)) {
      h *= 0.5;
      if (!(abs(h) >= 0x1p-126)) { break; }
      continue;
    }
    if (accepted && crosses_zero(path.state.radial.y, trial.state.radial.y)) {
      // The cubic used to locate and clip the turn is lower order.
      if (series && abs(h) * path.constants.x > 0.025) {
        h *= 0.25;
        continue;
      }
      let t = crossing_fraction(path.state.radial.y, trial.state.radial.y,
                                trial.first.radial.y, trial.last.radial.y, h, trial.quartic.y);
      var candidate = kerr_interpolate(path.state, trial, h, t);
      if (compensated_clock(path)) {
        // Interpolate a local increment. The absolute clock can exceed
        // a million M before the first return to an ordinary chart.
        let w = hermite_weights(t);
        let start = path.state.radial.zw;
        let dt = shell_sum(trial.state.radial.zw, -start);
        let rate = w.z * trial.first.radial.z + w.w * trial.last.radial.z;
        let increment = w.y * dt.x + h * rate + quartic_weight(t) * trial.quartic.z;
        candidate.radial = vec4f(candidate.radial.xy, shell_sum(start, vec2f(increment, 0)));
      }
      let turn = project_turn(path, candidate, optical_frame.work.x);
      if (!turn.valid) {
        h *= 0.5;
        continue;
      }
      trial.state = turn.state;
      h *= t;
      let clipped_rate = kerr_derivative(path, trial.state);
      if (!clipped_rate.valid) { return RayResult(path, block, 0, 0, order, transport); }
      trial.last = clipped_rate.state;
      // Restrict the leading coefficient of the dense polynomial to [0,t].
      trial.quartic *= t * t * t * t;
    }
    if (accepted && capture_only) {
      // The turn has already been isolated. No source, chart time or
      // physical direction is sampled between these two radial boundaries.
      path.state = trial.state;
      let x = path.state.radial.x;
      if (path.inverse && x <= 0) { return RayResult(path, block, 1, 1, order, transport); }
      if (kerr_root_distance(path, x, true) <= 0) {
        return RayResult(path, block, 6, 0, order, transport);
      }
    } else if (accepted) {
      if (extremal_mode && path.throat.centered && path.center.y == 0
          && crosses_zero(path.state.radial.x, trial.state.radial.x)) {
        return RayResult(path, block, 0, 0, order, transport);
      }
      var boundary = KerrSurface(trial.state, 1);
      var kind = 0u;
      let radial_crossing = crosses_zero(path.state.radial.x + path.center.x, trial.state.radial.x + path.center.x);
      let coplanar = path.state.direction.z == 0 && all(path.state.angular.xy == vec2f(0));
      if (capture_mask && kerr_root_distance(path, trial.state.radial.x, true) <= 0) {
        let outer = kerr_roots().outer;
        var coordinate = select(outer, 1 / outer, path.inverse);
        if (path.center.x != 0) { coordinate = sqrt(kerr_roots().discriminant); }
        let horizon = kerr_surface(path, trial, h, false, coordinate);
        if (crosses_zero(path.state.direction.z, horizon.state.direction.z)) { order.crossings++; }
        path.state = kerr_oriented(horizon.state);
        if (recording) { record_ray(path, block); }
        return RayResult(path, block, 6, 0, order, transport);
      }
      if (radial_crossing && (path.inverse || path.space.x == 0 || coplanar)) {
        boundary = kerr_surface(path, trial, h, false, -path.center.x);
        kind = select(3u, 1u, path.inverse);
      }
      if (has_plasma() && optical_frame.heating.z > 0) {
        let band = kerr_span(path, optical_frame.heating.xy);
        for (var i = 0u; i < 2u; i++) {
          let edge = band[i];
          if (crosses_zero(path.state.radial.x - edge, trial.state.radial.x - edge)) {
            let candidate = kerr_surface(path, trial, h, false, edge);
            if (candidate.fraction < boundary.fraction) { boundary = candidate; kind = 7u; }
          }
        }
      }
      let crossing = crosses_zero(path.state.direction.z, trial.state.direction.z);
      if (disk_surface_enabled() && (crossing || coplanar)) {
        // A reciprocal chart reverses the two disk edges.
        let span = select(optical_frame.space.zw, optical_frame.space.wz, path.inverse);
        let lo = disk_edge_coordinate(path, span.x);
        let hi = disk_edge_coordinate(path, span.y);
        let a = vec2f(disk_distance(path.state, lo), disk_distance(path.state, hi));
        let b = vec2f(disk_distance(trial.state, lo), disk_distance(trial.state, hi));
        if (crossing) {
          let equator = kerr_surface(path, trial, h, true, 0);
          if (equator.fraction <= boundary.fraction && inside_annulus(a, b,
              trial.first.radial.x, trial.last.radial.x, h, equator.fraction, trial.quartic.x)) {
            boundary = equator;
            kind = 2u;
          }
        } else {
          for (var i = 0u; i < 2u; i++) {
            let edge = select(lo, hi, i == 1u);
            let start = a[i];
            let end = b[i];
            if (!crosses_zero(start, end)) { continue; }
            let u = crossing_fraction(start, end, trial.first.radial.x, trial.last.radial.x, h, trial.quartic.x);
            if (u <= boundary.fraction) {
              let at = kerr_interpolate(path.state, trial, h, u);
              boundary = KerrSurface(at, u);
              boundary.state.radial.x = edge.x;
              boundary.state.coordinate_tail = edge.y;
              kind = 2u;
            }
          }
        }
      }
      if (kind == 7u) {
        // A dense radial velocity need not satisfy the first integral at
        // the clipped radius. Correct it before switching to the heated flow.
        // Leave the speed alone near a turn where subtraction loses sign.
        let shell = kerr_radial(path, boundary.state.radial.x);
        let square = shell.p * shell.p;
        let product = shell.delta * shell.mass;
        let potential = square - product;
        let incoming = boundary.state.radial.y;
        if (potential > shell_cancellation * max(square, abs(product)) && incoming != 0) {
          let velocity = sign(incoming) * sqrt(potential);
          if (abs(velocity - incoming) > optical_frame.work.x * (1 + abs(incoming))) {
            h *= 0.5;
            if (!(abs(h) >= 0x1p-126)) { break; }
            continue;
          }
          boundary.state.radial.y = velocity;
        }
      }
      // A turn-clipped segment can enter or leave an exterior. Both sources are
      // outside the outer horizon, so all contributing cells share that endpoint's block.
      var next_block = kerr_continue_block(path, boundary.state, h * boundary.fraction, block);
      let exterior = select(block, next_block, next_block.x == 0);
      transport = transfer_segment(transport, path, trial, boundary, h, exterior, screen);
      if (!transport.valid) { return RayResult(path, block, 0, 0, order, transport); }
      if (transport.transmission == 0) {
        boundary = KerrSurface(kerr_interpolate(path.state, trial, h, transport.stop), transport.stop);
        next_block = exterior;
        kind = 5u;
      }
      if (crosses_zero(path.state.direction.z, boundary.state.direction.z)) { order.crossings++; }
      // In spherical vacuum J is constant. Accumulate |J| times the accepted
      // backward Mino interval, including the final fraction to infinity.
      // This also measures winding for rays lying in the equatorial plane.
      if (path.space.x == 0 && !has_plasma()) { order.sweep -= angular_rate * h * boundary.fraction; }
      if (next_block.x < 0) { return RayResult(path, block, 0, 0, order, transport); }
      block = next_block;
      if (kind == 7u) {
        medium_entry = true;
        path.state = kerr_oriented(boundary.state);
        if (recording) { record_ray(path, block); }
        continue;
      }
      if (kind != 0u) {
        let end_sign = select(sign(path.state.radial.x + path.center.x), 1.0, kind == 2u || kind == 5u);
        path.state = kerr_oriented(boundary.state);
        if (kind == 1u || kind == 3u) { path.state.radial.x = -path.center.x; }
        if (recording) { record_ray(path, block); }
        return RayResult(path, block, kind, end_sign, order, transport);
      }
      let bifurcation_turn = path.bifurcation.z != 0 && crosses_zero(path.state.radial.y, trial.state.radial.y);
      path.state = kerr_oriented(trial.state);
      if (in_inner_patch(path)) { path = inner_exit(path); }
      else if (in_throat(path) && path.chart < 0 && path.state.radial.y == 0) {
        path = throat_turn(path);
        if (path.chart < 0) { return RayResult(path, block, 0, 0, order, transport); }
      } else if (bifurcation_turn) { path = kerr_bifurcation_flip(path); }
      else if (path.state.radial.y == 0 && spherical_core(path)) { path = spherical_turn_chart(path); }
      if (recording) { record_ray(path, block); }
    }
    h *= kerr_step_scale(trial.valid, trial.error, optical_frame.work.x, select(0.25, 1 / f32(throat_order - 1u), series));
    if (!(abs(h) >= 0x1p-126)) { break; }
  }
  return RayResult(path, block, select(0u, 4u, source_free), 0, order, transport);
}
