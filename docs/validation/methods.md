# Validation and measurement

Choose evidence for the quantity that changed. [Coverage](coverage.md) links predictions to executable checks and explains their limits. Run [commands](../engineering/development.md#commands) from the repository root.

## Checks by change type

| Change                     | What to verify                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Scene, view or session     | Run `pnpm check` and `pnpm test:cpu`. Include coupled edits and replay through the relevant external boundary.          |
| Physics or numerics        | Compare an analytic limit or independent reference over a stated domain. Check invariants as well as observables.       |
| WGSL or GPU layout         | Run `pnpm test:gpu`. Compile, submit and read back the affected path on a real adapter with shared quantized inputs.    |
| Worker, canvas or controls | Run `pnpm test:ui`. Check stale revisions, resource lifetime, retry and focus where relevant.                           |
| CSS or layout              | Run `pnpm build`, `pnpm fmt:check` and browser checks. Inspect desktop, touch and keyboard layouts.                     |
| Image formation or export  | Measure linear image error and missing weight. Run `pnpm test:visual` and inspect the downloaded files.                 |
| Documentation only         | Run `pnpm exec oxfmt --check README.md docs AGENTS.md NOTICE.md`. Check links, anchors, equations, commands and status. |

Combine rows when a change crosses layers. A production build includes static checks. Report unavailable adapters and skipped checks.

[GPU support](../../tests/support/gpu.ts) manages devices, error scopes and readback. Tests that request the [optics fixture](../../tests/gpu/compute.ts) get a fresh engine with a diffuse sky and no point sources. Use the bundled catalogue for end-to-end checks or supply the stars needed by a lensing experiment.

## Reference independence

Compare metric, trajectory, endpoint, spectrum, material transfer, detector and display separately. Use the same quantized inputs wherever two paths model the same launch. Choose units and tolerances for each observable. Near a critical orbit, ask which side of the boundary a ray reaches and how far the launch is from the boundary.

- The [Boyer–Lindquist Hamiltonian](../../tests/reference/hamiltonian.ts) differentiates the metric and transports vectors with its connection. The [heated reference](../../tests/reference/heated.ts) differentiates a scalar Hamiltonian by finite differences, integrates at fixed Boyer–Lindquist time steps and locates the first exit even after a radial turn. Both calculations use coordinates that become singular at a horizon. Use regular analytic families and block histories there.
- [Exact dyadic arithmetic](../../tests/reference/dyadic.ts) checks the signs of rounded-input polynomials. [Disk integrals](../../tests/reference/disk.ts) and a [spherical lens](../../tests/reference/lensing.ts) supply separate predictions for radiation and stellar flux. The lens reference uses bisection in periapsis, Simpson quadrature and a finite-difference slope. Hold the angular response fixed. Compare flux in an aperture containing all the intended images and repeat with a brighter source to distinguish background subtraction error from lens error.
- [Polarization](../../tests/reference/polarization.ts), [sky](../../tests/reference/sky.ts), [structure](../../tests/reference/structure.ts) and [bloom](../../tests/reference/bloom.ts) references test specific operations. Shared formulas and constants limit what agreement can establish.

## Regression cases

Keep the smallest failing input and its origin beside the assertion. For [pixel regressions](../../tests/gpu/visibility.test.ts), preserve the full detector dimensions and camera when tracing a small region. Use a dark sky to isolate foreground emission.

Use [fast-check](https://fast-check.dev/docs/reference/runners/) to generate bounded, physically consistent inputs. The [barrier test](../../tests/gpu/barriers.test.ts) samples a [scaled integer grid](https://fast-check.dev/docs/reference/arbitraries/primitives/number/) so inputs stay spread across zero after f32 rounding. Keep explicit axis, horizon, signed-zero and nonpositive-energy cases. Test malformed data at the boundary that receives it.

For sequences of edits, keep the [model](https://fast-check.dev/docs/guides/model-based-testing/) independent of the implementation. The [session test](../../tests/cpu/session.test.ts) predicts which combinations are valid and compares both the edited and replayed views with that prediction. To [reproduce a failure](https://fast-check.dev/docs/get-started/quick-start/read-test-reports/), pass the reported `seed` and `path` to `fc.assert`. For command sequences, also pass `replayPath` to `fc.commands`.

## Image and interface acceptance

`pnpm test:visual` builds a temporary production site and opens it in Chromium at 960 × 600. The [acceptance test](../../tests/visual/acceptance.test.ts) selects each preset by ID, waits for export and saves three files per preset (`classic` and `blue`) under `test-results/visual/`.

- `<id>.png` is the downloaded image. The test checks dimensions, channel depth and the embedded Display P3 profile. On a 48-pixel-wide thumbnail, Chromium checks contrast and counts warm pixels. Only Blue jets should exceed the blue-pixel threshold in both halves. Inspect the full image for the shapes of arcs and jets.
- `<id>.json` is the paired record. The test checks the view, dimensions, 64 samples per pixel, spatial sequence and shutter rule. Both presets should have zero missing or extended-range samples at the tested sizes. The test switches to the capture mask, reloads the file in the browser and checks both the restored URL and the active diagnostic.
- `<id>-interface.png` captures the application with the controls visible. It includes browser composition and color conversion.

To refresh the README photographs, run `NULLRAY_4K=1 pnpm test:visual`. It uses the same checks at 3840 × 2160 and saves the results under `test-results/4k/`. Review the downloads, then copy each PNG and its matching JSON to [docs/media](../media/) using the names `classic-disk` and `blue-jets`. Format the records with `pnpm exec oxfmt --write docs/media/*.json`. Keep interface screenshots out of the gallery.

Inspect the arcs, source edges, shadow, stars, highlights and layout. When investigating differences, compare linear radiance before tone mapping. Record the epoch, dimensions, input, sample sequence, endpoints and missing weight. A file header alone cannot establish picture quality.

To measure brightness changes tied to disk renewal, sample the same eight fractional ages across 256 successive [cohorts](../numerics/image-formation.md#source-clocks). Average linear luminance over the frame and the 256 cohorts at each age. Divide the range of those eight means by their mean. Local flicker can disappear in this average.

To check the live filter, turn off the sky, jets and shutter. At the same camera pose and epoch, compare each single-ray frame with its 64-ray photograph before display. Divide the sum of absolute luminance errors by the sum of reference luminances. Compare filtered and unfiltered frames on the same pixels and report any missing samples separately.

For interaction changes, [locate controls by role and accessible name](https://playwright.dev/docs/best-practices). Wait for an observable outcome such as an enabled download. For a settled frame, the [visual test](../../tests/visual/acceptance.test.ts) checks both `aria-busy="false"` on `#observation-state` and a hidden `#retry`. A failure also clears the busy state.

Avoid matching whole messages or sleeping for a fixed delay. Exercise narrow screens, focus, long values, disposal and remounting. Include jet, interior, horizonless and plasma views where relevant. Review motion and HDR on the target display separately. See the [interface guide](../design/experience.md).

## Performance

Choose the benchmark that measures the change. Use `pnpm bench` when the comparison needs both. The [two harnesses](../../benchmarks/) write results under `test-results/bench/`. The [context](../../benchmarks/context.ts) records the executing device, browser and clock. [Fingerprints](../../benchmarks/source.ts) identify optical code and data separately from the benchmark, its shared support and dependency manifests.

| Command                                                           | Measured work                                                                                                                                                                           | Outside timing                                                            |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [`pnpm bench:observation`](../../benchmarks/observation.bench.ts) | Classic disk and Blue jets at 960 × 600. First device and frame notifications, then three sequences of eight camera updates, 16-sample settling, 64-sample photography and PNG receipt. | Browser launch, physical scan-out and file writes                         |
| [`pnpm bench:optics`](../../benchmarks/optics.bench.ts)           | Each [preset](../../src/scene/presets.ts) at 320 × 180 on reused resources. One warmup and eight measurements through queue completion. Each pixel uses one instantaneous center ray.   | Device setup, live filtering, finite shutter, readback, bloom and display |

The observation benchmark holds the detector epoch fixed. Each turn waits for a completed frame. Settling and photograph times are cumulative from their respective requests. Use `settleSamples` and `photographSamples` to match each frame notification with the number of completed samples per pixel. Export starts from a completed photograph. These times include worker scheduling and message delivery. They cannot predict throughput during a continuous drag.

Match the inputs, raster and sampling. Compare wall times at similar image error and missing weight. The optical harness saves the replay input, missing and extended sample counts and the sum of absolute RGB values. A black frame stands out in that sum. Spatial errors require a separate comparison. Preserve raw samples. Three to eight measurements cannot establish tail latency. For small differences, interleave comparable runs on the same machine.

### Timing interpretation

[Vitest](https://vitest.dev/guide/benchmarking) measures wall-clock time. The optics harness includes command encoding, submission and notification from `queue.onSubmittedWorkDone()`. Neither harness requires GPU timestamps.

For pass-level investigation, [WebGPU timestamps](https://www.w3.org/TR/webgpu/#timestamp) require optional `timestamp-query` and `timestampWrites` on the measured passes. Resolve unsigned 64-bit nanoseconds and subtract integers before converting units. Reject counter resets. A zero interval can reflect reduced precision. Keep readback outside the measured passes. Measure a suspect pass in isolation and retain the [end-to-end comparison](https://webgpufundamentals.org/webgpu/lessons/webgpu-timing.html). Timestamp intervals can overlap. A skipped pass does not update its query slots.
