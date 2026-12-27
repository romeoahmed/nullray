# Working on Nullray

Nullray is an unreleased TypeScript and native WebGPU/WGSL prototype for Kerr–Newman optics. Start with the [documentation map](docs/README.md) and [coverage](docs/validation/coverage.md).

## Before editing

- For optics, read [spacetime conventions](docs/physics/spacetime.md), the relevant source and transport models, and [numerics](docs/numerics/geodesics.md).
- For runtime or UI changes, read [architecture](docs/engineering/architecture.md). For GPU changes, also read the [shader contracts](docs/engineering/shaders.md).
- Preserve unrelated changes. Avoid incidental upgrades and formatting. Check [NOTICE](NOTICE.md) and licenses before adapting external material.

## Run the relevant checks

Use Node.js 26+ and pnpm. Install with `pnpm install --frozen-lockfile`. Start a local server with `pnpm dev`. [Package scripts](package.json) define the commands. Choose checks from the [validation matrix](docs/validation/methods.md#checks-by-change-type).

- `pnpm check` runs `pnpm lint` and `pnpm typecheck`. Use `pnpm lint:css` for styles alone. `pnpm build` includes static checks. Check formatting with `pnpm fmt:check`.
- `pnpm test` runs all four test projects. Use `pnpm test:cpu` for CPU tests alone.
- `pnpm test:gpu` runs WGSL and ABI checks on a real adapter. `pnpm test:ui` exercises interaction and worker lifetimes. `pnpm test:visual` verifies production PNG and JSON downloads, reopens the records and saves images for review. Install missing Chromium with `pnpm exec playwright install chromium`.
- For documentation only, run `pnpm exec oxfmt --check README.md docs AGENTS.md NOTICE.md`. Verify links, anchors, formulas, commands and status.
- Finish a coherent change before full browser and visual checks. Benchmark only a specific comparison. Stop temporary servers and watchers. Report changes, results, unavailable adapters, skipped checks and remaining limits. Mocks and empty runs provide no GPU evidence.

## Keep ownership explicit

- Decode external `unknown` data once in `src/scene/`. Validate coupled physical edits and camera placement atomically. Trust accepted values. A cast or brand cannot validate input. Update unshipped schema 1 directly and remove obsolete paths.
- Keep calculations pure in `src/physics/`. Use readonly records, explicit inputs, exhaustive unions without catch-all defaults, native ESM and type-only imports. Keep local mutation in numerical loops. Document buffer writes and contracts that the types leave implicit in English using the [comment conventions](docs/engineering/development.md#comments).
- `src/gpu/` owns resources, `src/runtime/` schedules bounded worker submissions and `src/ui/` owns browser interaction. Dispose resources, reject stale revisions and remount a transferred canvas with a fresh element.
- Camera edits reuse the free-fall endpoint. Navigation never supplies physical velocity. Default to native pixels, respect fixed scales and adapt playback only in Auto. Raster policy must preserve optical tolerances and validity.

## Preserve numerical meaning

- Keep units, signature, Carter convention and future momentum during backward integration. Retain zero and negative Killing energy. Use neutral emitters in charged geometry. Apply frequency transport once. Keep lensing, emission and display distinct.
- Distinguish chart switches, block transitions, signed infinity, emission, singularity, proven source exclusion and unresolved work. Exhausted budgets or unexplained NaNs cannot establish success. Preserve event order and missing weights.
- Trace direct rays for settling and photographs. Reconstruction requires end-to-end benefit at comparable image error with source domains and unfinished work intact.
- Keep WGSL optical arithmetic in f32. Oxfmt and Oxlint do not check WGSL. Guard roots and divisions before evaluation. WGSL `select` evaluates both alternatives. Verify rearrangements and precision changes numerically. Use the shared GPU requirements. Never assume subgroup width or lane mapping.
- Use independent references, shared quantized inputs and quantity-specific tolerances. Retain minimized failures and replay provenance. Keep status in coverage and equations with their model. Update affected links. Claims about the maximal extension, critical images and nonlinear stellar flux require direct evidence.
