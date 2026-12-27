# Development

Use Node.js 26+ and pnpm. Keep the checked-in lockfile. The [package scripts](../../package.json) run directly from the repository root.

## Commands

| Command                          | Purpose                                                                         |
| -------------------------------- | ------------------------------------------------------------------------------- |
| `pnpm install --frozen-lockfile` | Install the recorded dependency graph                                           |
| `pnpm dev`                       | Serve the application locally                                                   |
| `pnpm check`                     | Run lint and type checks                                                        |
| `pnpm lint`                      | Run type-aware Oxlint and Stylelint                                             |
| `pnpm lint:css`                  | Run Stylelint alone                                                             |
| `pnpm typecheck`                 | Check all three TypeScript projects                                             |
| `pnpm build`                     | Run static checks and build the production bundle                               |
| `pnpm preview`                   | Serve the existing production bundle                                            |
| `pnpm test`                      | Run all four test projects                                                      |
| `pnpm test:cpu`                  | Check CPU behavior and physical references in Node.js                           |
| `pnpm test:gpu`                  | Compile, submit and read back WebGPU work in Chromium                           |
| `pnpm test:ui`                   | Exercise controls, worker lifetime and recovery in Chromium                     |
| `pnpm test:visual`               | Build a temporary production site, verify both downloads and reopen the records |
| `pnpm bench`                     | Run both benchmarks in sequence                                                 |
| `pnpm bench:optics`              | Isolate GPU optics for a specific comparison                                    |
| `pnpm bench:observation`         | Measure complete browser observation sequences                                  |
| `pnpm fmt` / `pnpm fmt:check`    | Format files or check existing formatting                                       |

Install a missing browser with `pnpm exec playwright install chromium`. The GPU and UI projects use Vitest's [Playwright provider](https://vitest.dev/config/browser/playwright). The visual project drives Chromium from Node to check real downloads. It runs at 960 × 600 by default. See [image acceptance](../validation/methods.md#image-and-interface-acceptance) for the 4K workflow. Choose checks from the [validation matrix](../validation/methods.md#checks-by-change-type).

The [CI workflow](../../.github/workflows/ci.yml) checks formatting, builds the site and runs `pnpm test:cpu` on Ubuntu. Successful builds on `main` deploy to GitHub Pages at `/nullray/`. Run `pnpm test` locally for GPU, UI and visual coverage.

## Configuration

[Vite](../../vite.config.ts) uses [`esnext` output](https://vite.dev/config/build-options#build-target) so explicit resource management can ship as native syntax. Keep the module worker constructor in the form `new Worker(new URL("./worker/main.ts", import.meta.url), { type: "module" })` for Vite's worker graph. Import WGSL with `?raw`.

[Vitest](../../vitest.config.ts) discovers `*.test.ts` under `tests/cpu`, `tests/gpu`, `tests/browser` and `tests/visual`. The CPU and visual drivers use [native imports](https://vitest.dev/config/experimental.html#experimental-vitemodulerunner). GPU consumers run in order to avoid competing for one adapter. [Benchmarks](../validation/methods.md#performance) run separately from tests.

[TypeScript](../../tsconfig.json) uses [strict mode by default](https://www.typescriptlang.org/tsconfig/strict.html). The root configuration disables emit and references three projects. `tsc -b` checks shared modules in each environment that imports them. The compiler writes ignored `.tsbuildinfo` files.

The app selects `DOM` and the worker selects `WebWorker` through [`lib`](https://www.typescriptlang.org/tsconfig/lib.html). [`libReplacement`](https://www.typescriptlang.org/tsconfig/libReplacement.html) lets the [package aliases](../../package.json) pin their declarations to `@types/web` and `@types/webworker` independently of the compiler. Both packages include iterable and async iterable declarations. The Node project uses `ESNext` and `@types/node`.

[`skipLibCheck`](https://www.typescriptlang.org/tsconfig/skipLibCheck.html) skips checking declaration files themselves. Vite, Vitest and Playwright declarations reference globals from multiple environments. Adding those globals to satisfy the declarations would also expose them to application code. TypeScript still checks how the project uses the declared APIs.

| Project                                          | Globals and entry points                                                       |
| ------------------------------------------------ | ------------------------------------------------------------------------------ |
| [App](../../tsconfig.app.json)                   | Web platform, application, browser and GPU tests, browser benchmarks           |
| [Worker](../../src/runtime/worker/tsconfig.json) | Worker globals and all worker modules                                          |
| [Node](../../tsconfig.node.json)                 | Node globals, configuration, CPU and reference tests, production visual driver |

[Oxlint](../../.oxlintrc.json) uses [type-aware rules](https://oxc.rs/docs/guide/usage/linter/type-aware). [Oxfmt](../../.oxfmtrc.json) owns formatting and import ordering. [Stylelint](../../.stylelintrc.json) extends the standard rules and checks custom properties against the theme. None of these checks executes [WGSL](shaders.md).

## Code conventions

- Use native ESM, explicit `.ts` extensions, type-only imports and [erasable TypeScript](https://nodejs.org/api/typescript.html). Node execution strips types without checking them.
- Decode external data as `unknown` at the [scene boundary](../../src/scene/). Validate coupled changes together. Internal calculations may assume accepted inputs. Guard physical domains, singular arithmetic and ownership transitions where they arise.
- Prefer explicit arguments, readonly records and [discriminated unions](https://www.typescriptlang.org/docs/handbook/typescript-in-5-minutes-func.html). [Narrow](https://www.typescriptlang.org/docs/handbook/2/narrowing.html) by the tag. Handle each case explicitly without a catch-all. The [exhaustiveness rule](https://oxc.rs/docs/guide/usage/linter/rules/typescript/switch-exhaustiveness-check) reports omitted variants.
- Keep local loops and typed-array mutation in integration, quadrature and packing. Preserve summation order unless the change has numerical evidence. Readonly properties do not freeze array elements.
- Give resources explicit [owners](architecture.md). Use `DisposableStack` for partial construction and `move()` to hand over a completed lifetime. Submit commands before replacing shared uniforms or textures.
- Share choices and limits between controls and decoders. [Presentation controls](../../src/scene/presentation.ts) illustrate the pattern.

## Comments

Use `/** ... */` for declaration contracts and `//` for local reasoning. Explain units, domains, charts, reference frames, aliasing, ownership, writes to caller storage and the meaning of failure when the types leave them open. Use [TSDoc](https://tsdoc.org/) tags for longer contracts. Avoid restating names and types.

In WGSL document packed lanes, normalization, arithmetic prerequisites and validity flags. Keep derivations in the relevant physics or numerics page.

## Native browser baseline

Use a secure context, normally localhost during development. The renderer needs [core WebGPU](shaders.md#arithmetic-and-features) in a dedicated worker, OffscreenCanvas and a Display P3 canvas. It requests a device with the default limits and no optional features. HDR also needs extended canvas tone mapping. GPU availability varies with the OS, browser and adapter.

Prefer native controls and [Baseline Newly available](https://web.dev/baseline) features, following [Modern Web Guidance](https://github.com/GoogleChrome/modern-web-guidance). The interface uses [declarative dialogs and popovers](https://developer.chrome.com/docs/modern-web-guidance/guides/ui-behaviors/declarative-dialog-popover-control), exclusive details, [range inputs](https://developer.chrome.com/docs/modern-web-guidance/guides/forms/slider) and [CSS anchor positioning](https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/position-area). [CloseWatcher](https://developer.mozilla.org/en-US/docs/Web/API/CloseWatcher) handles close requests for the ray inspector, photograph and image-only view.

The [control styles](../../src/ui/styles/controls.css) opt into [customizable selects](https://developer.mozilla.org/en-US/docs/Learn_web_development/Extensions/Forms/Customizable_select) with `appearance: base-select` on both `select` and `::picker(select)`. The browser owns focus, selection and keyboard navigation. This enhancement can ship ahead of Baseline. The application also requires `using`, `DisposableStack` and `Promise.withResolvers`.
