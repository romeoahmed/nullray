# WGSL implementation

[WebGPU](https://www.w3.org/TR/webgpu/) defines resources and dispatch. [WGSL](https://www.w3.org/TR/WGSL/) defines shader arithmetic, layout and synchronization. Start with [geodesics](../numerics/geodesics.md) or [image formation](../numerics/image-formation.md) for the equations.

## Module assembly

[shaders.ts](../../src/gpu/optics/shaders.ts) groups raw WGSL imports by module. [compileShader](../../src/gpu/device.ts) joins the fragments in order and maps compiler errors back to fragment lines. A fragment may depend on another declaration in the same module. Place `requires` and `enable` directives first. The browser also validates the selected entry point, pipeline constants and resources when it builds the pipeline.

| Directory in [wgsl](../../src/gpu/wgsl/) | Contents                                                                                                      |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `geodesics/`                             | Metric, atlas, separated and Hamiltonian evolution, radial constraint, boundary location and source exclusion |
| `imaging/`                               | Frame layout, spectra, material, polarization and transfer                                                    |
| `sources/`                               | Lattice, diffuse sky and catalogue footprints                                                                 |
| `passes/`                                | Image, inspection, sky composition, history, coverage, polarimetry, glare and presentation entry points       |

[Optical pipelines](../../src/gpu/optics/pipelines.ts) specialize the same color path for vacuum, Schwarzschild vacuum and plasma, each with and without a jet. [Pipeline constants](https://www.w3.org/TR/WGSL/#override-decls) let the compiler eliminate unused source terms. The single-horizon classification also fixes spin, charge and both roots in the Schwarzschild programs. One further vacuum program carries a two-term clock for both jet settings when the horizons are close ($0<d\le1/16$ in f32) or the geometry is extremal Kerr. Only extremal Kerr rays can enter the [throat chart](../numerics/geodesics.md#extremal-kerr-throat) or use the [high-order step](../numerics/geodesics.md#long-polar-transits). All variants share the radial projection, event ordering and work budget.

The scalar map and inspection programs read the geometry and source switches from the frame. Frequency and inspection compare local emissivities. Crossing and domain maps need only extinction to locate an opaque endpoint. The [capture program](../numerics/geodesics.md#vacuum-capture-mask) advances only the separated radial state. All ten path programs share one explicit layout and borrow the target's bind group. Inspection leaves image textures unchanged. [Optics](../../src/gpu/optics/engine.ts) replaces the target and its groups together on resize.

The three catalogue indexing programs and the two stellar composition programs each use a separate [automatic layout](https://www.w3.org/TR/webgpu/#default-pipeline-layout). Only the composition groups depend on the target views.

## Parallel execution and memory

The path pass uses $8\times8$ workgroups. Each invocation owns one ray and its adaptive state. A batch of $b^2$ rays per pixel places ray $j$ at texel $b(x,y)+(j\bmod b,\lfloor j/b\rfloor)$, with $b\in\{1,2,4\}$. Adjacent invocations can then follow similar paths through the material. Each offset still launches a direct ray.

Each invocation owns one texel in the [Stokes array](../../src/gpu/wgsl/imaging/frame.wgsl). Without sky composition the path pass sees three layers and writes I, Q and U in order. With sky composition it sees four layers and writes foreground I into layer 3. The [celestial pass](../../src/gpu/wgsl/passes/stars.wgsl) reads layer 3 through a sampled view and writes through a separate view of layers 0–2. Those [subresources](https://www.w3.org/TR/webgpu/#programming-model-resource-usages) are disjoint. Unpolarized light changes only I. A failed spectrum clears all three components.

Stellar differences use stride $b$ on the completed arrival, transmission and domain textures. This selects the same offset in each neighboring pixel. The [accumulator](../../src/gpu/wgsl/passes/accumulate.wgsl) visits the $b^2$ samples in sequence. For updates after the first batch the host [copies](https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copytexturetotexture) just the previous core to a sampled texture. Each invocation reads the prior mean in local coordinates and writes its new value in global detector coordinates.

[Coverage](../../src/gpu/wgsl/passes/coverage.wgsl) reduces $16\times16$ groups. Only missing or extended samples need atomic updates. All invocations including edge lanes reach the barrier before the first lane writes the group totals. [Workgroup storage starts at zero](https://www.w3.org/TR/WGSL/#var-decls). No pass depends on subgroup support, width or lane ordering.

### Wide stellar footprints

The [host index](../../src/physics/stars.ts) contains $N-1$ branches, $N$ leaves in Morton order and one enclosing box per 64 leaves. The first box lies at the absolute root escape, $2N-1$. A dark leaf represents an empty sky.

For the [Schwarzschild lens](../numerics/stellar-lens.md), [three dispatches](../../src/gpu/wgsl/passes/projection.wgsl) index projected images in full-detector coordinates.

1. Project up to four records per star. An atomic increment counts images in each cell and returns the local rank. Each star writes only its own scratch range.
2. Each occupied cell reserves its contiguous output range by adding the cell count to a shared counter.
3. Scatter complete records by cell offset and local rank. Replace the rank with the original image index.

Cells span three detector pixels and wrap every 256 cells per axis. A lookup tests the surrounding $3\times3$ cells and one shared list of polar arcs and larger images. Wrapped cells can add candidates. The final distance test uses unwrapped detector coordinates. The [catalogue owner](../../src/gpu/optics/catalogue.ts) clears the header before rebuilding the grid.

The [celestial shader](../../src/gpu/wgsl/passes/stars.wgsl) can share a pixel across 64 workers. A projected lookup qualifies with more than 2048 candidates. A local footprint qualifies when the absolute determinant of its increments exceeds $1/128$. These thresholds only select a schedule.

The first dispatch reserves up to 65,535 jobs. A failed reservation restores the counter and finishes the pixel inline. The second dispatch reads the final count from [indirect arguments](https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-dispatchworkgroupsindirect). Each dispatch has a separate [usage scope](https://www.w3.org/TR/webgpu/#programming-model-resource-usages), so the argument buffer can change from storage to indirect input in the same pass.

- Projected jobs distribute the concatenated [cell records](../../src/gpu/wgsl/sources/spots.wgsl) across workers at stride 64.
- Local jobs test the group boxes with the same bounds as a single tree lookup. For $B$ boxes, store results in $W=\lceil B/32\rceil$ words. Bit $i$ of word $j$ represents box $j+Wi$, so adjacent workers read consecutive boxes. Each word has one writer. A barrier makes the mask visible before traversal. Workers read each surviving group in parallel, omitting unused lanes in the final group.

After a barrier, worker zero combines the [partial sums and their residuals](../numerics/sky.md#summing-stellar-light) in worker order and updates the texel once. A failed spectral lookup in any partition invalidates the sample. Parallel summation and the order of atomic reservations can change low bits.

### Host-visible layouts

The [host](../../src/gpu/optics/frame.ts) writes the [optical uniform](../../src/gpu/wgsl/imaging/frame.wgsl) in 688 four-byte lanes (2752 bytes). Lane numbers start at zero. Matrices are column-major.

| Lanes   | Contents                                                                                                                            |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 0–7     | Spin, charge, emitting edge, outer radius, observer direction and chart sign                                                        |
| 8–35    | Observer tetrad and three camera axes                                                                                               |
| 36–43   | Disk cohort duration, temperature, structure, sky scale, integer block identity and discriminant residual                           |
| 44–51   | Batch side, jet cone cosine, $\tan(\mathrm{FOV}_y/2)$, view selector, tolerance, attempt budget, shutter flag and live pixel width  |
| 52–71   | Jet geometry and spectrum, plasma profile, heating and disk material                                                                |
| 72–91   | Horizons, detector size and tile origin (76–79), observer position and angular basis                                                |
| 92–227  | 17 eight-lane launch records                                                                                                        |
| 228–275 | Launch matrix (228–243) and up to 16 pairs of sample offsets (244–275)                                                              |
| 276–295 | [Stellar lens](../../src/physics/stellar-lens.ts) parameters and projection matrix (280–295). Zero in lane 276 disables projection. |
| 296–679 | 32 winding cubics (296–423) and 64 direct cubics (424–679)                                                                          |
| 680–687 | Split disk and jet rates, surface law, circular inner radius, drift scale and inflow fraction                                       |

The host computes the Cartesian basis and position in binary64 before upload. Rounding angles first can move an event across the equator. A polar cosine alone loses the meridian near a pole. The [spherical star kernel](../numerics/sky.md#einstein-rings) uses lanes 27, 31 and 35 to recover the rounding residuals of the direction in lanes 4–6.

Each launch record holds [source phases](../numerics/image-formation.md#source-clocks), [detector dispersion](../physics/plasma.md#propagation-throughout-playback), heating phase and epoch. Slot zero holds the shutter midpoint. A nonzero flag in lane 50 selects slots 1–16 in sample order. Inspection uses slot zero and replaces the first offset pair with the selected coordinate in image heights. Lane 51 gives the tangent-plane pixel width for live filtering and stays zero during accumulation.

| Other buffers                                                | Layout                                                                                                                                                  |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Catalogue node](../../src/physics/stars.ts)                 | 32 bytes. Branches store bounds and indices. Leaves store direction, negated escape index, spectral coefficient, temperature and direction residuals.   |
| [Projected image](../../src/gpu/wgsl/passes/projection.wgsl) | 24 bytes. Center, RGB and one u32 whose high bits mark polar, global, extended and unsupported images.                                                  |
| [Stellar job](../../src/gpu/wgsl/passes/stars.wgsl)          | 144 bytes. A 112-byte beam, texel coordinates, frequency ratio, gain and aligned diffuse RGB. Only the first of three indirect dispatch counts changes. |
| [Inspection](../../src/gpu/optics/inspection.ts)             | 48-byte header, 32 radius and angle pairs (256 bytes), then up to 2049 states of 64 bytes each.                                                         |
| Thermal and atmosphere tables                                | One `vec4f` per entry. Disk and jet buffers use scalar stride.                                                                                          |
| Disk profile                                                 | 512 temperatures followed, for plunge, by 512 rows of time and azimuth offsets for both stationary sides.                                               |
| Visible jet                                                  | 256 RGB triples for each of two electron moments.                                                                                                       |
| [History](../../src/gpu/wgsl/passes/accumulate.wgsl)         | One `rgba32float` array. The alpha lanes of I, Q and U hold coverage, extended count and missing count respectively.                                    |

The projection scratch range at binding 25 shares storage with the job queue at binding 22. The last scatter completes before the first job write. The cell grid at binding 24 keeps its own copy of each record. Its header contains 65,537 counts, 65,537 offsets, a reservation counter and four padding bytes. Bind the exact range for each use because `arrayLength` derives from the binding size.

In the inspection header, the last four lanes give the two parts of $4E^2-K$, $P(1)$ and the chart shift $\sigma$. A positive first radius identifies a complete projected arc. Each point carries a radial coordinate, direction, signed chart tag, block, Killing data, polar momentum and time. Absolute tags 5 and 6 mark a throat leg and its clipped turn. The last three values store delay, radial residual and a clock correction that restores null time in the [inner patch](../numerics/geodesics.md#turns-at-the-inner-horizon).

Follow the [alignment and size](https://www.w3.org/TR/WGSL/#alignment-and-size) and [address space](https://www.w3.org/TR/WGSL/#address-space-layout-constraints) rules. A `vec3f` has size 12 and alignment 16. An adjacent f32 can occupy the fourth lane. Dynamic buffer offset alignment applies separately. Private orbit structs have no host layout contract.

## Arithmetic and features

[requestDevice](../../src/gpu/device.ts) uses core WebGPU with default limits and no optional features. The path pass uses the [four storage texture bindings](https://www.w3.org/TR/webgpu/#limits) for Stokes samples (`rgba16float`), source domain (`rgba16sint`), arrival (`rgba32float`) and transmission with winding order (`rg32float`). The signed domain lanes store endpoint kind, universe index, stationary side and sign of infinity. An initial universe index of zero, at most two horizon transitions per monotone step and budgets of 10,000 observer and 2048 ray steps keep the index within 16 bits. Recheck this bound before changing the budgets or the initial block.

Optical arithmetic remains f32. A [deterministic lattice](../../src/physics/lattice.ts) supplies two 64³ fields for density and temperature. The sky uses the red channel alone. [Upload](../../src/gpu/sources/structure.ts) both once in a filterable [`rg8unorm` texture](https://www.w3.org/TR/webgpu/#plain-color-formats). Material sampling and celestial mipmaps use hardware filtering. Sky synthesis interpolates eight texels explicitly to limit rounding amplified by dust extinction. Glare uses explicit f32 loads and interpolation without `float32-filterable`. [Per-sample exponents](../physics/transport.md#storage-and-missing-light) extend the stored sample range without requiring `shader-f16`.

- Branch before a division, square root or normalization with a restricted domain. `select` evaluates both value arguments.
- Keep [sine and cosine](https://www.w3.org/TR/WGSL/#floating-point-accuracy) within $[-\pi,\pi]$, where WGSL bounds each f32 error by $2^{-11}$. A chart change near a horizon can rotate the ray by millions of turns. [`principal_angle`](../../src/gpu/wgsl/geodesics/shell.wgsl) splits the turn count and $2\pi$ for [range reduction](https://perso.ens-lyon.fr/jean-michel.muller/RangeReductionIEEETC0305.pdf#page=1). The [chart probes](../../tests/gpu/relativity.test.ts) compare selected f32 angles up to $10^8$ rad against binary64 sine and cosine, allowing less than $5\times10^{-4}$ absolute error per component. The check cannot recover phase lost when computing the angle.
- Use bit operations to inspect raw exponents. `frexp` results can be indeterminate for subnormal and nonfinite arguments.
- WGSL [`fma`](https://www.w3.org/TR/WGSL/#fma-builtin) can round twice. Check cancellation, interval enclosures and any changes to evaluation order on real hardware.
- A cubic `smoothstep` would lose the lattice's second-derivative continuity. Preserve the quintic fade.

## Formatting

Oxfmt and Oxlint do not validate WGSL. Keep expressions and branch domains legible in the raw source. Compile the assembled modules and run the affected [GPU checks](../validation/methods.md#checks-by-change-type). Use the shared helpers and quantized inputs when writing a probe.
