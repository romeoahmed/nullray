# Architecture and runtime contracts

The main thread owns the editable view. A dedicated worker owns the source clock, device and renderer. The two exchange validated records and completed measurements. [Development](development.md) describes the toolchain and browser requirements.

## Repository map

| Directory                                 | Responsibility                                                                           |
| ----------------------------------------- | ---------------------------------------------------------------------------------------- |
| [scene](../../src/scene/)                 | Input validation, coupled scene construction, camera, actions, presets and serialization |
| [physics](../../src/physics/)             | Pure geometry, motion, transport, spectra and catalogue calculations                     |
| [data](../../src/data/)                   | CIE, Milne and HYG inputs with [provenance](../../NOTICE.md)                             |
| [gpu/optics](../../src/gpu/optics/)       | Frame packing, pipelines, optical resources and ray inspection                           |
| [gpu/imaging](../../src/gpu/imaging/)     | Change detection, sampling, tiling, accumulation, detector, glare and presentation       |
| [gpu/sources](../../src/gpu/sources/)     | Catalogue upload, structure field and sky generation                                     |
| [gpu/wgsl](../../src/gpu/wgsl/)           | [Shaders and layouts](shaders.md)                                                        |
| [runtime](../../src/runtime/)             | Client, protocol, worker lifetime and scheduling                                         |
| [ui](../../src/ui/)                       | Native controls, navigation, inspection, local storage and downloads                     |
| [tests/reference](../../tests/reference/) | Independent calculations used only by tests                                              |
| [benchmarks](../../benchmarks/)           | GPU optics and complete observation sequences                                            |

## Scene construction and reuse

[createScene](../../src/scene/scene.ts) accepts or rejects coupled physical inputs atomically. [Preparation](../../src/scene/preparation.ts) resolves the observer endpoint, tetrad, block, chart-time offset and disk profile. Quantize geometry and source boundaries before using them to make optical decisions. The user keeps the last accepted view after an invalid edit.

[KerrMetric](../../src/physics/geometry.ts) pairs the quantized spin and charge with one horizon classification. Local geometry, the geodesic, the disk quadrature and the optical uniforms all use that record. Changing spin or charge rebuilds it. Replay stores only the inputs. Normalizing an azimuth already in $[0,2\pi)$ leaves it unchanged, so a replay preserves the launch coordinates exactly.

Camera-only changes reuse the free-fall endpoint. The prepared scene also retains the four-velocity in the launch chart for switching to coordinate velocity.

The dimensionless [disk profile](../../src/physics/disk.ts) depends on geometry, the circular annulus and the emitting edge. A plunging surface adds ingoing time and azimuth offsets from the ISCO. Only the steady model derives its peak temperature from mass and accretion rate. Jet and plasma controls prepare coefficients once. These records have no GPU handles, persistence or clocks. Treat their typed arrays as borrowed data even though JavaScript permits writes through a readonly property.

[Session](../../src/scene/session.ts) adds playback and resolution to a saved view. [Presentation](../../src/scene/presentation.ts) explicitly selects detector and display fields. Passing a wider view in its place would also clone the prepared scene.

## Worker protocol and lifetime

The [client](../../src/runtime/client.ts) assigns increasing revisions and coalesces updates on animation frames. An explicit epoch restore survives a later edit in the same batch. The first update includes the prepared scene and source appearance. Later updates resend each record only when its identity changes. Structured cloning leaves the main thread's buffers intact. [renderIntent](../../src/runtime/worker/intent.ts) merges the update into a complete snapshot.

The [worker](../../src/runtime/worker/main.ts) has one pending operation at a time. New intent can replace the next frame while a submission is in flight. Check renderer identity and the current intent again after each asynchronous boundary. Selection numbers also distinguish repeated inspections at a single revision. Export waits if an inspection still borrows the completed photograph.

The worker requests [asynchronous compilation](https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync) for the selected view and the preset programs, including five [color paths](shaders.md#module-assembly) and the capture mask. Once the selected path is ready, it starts the remaining variants. Switching views can start another program during startup. Compilation uses no frame resources and stays outside the Auto timer. The first inspection or an early mode switch can still wait for its program.

Each program keeps its compilation result for the device lifetime. A failed prefetch reports the error on use. Direct optics tests and the [optics benchmark](../../benchmarks/optics.bench.ts) compile all variants before encoding. The [observation benchmark](../../benchmarks/observation.bench.ts) follows the worker’s progressive startup.

| Event                               | Ownership rule                                                                                            |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Mount                               | [mountApp](../../src/ui/app.ts) supplies a fresh canvas. Its transfer to the worker is permanent.         |
| Initialization or retry             | A retry waits for the previous attempt to release the canvas.                                             |
| Device loss or uncaptured GPU error | Enter the failed state. Retry restores the last observed epoch and creates a renderer on the same canvas. |
| Worker crash                        | Save the last observed epoch. Retry reloads the view with a fresh worker and canvas.                      |
| Dispose                             | Cancel callbacks and subscriptions, release dependent resources, then destroy the device.                 |

Unconfirmed comparisons revert to the original view on failure or remount. Device monitoring starts before the [catalogue download](../../src/gpu/sources/sky.ts). Failure or disposal cancels an unfinished download. If GPU initialization finishes after cancellation, the worker disposes the superseded renderer.

The worker skips animation ticks for reference views and for scenes without evolving sources. Frequency, crossing and domain maps ignore an opaque disk's changing brightness. Jet emission can change the dominant frequency source. Disk extinction and plasma heating can also change the ray endpoint.

Playback advances by ten geometric time units per wall-clock second, capping each tick at 0.25 seconds. Pausing, hiding the page, collapsing the canvas to zero size or restoring an epoch resets the clock baseline. Mass calibration and observer proper time are independent of this animation clock.

## Resolution and scheduling

Resize observation supplies device-pixel dimensions. Native is the default. Fixed scales of 1, 0.75, 0.5 and 0.25 multiply both axes with integer flooring and a one-pixel minimum. The [detector plan](../../src/gpu/imaging/plan.ts) limits the raster uniformly to the device's maximum texture dimension. Timing never changes a fixed scale.

Only animated playback adapts in Auto. For native dimensions $W,H$ and budget $B$,

$$
s_{\rm auto}=\min\left(1,\sqrt{\frac{B}{\max(1,WH)}}\right).
$$

The [controller](../../src/runtime/worker/resolution.ts) starts with a budget of $640\times360$ pixels. It averages the time from render start to queue completion over eight eligible submissions. The budget stays fixed when the mean $t$ is between 24 and 42 ms inclusive. Otherwise, for $P$ rendered pixels,

$$
B_{\rm next}=\operatorname{clamp}\left(
P\operatorname{clamp}(33/t,0.75,1.25),\ 160\times90,\ 1920\times1080\right).
$$

Invalid timing leaves the budget unchanged. Superseded draws can contribute their cost while the raster, visibility and Auto playback mode agree. Changing these conditions discards a partial timing window.

The client schedules a playback tick only after a completed frame. It shares a single animation callback with input so an edit can replace a tick. Static scenes need no ticks. Paused views settle at their chosen fixed scale or native in Auto. Photographs always request native dimensions. Hidden or zero-size surfaces suspend work.

## Rendering pipeline

[Renderer](../../src/gpu/renderer.ts) delegates to an optical pass, optional celestial composition, [Stokes accumulation](../../src/gpu/imaging/accumulation.ts), optional polarimetry, optional glare and display. The earliest affected stage determines the work.

| Change                                                                                 | Work                                                                |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Scene, appearance, epoch, effective shutter, raster, sampling sequence or optical view | Restart ray sampling                                                |
| Unfinished sequence at the same inputs                                                 | Trace the next tile and accumulate its core                         |
| Analyzer, polarization fraction or angle                                               | Measure the stored Stokes images when the optical view is unchanged |
| Exposure, white balance, glare mixture or display mode                                 | Present the current measurement. Build glare when first enabled.    |
| No effective change to a completed frame                                               | Skip submission                                                     |

Live frames use one direct ray per detector pixel and one submission per frame. A [material filter](../numerics/image-formation.md#filtering-the-disk) estimates the unsampled extent of a live pixel. Direct accumulated samples omit this approximation. Above $1024^2$ pixels the [live raster](../../src/gpu/optics/live.ts) reuses one tile of optical storage. The encoder copies a new origin into the frame uniform before each tile dispatch and copies only the finished I/Q/U core into the live raster. Every tile shares the same epoch, projection and stellar index. A queue write inside the loop would replace all origins before the dispatches run.

Accumulated images advance [one tile](../numerics/image-formation.md#sampling-and-missing-weight) per submission. Each traces at most $1024^2$ core rays plus a halo. The canvas keeps the last complete batch until all cores are ready. Revision-tagged progress counts completed core rays. Only the completed photograph can authorize export.

The optical workspace costs 64 bytes per ray. A tiled live raster costs another 24 bytes per detector pixel. During accumulation the [history](../../src/gpu/imaging/accumulation.ts) uses 48 bytes per detector pixel, about 380 MiB at 3840 × 2160, plus a copy of one tile of previous values. The three layers share one [validity convention](../physics/transport.md#storage-and-missing-light). Analyzer output, glare, presentation and driver allocations add to these figures.

[Optics](../../src/gpu/optics/engine.ts) owns source resources for the lifetime of the device. Sky generation and subsequent reads use the same queue, so they need no CPU wait between submissions. The renderer uploads disk temperatures and any plunge offsets when the geometry, circular annulus or emitting edge changes. Each jet table is generated on first use and retained by band. Changing the density or field updates the frame coefficients.

A [Schwarzschild lens table](../numerics/stellar-lens.md) depends only on the quantized observer radius. The [GPU catalogue](../../src/gpu/optics/catalogue.ts) keeps the tree for local queries and builds a detector grid when projection applies. Changing the event, homogeneous projection or full raster refreshes the grid. The epoch, exposure, tile position and sample pattern leave it intact. Turning the camera changes the projection but preserves the worldline and lens table.

## Persistence, export and inspection

[View records](../../src/scene/view-codec.ts) store the editable scene, camera, source and detector settings, display choices and shutter midpoint. They omit derived data, histories, playback and resolution. Restoring a view pauses at its saved epoch. The [camera](../../src/scene/camera.ts) keeps orthonormal forward and up vectors in binary64 and recomputes its right axis on load. Stable field order lets the view picker compare URL fragments directly. Fragments are limited to 4096 characters.

Schema 1 requires a disk model and shutter width. Only a steady disk carries an accretion rate. Earlier prototypes lack these fields. The [browser adapter](../../src/ui/bookmarks.ts) uses a new key, `nullray.bookmarks.v1`, and leaves earlier collections untouched. The [library](../../src/scene/bookmarks.ts) accepts up to 100 unique names of 1–80 characters and rejects a malformed collection as a unit.

A completed [photograph](../../src/ui/photograph.ts) offers two downloads with one base name. The [PNG](../../src/gpu/imaging/presentation.ts) uses a separate SDR Display P3 canvas and `convertToBlob`. It contains 8-bit display pixels. JSON records the view, epoch, detector, sequence, coverage and output description. Opening it restores only the validated view. Old coverage cannot certify the new rendering.

[Inspection](../../src/gpu/optics/inspection.ts) follows one unjittered detector direction at the shutter midpoint. It returns sampled coordinates, [geometric outcomes](../numerics/geodesics.md#result-semantics), crossing count, transmission and a frequency reading when defined. The [path diagram](../../src/ui/topology.ts) compresses signed radius to show both infinities. Its lines do not measure proper distance.
