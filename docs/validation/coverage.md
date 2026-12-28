# Implementation and coverage

Nullray traces light through a fixed Kerr–Newman geometry. An endpoint tells you where the ray stopped. Material along the way can contribute light before that point. The [inspector](../design/experience.md#inspect-a-direction) reports these separately.

A photograph counts missing and extended-range samples. Zero missing weight means every scheduled sample returned a result. It says nothing about unsampled features, trajectory error or how well the matter model describes a real system.

## Geometry and motion

### Horizons and source identity

The [horizon classification](../physics/spacetime.md#horizons-stationary-limits-and-singularities) applies to the uploaded f32 parameters. [Exact dyadic comparisons](../../tests/cpu/relativity.test.ts) include spin 1 and charge $2^{-27}$. The pair $(0.6,0.8)$ rounds to a horizonless geometry. [GPU trajectories](../../tests/gpu/relativity.test.ts) retain that exterior through negative radius. Entered decimal values and the uploaded geometry can differ.

[Chart changes](../numerics/geodesics.md) preserve the current block. A horizon crossing can change it. The following checks distinguish these events.

- [Principal rays and free fall](../../tests/cpu/relativity.test.ts) cross horizons. [Axial jet transfer](../../tests/gpu/relativity.test.ts) covers entry into the exterior and the source in one step.
- [GPU trajectories](../../tests/gpu/barriers.test.ts) cover two zero-energy bifurcations, both signs of radius in the [barrier proof](../numerics/geodesics.md#source-exclusion-and-analytic-endpoints), the final Schwarzschild arc and [charged spherical turns](../numerics/geodesics.md#spherical-singularity-and-turning-points) in vacuum and plasma.
- [Equatorial returns](../../tests/gpu/critical.test.ts) probe both signs of $P(r_-)$ at $a=0.5$, $q=0.75$. The turn lies about $1.1\times10^{-9}M$ below the inner horizon. With $a=0.96$ and $q=0.28$ rounded to f32, the horizons are distinct and the returns span more than $20\,000M$. [Independent quadrature](../../tests/reference/lensing.ts) checks radius, longitude and chart time at the turn, then longitude and time at the next infinity.
- [Source visibility](../../tests/gpu/visibility.test.ts) follows five rays through the interior to exterior −1. Two pick up disk light when that exterior is illuminated.

Only selected continuations have analytic checks. General horizon-critical motion, simultaneous events and direct placement on a bifurcation sphere remain open. The [extended geometry](../physics/spacetime.md#analytic-extension-versus-implemented-atlas) cannot predict stable passage through the interior of an astrophysical black hole.

### Observer motion and capture

[Observer frames](../physics/observers.md) transform momenta and carry a gyroscope. [CPU tests](../../tests/cpu/relativity.test.ts) check local normalization, circular precession and an inclined trajectory in charged spacetime against the metric connection. [GPU launches](../../tests/gpu/relativity.test.ts) cover axes, horizons and launches with negative Killing energy. Camera navigation supplies no physical acceleration.

The [vacuum capture guide](../physics/spacetime.md#vacuum-critical-curve) requires a supported exterior. [Spherical limits and double roots](../../tests/cpu/relativity.test.ts), a [magnified limb](../../tests/cpu/scene.test.ts) and [rays straddling the curve](../../tests/gpu/critical.test.ts) cover static, moving and falling observers. The tests include the charged spherical limit, signed Mino intervals and an unresolved exact orbit.

In extremal Kerr, [independent radial and polar quadrature](../../tests/reference/lensing.ts) checks the turn, crossing count, time and final direction from each recorded launch. Equatorial probes cover both sides of the horizon branch, both spin signs, the middle of the arc and both triple-root joins.

Two more equatorial launches straddle a nearby outer double root. On the tested adapter, one ray enters the throat, turns outside the horizon and crosses the equator 271 times in total. The other reaches the next exterior after 533 crossings. [Source clock tests](../../tests/gpu/radiation.test.ts) cover large signed chart delays.

The [throat chart](../numerics/geodesics.md#extremal-kerr-throat) requires a source-free region. Near the triple-root joins, radial error can shift the exit direction even for resolved rays.

The [extremal mask tests](../../tests/gpu/barriers.test.ts) distinguish a critical asymptote from a turn less than a trillionth of a mass unit outside the horizon. They also perturb an exterior double root by $\pm2^{-55}$ in the low Carter term and check capture, escape and the unresolved orbit separately. The [direct sign test](../numerics/geodesics.md#vacuum-capture-mask) classifies the stored launch. It supplies neither a trajectory nor an error bound on the camera projection. Finite offsets cannot establish convergence on the critical curve or throughout an extremal throat.

## Sources and radiation

### Disk and polarized transfer

[Disk flux and temperature](../physics/emission.md#disk-emission) respond to spin, charge, mass and accretion rate. [Source tests](../../tests/cpu/sources.test.ts) compare the zero-torque profile with a closed Kerr solution, check convergence in charged geometries and recover mass scaling. [Shader tests](../../tests/gpu/radiation.test.ts) compare frequency with metric contraction and thermal color with direct spectral integration.

The [returning rays](../../tests/gpu/critical.test.ts) graze disk edges at $14\,M$ in Schwarzschild and $24\,M$ in Kerr–Newman. An [independent calculation](../../tests/reference/lensing.ts) integrates the Boyer–Lindquist Hamiltonian from each recorded launch and locates the equator after the radial turn. The tests compare radius, ingoing time and frequency ratio. Moving the edges inward by $0.00015\,M$ and $0.001\,M$ respectively exposes the sky.

Three [foreground rays](../../tests/gpu/visibility.test.ts) cross the disk and reach infinity. With the sky dark, they must retain disk light and partial transmission through the empty tail.

For the [plunging surface](../physics/emission.md#plunging-surface), [local probes](../../tests/gpu/radiation.test.ts) compare velocity and frequency with Boyer–Lindquist contractions in both null charts and on both stationary sides. They include the f32 radius just inside the ISCO and a distant orbit at $10^{10}\,M$. A [traced ray](../../tests/gpu/lensing.test.ts) passes through the gap in a circular disk and hits the plunging surface at $5\,M$ in Schwarzschild spacetime. The [streamline check](../../tests/cpu/sources.test.ts) compares the Schwarzschild azimuth at $2.2\,M$ with a separate integral. It also checks that opposite flows cancel in Boyer–Lindquist time and longitude. The inner stress, adiabatic temperature and optical thickness are assumptions. None of the disks evolves a fluid or follows returning radiation.

For [Light echo](../design/experience.md#follow-a-light-echo), [independent Schwarzschild integrals](../../tests/reference/lensing.ts) predict the angle and arrival time of four images of one event. The [GPU check](../../tests/gpu/lensing.test.ts) samples those directions, verifies the crossing order and compares the emission time, radius and pulse contrast. These point samples give no accuracy guarantee for flux integrated over a subpixel arc.

The [visible jet](../physics/emission.md#synchrotron-spectrum) uses a local cooling break. [Spectral checks](../../tests/gpu/radiation.test.ts) compare the two-moment lookup with direct electron and wavelength integrals. The model prescribes the particle distribution and field. It omits the history of electron losses.

[Camera screens](../physics/transport.md) share a polarization basis. [Connection transport](../../tests/cpu/relativity.test.ts) checks vacuum polarization. [GPU transfer](../../tests/gpu/transfer.test.ts) covers slab composition, faint transmission, the location of peak emission, a structured column over a cohort cycle, near-equatorial incidence, principal rays and the unpolarized axial limit. Two nearly tangent rays start one ulp outside the outer edge and pass on opposite sides of it. A [five-ulp step](../../tests/gpu/heating.test.ts) checks event order in both flows. General degeneracies can remain unresolved. The model includes only linear polarization in vacuum. It omits Faraday rotation, circular polarization and multiple scattering between sources.

### Plasma

[Refraction](../physics/plasma.md) and the emission law use one frequency in a prescribed, unmagnetized medium.

- [Scene validation](../../tests/cpu/scene.test.ts) checks propagation throughout the heating cycle. [Detector and heating tests](../../tests/gpu/heating.test.ts) cover near-cutoff launch momenta, nearby disk edges, periodic replay and the first exit from the annulus. The tests compare radial force and torque with finite differences in both charts. The event guard flags two crossings hidden between equal endpoints. Two transits and a ray that turns near $10.89\,M$ are compared with the [independent reference](../../tests/reference/heated.ts).
- [Independent trajectories](../../tests/gpu/relativity.test.ts) and [a separable circular orbit](../../tests/gpu/critical.test.ts) check bending and tangential launch. [Material tests](../../tests/gpu/transfer.test.ts) cover a turn inside a column and a grazing surface hit. [Spectral tests](../../tests/gpu/radiation.test.ts) check Razin suppression and a near-comoving ray at $r=1+2^{-13}$ in extremal Kerr. This local test compares the projected momentum with the scalar dispersion law. Reversing the radial velocity together with the chart sign keeps the emitted frequency, rest-frame momentum magnitude and relative disk phase rate unchanged. The test makes no assumption about visibility from a distant camera.

Rays indistinguishable from a critical orbit at optical precision can remain unresolved. Dense, strongly heated annuli can retain rays for thousands of steps. The finite work budget leaves their weight missing. The exit of a long orbit can be sensitive to small integration errors. This mode omits broadband propagation, catalogue stars, polarized transport and jet self-absorption.

### Stellar images

[Local sky maps](../numerics/sky.md) estimate flux near caustics. [Source tests](../../tests/gpu/sources.test.ts) compare tree queries with direct sums, measure the combined flux of 256 companions each too faint to affect the primary alone and integrate both arms of a rotated fold and a narrow oblique fold. [Footprint tests](../../tests/gpu/imaging.test.ts) separate neighboring branches.

[Schwarzschild image tests](../../tests/gpu/lensing.test.ts) compare [projected stars](../numerics/stellar-lens.md) with an [independent bending integral](../../tests/reference/lensing.ts).

- A static observer sees primary rings of radii 5, 5.5 and 9.94 px at selected offsets up to 64 µrad. The detector includes a row in the orbital plane. A catalogue of 4097 coincident stars exercises [cooperative accumulation](../engineering/shaders.md#wide-stellar-footprints).
- The outward image remains separate from the $2\pi$ ring. Aperture sums cover $2\pi$ and $3\pi$ rings and separated arcs, the flux and centroid of two off-axis pairs across the table join and a star near the camera plane that once produced a false streak.
- A moving detector checks image positions, projected areas and frequencies against independent aberration and periapsis quadrature.

A finite sweep range omits fainter images. The [foreground approximation](../numerics/stellar-lens.md#detector-response-at-the-shadow) can shift a centroid near the shadow in **Image**. Subtracting a bright diffuse background after f16 storage can obscure a weak star. Cusps, overlapping branches, small rings and convergence during general camera motion need further measurements.

## Image and application

The [disk filter](../numerics/image-formation.md#filtering-the-disk) approximates unresolved structure. [Material probes](../../tests/gpu/radiation.test.ts) check continuity at renewal, repetition after 256 cohorts and the variance of unresolved detail. They also check the [Schwarzschild shear](../numerics/image-formation.md#sampling-both-cloud-cohorts) at radii from $6$ to $10^{16}\,M$. Fine filaments can still flicker in motion. In optically thick columns, a small quadrature change can move the [stopping point](../numerics/geodesics.md#result-semantics) from infinity to numerical opacity. On an adapter that flushes subnormals, this can happen near optical depth $126\ln 2\simeq87.34$. The foreground survives in either case.

- [Detector tests](../../tests/cpu/sampling.test.ts) check when shutter, analyzer and white balance apply to vacuum and plasma images. [GPU tests](../../tests/gpu/sampling.test.ts) check signed Stokes accumulation, missing weights, separate intensity and polarization exponents after sky addition and analyzer output at 0° and 45°. They compare a finite shutter traced one ray at a time at 64 distinct epochs with interleaved batches across tile seams. They also check analyzer output across the boundaries of a tiled live frame. [Image tests](../../tests/gpu/imaging.test.ts) cover radial glare weights, gamut mapping and highlights. A fixed 64-sample photograph has no general error bound.
- [Scene](../../tests/cpu/scene.test.ts) and [session](../../tests/cpu/session.test.ts) tests cover fixed disk edges, [ISCO tracking](../physics/emission.md#extremal-inner-edges) including the extremal radii $4$ and $9\,M$, camera-only changes and atomic view restoration. Every preset round-trips through its URL. A command model checks accepted and rejected edits against replay.
- [Browser checks](../../tests/browser/app.test.ts) cover draft edits during clock updates, history navigation, shutter replay, coordinate velocity after a chart change, picking, comparison rollback, keyboard focus and narrow layouts.
- [Device](../../tests/gpu/device.test.ts), [worker](../../tests/browser/worker.test.ts) and [preference](../../tests/browser/preferences.test.ts) tests exercise recovery, revisions, zero-size suspension, remounting, local audio and saved views. A completed photograph retains samples after exposure edits and starts over after a shutter change. [Resolution policy](../../tests/cpu/resolution.test.ts) has separate checks. Speed and memory limits depend on the hardware.
- [Production checks](../../tests/visual/acceptance.test.ts) cover both gallery presets at 960 × 600 by default and [3840 × 2160 on request](methods.md#image-and-interface-acceptance). They verify 8-bit Display P3 downloads, thumbnail contrast and color, sample reports and reloaded views. The [Classic disk](../media/classic-disk.json) and [Blue jets](../media/blue-jets.json) records each report 64 samples per pixel with no missing weight at 4K. These SDR checks cannot establish physical HDR brightness, display calibration or smooth animation.

See [validation methods](methods.md) for how to rerun the checks and interpret the comparisons.
