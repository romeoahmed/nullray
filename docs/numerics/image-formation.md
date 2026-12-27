# Image formation

A pixel averages the light arriving over its detector area. The [path pass](../../src/gpu/wgsl/passes/image.wgsl) visits material at retarded emission events. In vacuum the [celestial pass](../../src/gpu/wgsl/passes/stars.wgsl) adds [filtered background light](sky.md). In plasma the path pass samples the diffuse sky directly at mip level zero and omits catalogue stars. [Sampling](#sampling-and-missing-weight) averages the resulting linear Stokes images.

## Path and material sampling

In separated motion the [material march](../../src/gpu/wgsl/imaging/march.wgsl) uses the same interpolant as [event location](geodesics.md#ordered-events), including the quartic correction on vacuum Taylor steps. Clip turns before rejecting empty radial intervals. A single step can cross a horizon and encounter a source. Disk and jet support lie outside the outer horizon, so use the exterior endpoint’s time orientation for every contributing cell in such a step. The three derivative coefficients in the Bernstein basis bound each cubic coordinate rate. Normalizing the direction afterwards limits the interpretation of this bound.

- Take two ordered midpoint cells per material interval. Evaluate the [homogeneous transfer solution](../physics/transport.md#ordered-volume-transfer) in each. Stop sampling an empty tail without discarding light already received. Stagnation or a 4096-interval limit per geometric segment leaves unresolved work.
- In the [heated annulus](../physics/plasma.md#heated-annulus), material scales constrain the Hamiltonian step itself. Halve the two-cell material limit and take one quartic midpoint sample on the part accepted before the first boundary.

All volume samples, surface events and entries into the heated annulus use ordinary null charts. Their radii lie outside the outer horizon when one exists. In the [bifurcation patch](geodesics.md#bifurcation-continuation), $E=aL=0$, so $R=-\Delta(K+f_r)$ excludes the exterior for nonzero photon momentum. The [inner patch](geodesics.md#turns-at-the-inner-horizon) stays below $r=1$. The [throat patch](geodesics.md#extremal-kerr-throat) exits below the sources. The [tangent calculation](../../src/gpu/wgsl/geodesics/atlas.wgsl) therefore needs no patch change at a sample. Retain $r'$, $(\cos\theta)'$, $w'$ and the canonical angular momentum vector in the active chart. Use these to compute the first-order changes in the disk coordinates over a Mino interval. Multiply the width by $\Sigma$ to get the affine length for transfer.

Before stepping through a separated segment, bound the unnormalized direction $u$ by its four Bézier control vectors. Their largest norm $U$ bounds $|u|$ from above. For initial direction $p$, the smallest control projection onto $p$ bounds $U|u|$ from below. These bounds compare $|u_z|/|u|$ with the disk’s maximum thickness and the [jet cone](../physics/emission.md#prescribed-jets) without dividing near a zero. If the jet is excluded, the radial control points can place the whole segment outside the disk as well. Include the unit shift when padding the $r-1$ coordinate for f32 roundoff. For the [vacuum step](geodesics.md#vacuum-taylor-step), pad the cubic radial hull by $|Q_x|/16$. The [march](../../src/gpu/wgsl/imaging/march.wgsl) adds $0.2|Q/h|$ to the radial, time and rotation derivative bounds because $\max_{[0,1]}|(t^2(1-t)^2)'|=1/(3\sqrt 3)$. Uncertain segments keep the ordinary midpoint march.

Approach the [disk envelope](../physics/emission.md#adjustable-temperature-and-thickness) using the slope of $e^2$ near the inner edge, where $e'$ diverges. On the outer side of its maximum, $|e'|\le\sqrt{27/4}$. Inside the disk, estimate the rates of change of radius, height, retarded time and sheared pattern coordinates. Above three local scale heights the radial and angular caps relax gradually. High column depth reduces that relaxation. The vertical and pattern rates remain active.

The [jet step](../../src/gpu/wgsl/imaging/jet.wgsl) accounts for changing width, transverse speed shear and pattern advection. A slow flow can cross many lattice cells in a short radial interval. Both sources use a periodic $64^3$ scalar lattice with hardware interpolation after quintic coordinate warping. These are estimates along a ray. They do not integrate a beam through the material.

### Sampling both cloud cohorts

The two [cohorts](#source-clocks) shear at different rates. Choosing the step from the instantaneous blend also moves the integration grid as the source evolves. Use a bound on the weighted root-mean-square radial phase gradient over the entire cycle.

At fractional age $u$, let $b=u^2(3-2u)$ and take $U=u$ or $u-1$ with weights $1-b$ and $b$. Write $k=3\sqrt{r_{\rm in}/r}/r$ for the winding gradient and $s=D\Omega'(r)$ for the shear over one lifetime. At fixed ingoing longitude and null time the gradient is $-(k+sU)$. With $x=2u-1$,

$$
\begin{aligned}
\mathbb E U &= u-b, & \mathbb E U^2 &= 4u^2(1-u)^2,\\
\mathbb E U^2 + 8(\mathbb E U)^2
 &= \tfrac14(1-x^2)^2(1+2x^2) \le \tfrac14 .
\end{aligned}
$$

Bounding the cross term by $k^2/8+8s^2(\mathbb E U)^2$ gives $\mathbb E[(k+sU)^2]\le 9k^2/8+s^2/4$. Combine the radial and tangential lattice rates in quadrature. Limit each two-cell interval to a quarter of a base lattice spacing at that estimated rate. The filter needs the change in longitude relative to the disk over one cell. Near a rapidly spinning horizon, both longitude and null time can change quickly while the relative phase barely moves. Eliminate the common dragging term from the [angular equations](geodesics.md#pole-free-angular-motion) using $A$ and $B$ from [the emitter frame](../physics/transport.md#projecting-momentum-at-an-emitter). At fixed $\Omega$ and off the axis,

$$
\psi_\epsilon'-\Omega w_\epsilon'
=\frac{\Sigma}{A}\left(\frac{L}{\sin^2\theta}-aE\right)-B\frac{w_\epsilon'}{A}.
$$

For cells in an outgoing chart add $-2B r'/\Delta$ to obtain the ingoing rate. The shear term accounts separately for the radial variation of $\Omega$. On the rotation axis the disk has no azimuthal structure.

This bound controls one part of a local sampling estimate. It provides no bound on the final radiance error, especially near a grazing photosphere.

### Filtering the disk

Averaging density and heating patterns before the exponential and Planck transforms underestimates the contribution of hot clumps. The [disk filter](../../src/gpu/wgsl/imaging/structure.wgsl) estimates the variance it removes, following the general [mean and variance approach to shader filtering](https://arxiv.org/abs/1706.01208). The following approximation applies to this specific disk prescription.

Use the photon tangent to estimate the displacement in each [cohort](#source-clocks) across one transfer cell. Include changes in radius, advected longitude and height relative to the local disk thickness. Measure the span before the coarse vertical warp. In units of each octave's own grid, fade from full gain at 0.75 spacings to zero at three spacings. These empirical widths balance suppression of flicker against loss of resolved detail. Let $g_{ij}$ be that gain for octave $i$ in cohort $j$. Let $b_j$ include the cohort weight, structure strength and axial fade. For independent uniform byte values on $[-1,1]$ interpolated with $p(t)=6t^5-15t^4+10t^3$, the single-octave variance averaged over a lattice cell is

$$
V_0=\frac{257}{765}\left[\int_0^1 ((1-p(t))^2+p(t)^2)\,dt\right]^3
=\frac{257}{765}\left(\frac{181}{231}\right)^3.
$$

Model the omitted fine field $X$ as a centered Gaussian with variance

$$
V=V_0\sum_j b_j^2\sum_{i=0}^5(0.5\cdot0.65^i)^2(1-g_{ij}^2).
$$

The opacity multiplier $\exp(3X)$ has mean $\exp(9V/2)$. Weighting by this multiplier shifts the Gaussian mean to $3V$. Evaluate the spectrum at the two temperatures $T\exp[0.72(3V\pm\sqrt V)]$ with equal weights, where $T$ includes the resolved pattern. Use the mean opacity and the resulting source spectrum in the ordered cell solution. A smooth column or a point on the opaque surface has $V=0$.

The approximation neglects correlations between octaves, cohorts and neighboring cells. The coarse displacement is filtered separately. It cannot recover the detailed location of an unresolved hot knot. [Radial columns](../../tests/reference/disk.ts) compare against [direct lattice samples](../../tests/reference/structure.ts) without the approximation.

## Source clocks

Let $t_0$ be the playback epoch plus the free-fall clock offset. Integrate $w_\epsilon-t_0$ along the ray. At a material point, first convert this relative time to the ingoing chart. Rotate the angular direction into that chart directly. The disk applies its orbital rotation to this vector, keeping a small angular separation intact even when the chart shift spans many turns. The [frame writer](../../src/gpu/optics/frame.ts) supplies each source's launch phase. It reduces the phases in binary64 so a large playback time cannot round away a small propagation step in f32.

- **Disk.** The cohort duration is $D=4\pi/\Omega(r_{\rm in})$. Split $t_0/D$ into a nearest integer and a signed remainder. Add the local time divided by $D$ to the remainder before choosing the two cohorts. Each cohort advances the lattice by 17 texels in height. The coarse warp samples one quarter of the height coordinate, so the full pattern repeats after 256 cohorts.
- **Jet.** The phase advances by one per $4z_0$ in null time at launch height $z_0$. The two [knot fields](../../src/gpu/wgsl/imaging/jet.wgsl) advance along the lattice axis at 1.5 and 5 times that phase. Both axial coordinates repeat after 128 phase units. The first field also rotates with period $2\pi$, so the full pattern does not repeat after 128 units. Reduce the rotation and axial coordinates separately.
- **Heated plasma.** Add the launch phase modulo $2\pi$ to the local [heating phase](../physics/plasma.md#heated-annulus). The same phase enters the detector cutoff, the Hamiltonian and the local radiation law. Keep whole periods of $2\pi/\omega_h$ separate from local null time during a heated transit. Shift the local origin only between accepted steps so the interpolation stays continuous. Restore the elapsed periods for other emitters, inspection and subsequent propagation.

Rays returning through [two close horizons](geodesics.md#turns-at-the-inner-horizon) can accumulate thousands of $M$ in the chart clock. An [extremal throat turn](geodesics.md#extremal-kerr-throat) can add tens of millions of $M$ to the signed null time. The [shader](../../src/gpu/wgsl/imaging/transfer.wgsl) keeps the largest term separate. Multiply it by each clock rate in paired f32 arithmetic, then reduce the disk cohort, the jet angle and the knot phase by their respective periods before adding the local contribution.

This separation removes dependence of the integration tolerance on the time origin. Large physical delays and extremely large input epochs can still lose phase precision.

## Source tables

### Disk profile

The [Page–Thorne quadrature](../../src/physics/disk.ts) uses 512 nodes with $t=i/511$ and $r=r_{\rm in}(r_{\rm out}/r_{\rm in})^{t^2}$. This concentrates samples near the zero-torque edge. Integrate each interval in radius with the four-point Gauss–Lobatto rule. On $[-1,1]$ the nodes are $-1,-1/\sqrt5,1/\sqrt5,1$ and the weights are $(1,5,5,1)/6$. The cumulative integral and peak flux use binary64. The shader interpolates peak-normalized temperature linearly in $t$.

The finite grid estimates the peak. In [steady mode](../physics/emission.md#steady-surface) the same peak scales the dimensional temperature, so it cancels at the nodes up to rounding. [Spectral lookup](../physics/transport.md#spectral-lookup-and-color) then evaluates the redshifted temperature.

### Synchrotron quadrature

For the [isotropic electron distribution](../physics/emission.md#synchrotron-spectrum), normalize the pitch average of the single-electron kernel $F$ to unit area,

$$
R(v)=\frac{27\sqrt3}{16\pi}\int_0^{\pi/2}\sin^2\alpha\,F(v/\sin\alpha)\,d\alpha.
$$

The coefficient follows from $\int_0^\infty F(v)\,dv=8\pi/(9\sqrt3)$ and $\int_0^{\pi/2}\sin^3\alpha\,d\alpha=2/3$. In Gaussian cgs units the unabsorbed vacuum emissivity per steradian is $(8\pi/27)n e^2\nu_B/c$ times a dimensionless shape. For $x=\nu_e/(\tfrac32\nu_B\gamma_{\min}^2)$, change variables to $v=x\gamma_{\min}^2/\gamma^2$. With the [Razin factor](../physics/plasma.md#jet-prescription) $f_R$ set to one in vacuum, the shape in either band is

$$
S(x)=\frac1x\int_0^x f_R R(v/f_R^3)\,dv.
$$

Set $X=\min(\sqrt[3]x,5)$, $Y^2=x\gamma_{\min}^2\chi/(X\varepsilon_e^2)$ and $v=(Xu)^3$. Regularize the pitch kernel by $K(t)=R(t^{3/2})/\sqrt t$. Then

$$
S(x)\simeq \frac{3X^4}{x}\int_0^1u^3 K(X^2u^2+Y^2/u)\,du.
$$

The [binary64 table builder](../../src/physics/synchrotron.ts) evaluates the pitch average via the product of modified Bessel functions. It tabulates $K$ on 2048 intervals with the analytic limit at zero. For $t\ge25$ the exponential tail starts at $\exp(-125)$. Simpson quadrature uses 128 electron intervals. The weighted integrand vanishes at $u=0$.

- Visible light uses $Y=0$. Integrate over the CIE samples, including $|d\nu/d\lambda|$. Store 256 RGB rows over $-10\le\log x\le10$ at a reference frequency of $5\times10^{14}$ Hz. Outside this range, continue the low and high power laws.
- Radio uses a $256^2$ grid on $[0,5]^2$. Interpolate the logarithm of the regularized integral, including the factor 3, and restore $X^4/x$ and the local normalization in the [shader](../../src/gpu/wgsl/imaging/synchrotron.wgsl). This keeps the suppressed tail usable over a wide range of input scales.

## Sampling and missing weight

For a pixel-box integral each scheduled ray has radiance $L_j$ and validity $v_j\in\{0,1\}$. After $N$ completed samples,

$$
\widehat L_N=\frac1N\sum_{j=1}^Nv_jL_j,\qquad
m_N=\frac1N\sum_{j=1}^N(1-v_j).
$$

The denominator includes every scheduled ray. Zero filling underestimates missing nonnegative light. The missing fraction $m_N$ measures weight alone. The [histories](../../src/gpu/wgsl/passes/accumulate.wgsl) use the f32 recurrence $\bar x_N=\bar x_{N-1}+(x_N-\bar x_{N-1})/N$ with a common index and validity for I, Q and U.

| Mode       | [Detector offsets](../../src/gpu/imaging/sampling.ts)                                     | Epoch                                                           |
| ---------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Live       | Pixel center                                                                              | One frame                                                       |
| Settled    | Centers of a $4\times4$ stratification in interleaved quadrant order                      | Frozen for 16 samples                                           |
| Photograph | Halton points 0 through 63 in bases 2 and 3, shifted by their centroid $(63/128,155/324)$ | Frozen for 64 samples at the native raster within device limits |

Both finite sequences integrate affine radiance exactly in exact arithmetic. Neither guarantees a hit on a narrow critical image. Paused polarization maps integrate Stokes values before measuring them. The frequency, crossing, domain and capture maps sample the center.

Settling presents the first four samples individually, then advances four at a time. A photograph advances by four up to sample 16 and by sixteen thereafter. [Batch layout](../engineering/shaders.md#parallel-execution-and-memory) preserves the order of the running mean. Form twice the pixel displacement from the detector center with integer arithmetic, halve it, then add the offset. This keeps a small jitter from rounding against half the full raster size.

Large live images and all accumulated images use [tiles](../../src/gpu/imaging/tiles.ts) with a one-pixel halo. Trace global pixel coordinates at the same offset in every tile. Only the disjoint cores contribute to history. The [coverage reduction](../../src/gpu/wgsl/passes/coverage.wgsl) counts missing and [extended-range](../physics/transport.md#storage-and-missing-light) samples and affected pixels separately. One pixel can appear in both groups.

Changes to the path, sources, epoch, raster, optical output or sampling sequence restart the histories. Analyzer and display edits reuse them. There is no reprojection across moving frames. A [reduced raster](../engineering/architecture.md#resolution-and-scheduling) changes the detector footprint.

## Bloom

The [glare pyramid](../../src/gpu/imaging/bloom.ts) uses normalized downsampling and upsampling on linear f32 light. Octaves receive equal weight with a fractional outer octave for a continuous span $\max(1,\log_2(0.08H))$ at image height $H$. Each upward pass reads the fine detail and the coarser result, then writes a separate blended level. Changing exposure or the glare mixture leaves this filter unchanged.

A constant input stays constant within rounding. Clamped edges and resampling preclude an exact full-image flux guarantee. Glare cannot resolve an aliased arc.

## Where approximation belongs

All scheduled samples trace direct rays. Interpolate smooth spectra and material profiles within their support. Locate ordered events before filtering across pixels. Never average discrete domain labels or hide missing samples behind a successful neighbor.

A reconstruction path would need to reduce end-to-end cost at comparable detector error and coverage. Useful comparisons include [Bruneton's spherical tables](https://arxiv.org/abs/2010.08735), [DNGR's ray bundles](https://arxiv.org/abs/1502.03808), [AART's lensing bands](https://arxiv.org/abs/2211.07469) and [Blacklight's adaptive sampling](https://arxiv.org/abs/2203.15963). Each assumes its own geometry and sources.
