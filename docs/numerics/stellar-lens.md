# Projecting stars in Schwarzschild spacetime

A star can form a thin arc between two adjacent ray centers. Its flux can be large even when neither direction points at the star. For a Schwarzschild observer at radius $R\ge6$ in units of $M$, Nullray solves the inverse problem. Given the source direction, find its images on the detector and integrate their light. This applies to vacuum at the observer event, including a moving detector.

The [direct ray](geodesics.md) determines the foreground, the transmission and any missing weight. Diffuse light uses that ray's endpoint. The detector can also receive light from a star imaged nearby. Other geometries and closer observers use [local stellar footprints](sky.md#locally-linear-stellar-images).

## Directions and areas

Let $\zeta$ be the source angle from the **outward** radial direction at the observer. The two orientations of its orbital plane give the first four positive sweeps from infinity to the detector,

$$
\alpha=\zeta,\quad 2\pi-\zeta,\quad 2\pi+\zeta,\quad 4\pi-\zeta.
$$

Let $\beta$ be the apparent angle from the **inward** direction in the static local frame. Equivalently, the future photon makes angle $\beta$ with the outward radius. A direct ray looking away from the hole has $\alpha=0$ and $\beta=\pi$. The impact parameter is $b=R\sin\beta/\sqrt f$ with $f=1-2/R$.

The [host table](../../src/physics/stellar-lens.ts) encodes $\beta(\alpha)$ and its derivative in two coordinates. Both use cubic Hermite interpolation. The [shader](../../src/gpu/wgsl/sources/deflection.wgsl) differentiates the same polynomial that locates the image. The two stretches per unit source angle are

$$
s_r=-\frac{d\beta}{d\alpha},\qquad
s_t=\frac{\sin\beta}{\sin\zeta}.
$$

These correspond to [radial and tangential angular distances](https://arxiv.org/pdf/gr-qc/0307072#page=5). On the direct outward axis both approach $\sqrt f$. An aligned ring needs a separate integral.

[The frame transform](../../src/gpu/optics/frame.ts) takes a photon with Killing energy one from the static frame to the actual camera. For homogeneous screen coordinates $(X,Y,Z)$, differentiate $(X/Z,Y/Z)$ along both stretched directions. The resulting columns $A_r,A_t$ have units of pixels per source radian. Their absolute determinant converts integrated angular flux to an integral over detector pixels. The measured frequency supplies the [spectral shift](../physics/transport.md#vacuum-spectral-transfer) separately.

Test visibility against the detector edges **before** dividing by depth. For example, the right edge at $x=W$ has residual $X-WZ$. Expand $W$ by the detector response, then bound the residual's change across the source with its two directional derivatives. Near $Z=0$ a linearized width in pixels can otherwise grow faster than the distance of the star from the frame.

## Direct and turning rays

Below $\alpha_j=5\pi/4$ the solution passes through tangential launch. The [orbital equation](https://arxiv.org/pdf/2010.08735#page=3) is regular there even though the impact parameter has a stationary point. With $t$ the fraction of the angular sweep, $\lambda=\alpha/b$ and $v=1/(\lambda r)$, integrate from infinity,

$$
v''=\alpha^2 v(3\lambda v-1),\qquad v(0)=0,\qquad v'(0)=1.
$$

Split off $\sin(\alpha t)/\alpha$ and integrate the remaining term divided by $\lambda$. This retains the small bending of nearly straight rays. Six degree-14 Taylor steps advance the orbit and its variation $D=\partial_\lambda v$. Newton iteration solves $\lambda v(1)=1/R$. The arrival direction and slope follow from the endpoint,

$$
\cos\beta=-v'(1),\qquad
\sin\beta=\frac{\sqrt f\,\alpha}{R\lambda},\qquad
s_r=\frac{\sqrt f}{R\lambda\,[v(1)+\lambda D(1)]}.
$$

At large $R$ the primary ring narrows in source angle. Use the positive root $y$ of the weak-field scale equation $y^2+(\alpha-\pi)y=4/R$ to distribute knots. With $y_0=y(0)$, sample 64 equal intervals in

$$
x=\alpha+\alpha_j\frac{\log(y_0/y)}{\log(y_0/y(\alpha_j))}.
$$

Tabulate $\alpha\tan(\beta/2)/y$. At $\alpha=0$ the numerator tends to $2/\sqrt f$. The scale equation places samples only. Each knot uses the curved orbit. Supply $\alpha-\pi$ independently so a small source offset survives rounding of $\alpha$.

## Higher sweeps

Above the join, the impact parameter approaches $\sqrt{27}$ exponentially. Write $r_p=3+d$ for the periapsis. For each leg to $r_e\in\{R,\infty\}$ substitute $z=r_p/r=1-t^2$. Its contribution to the sweep is

$$
\int_0^{\sqrt{1-r_p/r_e}}
\frac{2\,dt}{\sqrt{1+z-2(1+z+z^2)/r_p}}.
$$

Integrate both legs and the derivative with a 16-point [Gauss–Legendre rule](https://dlmf.nist.gov/3.5), including the moving upper limit at $R$. Solve for $\log d$ by Newton iteration. The double zero of $b^2/27-1$ gives a stable result even very close to the photon orbit,

$$
w=\log\frac b{\sqrt{27}}
=\frac12\log\left(1+\frac{d^2(9+d)}{27(1+d)}\right).
$$

The leading [strong-deflection term](https://arxiv.org/pdf/gr-qc/0611086#page=14) sets the scale. Remove the leg from $R$ to infinity at critical impact to account for the [finite observer distance](https://arxiv.org/abs/0705.0246),

$$
\begin{aligned}
L_R &= 2\left(\operatorname{atanh}\sqrt{\frac{1+6/R}{3}}
       -\operatorname{atanh}\frac1{\sqrt3}\right),\\
q &= 216(7-4\sqrt3)\exp(-L_R-\alpha).
\end{aligned}
$$

Interpolate $w/q$ over 32 equal intervals in $u=\exp((\alpha_j-\alpha)/2)$. The limiting value and slope at $u=0$ are one and zero. Recover $\sin\beta=\sqrt{27f}\exp(w)/R$. Carrying $dw/d\alpha$ separately preserves image area when the two impact parameters have rounded to the same f32.

## From spots to arcs

[Projection](../../src/gpu/wgsl/passes/projection.wgsl) uses intrinsic Gaussian width $\sigma=10^{-6}$ rad and detector variance $p=(0.65\ \mathrm{px})^2$. A [resolved image](../../src/gpu/wgsl/sources/spots.wgsl) has covariance

$$
C=pI+\sigma^2(A_r A_r^T+A_t A_t^T).
$$

If the root sum of squared projected widths is at most 0.02 px, use $pI$ with the same integrated flux. Otherwise use the full ellipse. Both responses truncate at four standard deviations.

For $\sin\zeta<1/1024$ the two sides of a ring can merge. [The arc integral](../../src/gpu/wgsl/sources/arcs.wgsl) treats plane angle $\phi$ as an integration variable. For each plane, project the star's angular displacement into longitudinal and transverse components. The longitudinal component selects the sweep on the appropriate side of the ring. Its width broadens the detector covariance to $pI+\sigma^2 A_r A_r^T$. The transverse component supplies a Gaussian weight. The area factor is now

$$
\left|\det\left(A_r,\frac{\partial \boldsymbol x}{\partial\phi}\right)\right|
$$

with $\boldsymbol x$ the detector position. This expression remains finite at exact alignment. A local quadratic approximation to the exponent selects a center and width for three-point [Gauss–Hermite quadrature](https://dlmf.nist.gov/3.5). Reproject every node, including its frequency and area. Near the far pole use the rings at $\pi$ and $3\pi$. Near the outward pole keep the direct spot and integrate both sides of the $2\pi$ and $4\pi$ rings. Completing the last pair includes a small contribution just beyond the ordinary four-sweep range.

## Detector response at the shadow

In **Vacuum sky**, the [detector response](https://lenstronomy.readthedocs.io/en/latest/lenstronomy.ImSim.html) can spread light from a star just outside the shadow onto the dark side of the boundary. The central ray keeps its geometric endpoint. Unresolved samples contribute zero light and count toward [missing weight](image-formation.md#sampling-and-missing-weight). **Capture mask** omits catalogue light.

In **Image** the foreground can absorb light. The renderer uses the transmission along each receiving ray. At the shadow, estimate the remaining detector response over a $7\times7$ lattice using the Schwarzschild critical impact. Normalize over escaping sites, giving precedence to the traced center. This approximation can shift a centroid away from the limb. A narrow occulting edge within one footprint can bias the result.

The model resolves a finite set of images, approximates a small source linearly away from the poles and uses local quadrature for arcs. Extremely small shadows, strongly oblique views and finer winding structure remain limitations. See [stellar validation](../validation/coverage.md#stellar-images) for tested observables.
