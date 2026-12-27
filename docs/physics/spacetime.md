# Spacetime and conventions

Nullray uses a fixed Kerr–Newman metric with prescribed test sources. It does not evolve Einstein–Maxwell fields or source backreaction. [Coverage](../validation/coverage.md) states the implemented continuation domain.

The [metric and Jacobians](../../src/physics/geometry.ts), [constants](../../src/physics/motion.ts), [block transitions](../../src/physics/atlas.ts), and their [WGSL counterpart](../../src/gpu/wgsl/geodesics/geometry.wgsl) use the following conventions.

## Units and notation

Use metric signature $(-,+,+,+)$ and $G=c=M=1$. Here $M$ is the geometrized mass scale. For physical mass $M_{\rm phys}$, angular momentum $J_{\rm phys}$ and SI electric charge $Q_{\rm SI}$,

$$
r_g=\frac{GM_{\rm phys}}{c^2},\qquad
 t_g=\frac{GM_{\rm phys}}{c^3},\qquad
 a=\frac{J_{\rm phys}c}{GM_{\rm phys}^2},\qquad
 q=\frac{Q_{\rm SI}}{\sqrt{4\pi\epsilon_0G}\,M_{\rm phys}}.
$$

Multiply dimensionless distances and times by $r_g$ and $t_g$. The Schwarzschild radius is $2r_g$. Neutral optics depend on $q^2$. Photons and neutral emitters have no Lorentz-force term. The shared mass in solar units sets the physical scales of the steady disk and jet. Changing it leaves the dimensionless geometry unchanged.

| Symbol                     | Contract                                                                  |
| -------------------------- | ------------------------------------------------------------------------- |
| $(t,r,\theta,\phi)$        | Boyer–Lindquist (BL) coordinates with signed $r$                          |
| $(T,X,Y,Z)$                | Cartesian Kerr–Schild (KS) coordinates in the selected chart              |
| $w_\epsilon,\psi_\epsilon$ | Null-chart time and rotating longitude, distinct from $T,t,\phi$          |
| $\epsilon=+1,-1$           | Ingoing/outgoing chart sign, independent of block time orientation        |
| $p^\mu,p_\mu$              | Future-directed tangent and metric-lowered covector                       |
| $E=-p_t$, $L=p_\phi$       | Killing energy and axial angular momentum. Conserved for separated motion |
| $\mathcal C$               | Signed Carter constant (`carter` in code)                                 |
| $K=(L-aE)^2+\mathcal C$    | Alternate separation constant                                             |
| $m^2$                      | 0 for vacuum light, 1 for unit timelike four-velocity (`massSquared`)     |
| $\lambda,\gamma$           | Affine and unscaled Mino parameters, $d\lambda=\Sigma\,d\gamma$           |
| $g$                        | Observed/emitted frequency ratio. Metric components carry indices.        |

Physical angles are radians. [Observers](observers.md) defines backward tracing. [Plasma](plasma.md) specifies the momentum normalization for the radio band.

## Metric

Set

$$
\Sigma=r^2+a^2\cos^2\theta,\qquad
\Delta=r^2-2r+a^2+q^2,\qquad
\mathcal A=(r^2+a^2)^2-a^2\Delta\sin^2\theta.
$$

The BL line element is

$$
ds^2=-\frac{\Delta}{\Sigma}(dt-a\sin^2\theta\,d\phi)^2
 +\frac{\sin^2\theta}{\Sigma}[(r^2+a^2)d\phi-a\,dt]^2
 +\frac{\Sigma}{\Delta}dr^2+\Sigma\,d\theta^2.
$$

Useful components and the determinant are

$$
g_{tt}=-1+\frac{2r-q^2}{\Sigma},\qquad
 g_{t\phi}=-\frac{a(2r-q^2)\sin^2\theta}{\Sigma},\qquad
 g_{\phi\phi}=\frac{\mathcal A\sin^2\theta}{\Sigma},\qquad
 \det g=-\Sigma^2\sin^2\theta.
$$

The cross term is $2g_{t\phi}\,dt\,d\phi$. See [Adamo and Newman, Section 3](https://arxiv.org/html/1410.6626v2), translating their opposite metric signature.

## Horizons, stationary limits and singularities

For $d=1-a^2-q^2\ge0$, roots of $\Delta$ are

$$
r_\pm=1\pm\sqrt d.
$$

For $d>0$ the roots are distinct. In Schwarzschild the inner root $r_-=0$ is singular, leaving only the regular $r_+=2$ horizon. At $d=0$ the horizon is degenerate. For $d<0$ there is no horizon.

[Scene preparation](../../src/scene/scene.ts) rounds $a,q$ to f32 before classification. Their squares are exact in binary64. Subtract the larger square from one first, then subtract the smaller. This retains the sign even with a small charge at $|a|=1$. Compute $r_-=(a^2+q^2)/r_+$ by the product of the roots. Reject a pair that cannot be separated from $r=1$ in optical coordinates, a subnormal inner radius or a horizonless residual too small for normal f32. The [GPU](../engineering/shaders.md) receives this classification and the roots. For example, decimal inputs $(0.6,0.8)$ and $(0.96,0.28)$ both have unit norm before rounding. The first becomes horizonless and the second has two distinct roots.

The stationary limits solve $g_{tt}=0$, giving

$$
r_{\mathrm e\pm}(\theta)=1\pm\sqrt{1-q^2-a^2\cos^2\theta}
$$

These surfaces exist where the radicand is nonnegative and the metric is regular. The ergoregion has $g_{tt}>0$. At $a=0$, stationary limits coincide with horizon roots. There is no distinct exterior ergoregion.

Curvature is singular at $\Sigma=0$. For $a\ne0$ this is the ring $r=0,\theta=\pi/2$, with KS cylindrical radius $|a|$. Other points on $r=0$ are regular and can connect signed-radius sheets. For $a=0$ the whole zero-radius set is singular. Placing an observer at negative $r$ then selects a disconnected component.

## Separated neutral motion

With $P=E(r^2+a^2)-aL$, define

$$
\mathcal C=p_\theta^2+\cos^2\theta
 \left[a^2(m^2-E^2)+\frac{L^2}{\sin^2\theta}\right],
$$

$$
R=P^2-\Delta(K+m^2r^2),\qquad
\Theta=\mathcal C+a^2(E^2-m^2)\cos^2\theta-L^2\cot^2\theta.
$$

Away from BL coordinate poles,

$$
\begin{aligned}
 r'&=s_r\sqrt R,&\theta'&=s_\theta\sqrt\Theta,\\
 \phi'&=\frac{aP}{\Delta}+\frac{L}{\sin^2\theta}-aE,&
 t'&=\frac{(r^2+a^2)P}{\Delta}+aL-a^2E\sin^2\theta.
\end{aligned}
$$

Primes denote future Mino derivatives. Signs change at ordinary turns. Timelike motion has $d\tau/d\gamma=\Sigma$. See [Wang, Lee and Lin, Section II](https://arxiv.org/html/2208.11906v1#S2). Production uses [regular vector flow](../numerics/geodesics.md) at horizons and axes.

Retain $E=0$ and $E<0$. Literature ratios $L/E$ and $\mathcal C/E^2$ do not cover every detector launch. Rescaling momentum also rescales the affine/Mino parameter.

## Vacuum critical curve

The critical curve consists of sky directions asymptotic to unstable spherical photon orbits. Its angular size depends on the observer's position and motion. Illumination, foreground emission and absorption also shape the dark region. See [Grenzebach, Perlick and Lämmerzahl](https://arxiv.org/abs/1403.5234) on finite observers and [Gralla, Holz and Wald](https://arxiv.org/abs/1906.00873) on source geometry.

The [analytic guide](../../src/physics/critical-curve.ts) is independent of pixel tracing. It applies in the positive-time exterior of a black hole, including the extremal limit. For this construction alone choose $E=1$. A double root of $R$ at $s>r_+$ gives

$$
P(s)=\frac{2s\Delta(s)}{s-1},\qquad
K=\frac{4s^2\Delta(s)}{(s-1)^2}.
$$

At detector inclination $\theta_o$ put $b=a\cos\theta_o$, $c=a\sin\theta_o$. Parameterize $(L/\sin\theta_o-c,p_\theta)=\sqrt K(\cos\zeta,\sin\zeta)$, using the regular tangent-plane components on the axis. Substituting $P(s)$ gives

$$
F(s)=\frac{(s^2+b^2)(s-1)}{2s\sqrt{\Delta(s)}}-\sqrt{\Delta(s)}=c\cos\zeta.
$$

For $d>0$ the left side decreases from positive infinity at the outer horizon to below $-1$ at $s=5$. In particular,

$$
2F'(s)=-\left(1+\frac{b^2}{s^2}\right)\frac{s-1}{\sqrt{\Delta(s)}}
-\left(s+\frac{b^2}{s}\right)\frac{d}{\Delta(s)^{3/2}}<0.
$$

Bisect this interval for each phase. The expression also works at zero spin.

At **exact extremality** $d=0$, put $u=c\cos\zeta$. The exterior branch now starts at the finite value $F(1^+)=(1+b^2)/2$. Solve the quadratic for $s>1$ with $w=1-u$ and $s_0=w+\sqrt{w^2+b^2}$. Complete the curve with the horizon limit $P(1)=0$,

$$
(s,\sqrt K)=
\begin{cases}
(s_0,\,2s_0) & 2u<1+b^2,\\
(1,\,(1+b^2)/u) & 2u\ge 1+b^2.
\end{cases}
$$

The horizon branch has $R(r)=(r-1)^2[(r+1)^2-K]$ and $K\le 4$. At the join $K=4$ the radial zero is triple. In equatorial extremal Kerr, $L=2a$ and $\mathcal C=\tan^2\zeta$ runs from zero to three on each half of the arc. The arc disappears at low inclination. See [Chen, Hsieh and Lee](https://arxiv.org/pdf/2411.00458#page=7) on these roots and [Gralla, Lupsasca and Strominger, Appendix A](https://arxiv.org/pdf/1710.11112#page=25) on their image at infinity.

At a detector of radius $r$ the future photon travels from the orbit toward the detector. With $f=d/(s-1)^2$ on the exterior branch and $f=1-K/4$ at $s=1$, the factored radial velocity works on either side of the orbit,

$$
r'=(r-s)\sqrt{(r-s)^2+4s(r-1+f)}.
$$

Project its covector into the actual [observer tetrad](observers.md), then through the [pinhole camera](../../src/scene/camera.ts). The [overlay](../../src/scene/shadow.ts) subdivides projected arcs according to their midpoint deviation. The capture mask independently traces vacuum rays to the outer horizon or infinity. A ray approaching the spherical orbit can exhaust the budget and stay unresolved.

## Analytic extension versus implemented atlas

The atlas stores exterior, black-hole, interior and white-hole blocks, exterior-copy labels and stationary-side orientation. Naked and disconnected components have separate identities. Chart switches preserve an event. Horizon crossings update block history. Reciprocal-radius zero ends at infinity.

Negative-radius infinity and another positive-radius exterior are distinct destinations. [Source boundary conditions](emission.md#source-boundaries) specify which regions are illuminated.

Ordinary continuation and selected exact bifurcation families are implemented. General horizon-critical motion, ambiguous simultaneous events and direct bifurcation-sphere placement remain open. The atlas does not classify chronology. Mathematical continuation does not establish stable astrophysical traversal. [Dafermos and Luk](https://arxiv.org/abs/1710.01722) address perturbed vacuum Kerr. The stability of this prescribed charged flow is outside the model.
