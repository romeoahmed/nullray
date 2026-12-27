# Geodesic integration and events

The [host integrator](../../src/physics/integration.ts) advances the [equations of motion](../../src/physics/geodesic.ts) over finite intervals in binary64. The [GPU tracer](../../src/gpu/wgsl/geodesics/trace.wgsl) follows future photon momentum backward until it reaches an optical boundary or runs out of work. Both use the [metric](../physics/spacetime.md) and [observer convention](../physics/observers.md). The [plasma Hamiltonian](../physics/plasma.md) describes the dispersive case.

## Regular coordinates

With chart sign $\epsilon=\pm1$, define BL-to-null primitives

$$
I'(r)=\frac1\Delta,\qquad r_*'(r)=\frac{r^2+a^2}{\Delta},\qquad
w_\epsilon=t+\epsilon r_*,\quad \psi_\epsilon=\phi+\epsilon aI,\quad
T=w_\epsilon-\epsilon r.
$$

The Cartesian chart is

$$
\boldsymbol X=r\boldsymbol n+\epsilon a\boldsymbol e_z\times\boldsymbol n,\qquad
 k_\mu=(1,\epsilon\boldsymbol n),\qquad
 g_{\mu\nu}=\eta_{\mu\nu}+F k_\mu k_\nu,\quad F=\frac{2r-q^2}{\Sigma}.
$$

With $k^\mu=\eta^{\mu\nu}k_\nu$ and $k^2=0$, $g^{\mu\nu}=\eta^{\mu\nu}-Fk^\mu k^\nu$. This rank-one inverse applies at $\Sigma>0$. Raising and lowering are distinct operations.

For $d=1-a^2-q^2$ and $z=r-1$, the implemented primitive convention is

$$
I(r)=\begin{cases}
 \dfrac{\log|z-\sqrt d|-\log|z+\sqrt d|}{2\sqrt d},&d>0,\\
 -1/z,&d=0,\\
 \dfrac{\operatorname{atan2}(z,\sqrt{-d})-\pi/2}{\sqrt{-d}},&d<0,
\end{cases}
$$

$$
r_*=r+\log|\Delta|+(2-q^2)I.
$$

Logarithms use dimensionless lengths. Additive constants fix the source-pattern convention. In regular chart overlap,

$$
w_{-\epsilon}=w_\epsilon-2\epsilon r_*,\qquad
\psi_{-\epsilon}=\psi_\epsilon-2\epsilon aI.
$$

A chart change rotates both angular vectors at the same event. Only a block transition changes causal history. Never evaluate a chart primitive at its pole. For $d>0$, the [shader](../../src/gpu/wgsl/geodesics/atlas.wgsl) uses the series for $\operatorname{atanh}(x)/x$ when either $z/\sqrt d$ or its reciprocal is small. Near a close pair it uses $\log(|\Delta|/(|z|+\sqrt d)^2)$ with the appropriate sign. For $d<0$ the equivalent $-\operatorname{atan2}(\sqrt{-d},z)/\sqrt{-d}$ avoids subtracting nearly equal angles.

The GPU starts the chart clock at zero. A constant shift of both $w_+$ and $w_-$ preserves their difference and the vacuum equations. The [source clocks](image-formation.md#source-clocks) carry the absolute phase of time-dependent matter. [Inspection](../../src/gpu/optics/inspection.ts) restores the launch epoch in binary64 for ordinary chart times. A bifurcation record retains its logarithmic amplitude in the launch-relative chart.

Direct radius resolves regular $r=0$ crossings. Reciprocal radius $x=1/r$ resolves signed infinity, with $x'=-r'/r^2$. Ordinary flow switches when the active coordinate exceeds unit magnitude. Reciprocal zero is an endpoint at infinity. Bifurcation patches retain direct radius.

Near $r=1$ a step can be smaller than the f32 spacing of $r$. For $|d|\le1/16$ the GPU enters a centered coordinate $\rho=r-1$ when the active coordinate lies in $(0.75,1.25)$. Enter from reciprocal radius with $\rho=(1-x)/x$. Subtract one before adding the low component of the coordinate. In particular, a launch close to the horizon can resolve the small offset even if adding the low component directly to $x$ would round it away. Keep the offset until $|\rho|>1/2$. Here $\Delta=\rho^2-d$ and $P=P(1)+E\rho(2+\rho)$. This change preserves radial motion across a narrow throat without repeatedly adding and subtracting one.

With two close horizons, retain two f32 terms for the radial potential throughout the centered chart on imaging rays. Even where $\Delta<0$ and no subtraction threatens the sign, a small speed error can shift the final longitude after thousands of turns. Positive-energy vacuum rays also carry the low term of the chart time. On leaving the centered chart, transfer the leading term into the [source clocks](image-formation.md#source-clocks) and continue from the remainder. The capture mask leaves this clock unused.

## Pole-free angular motion

Store the angular direction $\boldsymbol n$ and canonical vector $\boldsymbol J$ to avoid division by $\sin\theta$. For mass squared $m^2\in\{0,1\}$,

$$
\begin{aligned}
\boldsymbol n'&=\boldsymbol J\times\boldsymbol n+\varpi\boldsymbol e_z\times\boldsymbol n,\\
\boldsymbol J'&=a^2(E^2-m^2)n_z(\boldsymbol n\times\boldsymbol e_z)
 +\varpi\boldsymbol e_z\times\boldsymbol J.
\end{aligned}
$$

Primes denote future Mino derivatives. Invariants are $|\boldsymbol n|=1$, $\boldsymbol J\cdot\boldsymbol n=0$, $J_z=L$ and $J^2-a^2(E^2-m^2)n_z^2=\mathcal C+L^2$. Away from axes, $\boldsymbol J=p_\theta\boldsymbol e_\phi-(L/\sin\theta)\boldsymbol e_\theta$. Its vector representation supplies the regular axis limit. It is not conserved Euclidean angular momentum.

Let $K=(L-aE)^2+\mathcal C$, $P=E(r^2+a^2)-aL$ and $v=r'$. The horizon-regular transport is

$$
D=\frac{P+\epsilon v}{\Delta}
 =\frac{K+m^2r^2}{P-\epsilon v},\qquad
\varpi=a(D-E),
$$

$$
w_\epsilon'=a\bigl[L-aE(1-n_z^2)\bigr]+(r^2+a^2)D.
$$

Chart selection keeps the rationalized denominator well conditioned in ordinary flow. The unreduced form supplies a removable principal-ray limit when regular. Both formulas require a nonzero denominator. $\varpi$ measures angle per unit Mino parameter.

The [GPU flow](../../src/gpu/wgsl/geodesics/orbit.wgsl) integrates the common axial rotation as one scalar phase. In the rotating frame the remaining vector equations have no $\varpi$ terms because they commute with rotations about the axis. Restore the rotation in the accepted state, in detector tangents and at material samples. This avoids making an explicit vector integrator follow every rapid turn of the chart basis.

### Turns at the inner horizon

For two distinct horizons, $r_\pm=1\pm s$ with $s=\sqrt d$. A photon can turn just below $r_-$ and return to a different exterior. With $\mathcal B=K+f_r>0$, the radial equation $v^2=P^2-\Delta\mathcal B$ [excludes a turn between the horizons](https://arxiv.org/pdf/1304.2142#page=10). A turn can still round to the same f32 radius as $r_-$. Then changing null charts with $\log|r-r_-|$ can lose the angle and clock.

The [inner patch](../../src/gpu/wgsl/geodesics/inner.wgsl) cancels the pole before integration. Write $u=r_+-r$, $S=r_-^2+a^2$ and

$$
F_\epsilon=\log\frac{|P-\epsilon v|}{u\sqrt{\mathcal B}},\qquad
\bar\psi=\psi_\epsilon+\frac{\epsilon a}{s}F_\epsilon,\qquad
\bar w=w_\epsilon-\epsilon(r+2\log u)+\frac{\epsilon S}{s}F_\epsilon.
$$

Both null charts give the same barred variables. This follows from $(P-v)(P+v)=\Delta\mathcal B$ and the [chart primitives](#regular-coordinates). Enter and recover on the sign with $\epsilon Pv\le0$ so the numerator is $|P|+|v|$. Use the full radial pair when recovering the momentum at a turn.

Differentiating $P-\epsilon v$ and using $v'=P\,\partial_r P-\tfrac12\partial_r(\Delta\mathcal B)$ gives finite rates in the patch,

$$
\begin{aligned}
\bar D &= \frac{-P/u + P\,\partial_r\mathcal B/(2\mathcal B)-2Er}{s},\\
\bar\varpi &= a(\bar D-E),\\
\bar w' &= S\bar D-(r+r_-)P/u+a[L-aE(1-n_z^2)].
\end{aligned}
$$

Use these rates for rotating photons with $|P(r_-)|<s\sqrt{\mathcal B}/4$ inside the overlap. Enter for $-3s/2<r-1<-s/3$ and $r>r_-/4$. Stay while $-7s/4<r-1<-s/6$ and $r>r_-/8$. Integration in the patch stays in $0<r<1$, below all sources. Preserve the centered coordinate when forming $u$.

The [block update](../../src/gpu/wgsl/geodesics/atlas.wgsl) compares $|v|$ with $|P|$ here. At the turn $v=0$, and nearer the outer horizon $|v|>|P|$. The sign of $P(r_-)$ selects the stationary side. A compensated calculation recovers this sign from the unrounded horizon radius. An indeterminate sign leaves the crossing unresolved. The exact zero-energy bifurcation family has a [separate continuation](#bifurcation-continuation).

### Extremal Kerr throat

Near the [horizon branch](../physics/spacetime.md#vacuum-critical-curve) the deflection can diverge as a power law. See [Chen, Hsieh and Lee](https://arxiv.org/pdf/2411.00458#page=16). A single f32 rounding of the angle can move a resolved ray across the sky. The [throat chart](../../src/gpu/wgsl/geodesics/throat.wgsl) removes a total derivative from both longitude and time. Most legs use the [ordinary stepper](#discrete-integration). The longest passages near the triple root also use a [Taylor step](#long-polar-transits).

Take $a=\pm1$, $q=0$, $m=0$ in vacuum. Write $p=P(1)=2E-aL$, $A=4E^2-K$ and $y=2+\rho$. For $|p|<E/128$ form the small difference $A$ once, project each step with the compensated radial potential and use the expanded derivative

$$
v^2=p^2+2pE\rho y+\rho^2(A+E^2\rho(4+\rho)),\qquad
v'=2Ep(1+\rho)+\rho[A+2E^2\rho(3+\rho)].
$$

Use two-term products for the shifted polynomial on imaging rays. In the direct form $P^2-\rho^2K$, terms of order $\rho^2$ can obscure the depth of a narrow radial minimum. Evaluating the expansion above also retains the small acceleration at the start of a long polar step.

When $p\ne0$ choose a constant $\sigma$ and an auxiliary root $G$.

$$
\begin{aligned}
\sigma&=-\frac{\min(A,0)}{2p}+
\begin{cases}
\frac12 E\sqrt{E/p}, & p>0,\ A<E^2/8,\\[3pt]
E\operatorname{sgn}p,&\text{otherwise},
\end{cases}\\
G^2&=A+2p\sigma+E^2\rho(4+\rho).
\end{aligned}
$$

The offset keeps $G$ real through the small inner turn. Near a triple root the terms $p E\rho$ and $E^2\rho^3$ balance at $|\rho|\sim\sqrt{p/E}$ on the crossing branch. Choose the offset in $G^2/E^2$ on that scale. It changes only the chart. Use the same rounded $\sigma$ in $G^2$, in the derivative and when restoring the angle.

The small inner turn solves $E\rho^2+(2E+\sqrt K)\rho+p=0$ with $p>0$. For $|\rho|\ll1$, the turn is near $-p/(2E+\sqrt K)$.

Choose $\epsilon=-\operatorname{sgn}v$ on each leg, with $G>0$. For $p\ne0$, differentiation of $V=(v+\epsilon p)/\rho$ gives $V'=EP-pD$. Define

$$
B=\frac{V+\epsilon G}{p}
 =\frac{2\epsilon\,[G-Ey+\sigma\rho]}{p+\rho G+|v|},\qquad
\chi=\psi_\epsilon+aB,\qquad W=w_\epsilon+2B.
$$

Use the second form of $B$ on the outer overlap. Rotate both vectors by $aB$ on entry and undo the rotation on exit. Since $B'=E-D+f$, the axial rate becomes $af$ and

$$
\begin{aligned}
W'&=a[L-aE(1-n_z^2)]+2(E+f)+\rho(2+\rho)D,\\
f&=E^2y
\begin{cases}
\displaystyle-\frac{p+2\rho(Ey-\sigma\rho)}{G(\rho G-\epsilon v)},&\rho>0,\\[5pt]
\displaystyle\frac{\rho+\epsilon v/G}{p},&\rho\le 0 .
\end{cases}
\end{aligned}
$$

The first branch rationalizes the second using $v^2$. At a clipped radial turn, $v=0$. Switching from $\epsilon=-1$ to $+1$ cancels the poles of $I$ and $r_*$ against the change in $B$. The jumps are

$$
\Delta\chi=aH,\qquad
\Delta W=2(1+\rho+2\log|\rho|+H),\qquad
H=\frac{2G(\rho_{\rm turn})}{p}.
$$

Both the constant and radius-dependent parts of $H$ can exceed a million radians. Form $G^2$ from the two-term radius. Correct the square root by its residual divided by twice the root and retain two f32 terms through division and reduction modulo $2\pi$. Carry the large part of the time jump separately into the [source clocks](image-formation.md#source-clocks). Inspection restores the null chart in binary64.

The shader enters the rotated chart on an inward past ray with $E>0$, $0<|p|<E/128$ and $1/32<\rho<5/32$. It requires all material to start at $r\ge1.5$, bounds ordinary steps by $E|h|\le0.05$ and exits on the returning leg at $\rho\ge1/8$. For $A<0$ the factor $E\rho^2+(2E-\sqrt K)\rho+p$ has a positive root if $p<0$ or $A\le -4E(2\sqrt{Ep}+p)$ for $p>0$. Keep the ordinary null angle there to avoid subtracting two large phases. This comparison chooses a coordinate only. At $p=0$ and for launches too deep for the overlap the null angle also stays unchanged.

### Long polar transits

An extremal ray close to $p=A=0$ can cross the equator more than a hundred times before returning to infinity. A larger radial step alone would lose that count. The [order-18 step](../../src/gpu/wgsl/geodesics/series.wgsl) advances radius, polar motion, clock and rotation together. It requires the same centered vacuum and source clearance, $p\ne0$, $|A|<E^2/8$ and $|\rho|<1/16$. At $\rho\le0$ it also requires the rotated chart.

Expand each component as $\sum X_k s^k$ in $s=(\gamma-\gamma_0)/h$. Given $X'=F(X)$, compute $X_{k+1}=h[F(X)]_k/(k+1)$. The subscript selects a coefficient. Products use convolution, and division by a series subtracts known products before dividing by its constant term. See [Alessi et al. on Taylor integration](https://www.maia.ub.edu/~angel/varis/granada09.pdf#page=3).

Start with the ordinary derivative. For higher coefficients reuse $[\rho^2]_k$, $[\rho^3]_k$ and $[n_z\boldsymbol n]_k$. For example,

$$
[v']_k=(A+2Ep)\rho_k+2E^2(3[\rho^2]_k+[\rho^3]_k),\qquad k\ge1.
$$

The first increment of the axial angle can span hundreds of turns. Retain it separately in two f32 terms. If its value is $\delta\psi=h\varpi$, then the first clock increment in either chart is

$$
2a\,\delta\psi+h\left[aL+E(1+n_z^2)+\rho(2+\rho)D\right].
$$

In the unrotated chart form $hD$ by compensated division before subtracting $hE$. Add the higher orders to the two leading terms at the end. Apply the small angular remainder to both vectors and leave the full leading angle available for interpolation. At a radial turn interpolate time relative to the start of the step.

Use the larger of the last two increments to estimate error so that a vanishing odd or even term alone cannot set the step. Scale both momenta by $E$. Check the [radial constraint](#radial-constraint) separately. Restore $J_z=L$ and $|\boldsymbol J_{xy}|^2=\mathcal C+E^2n_z^2$, then project the unit direction onto the normal plane of $\boldsymbol J$ and normalize again. This limits drift of the polar period over many crossings.

Bound $E|h|$ by $1/2$ and retry a step containing a radial turn until $E|h|\le1/40$ for the shared cubic event locator. The same event ordering, chart changes and attempt budget apply throughout.

## Radial flow and integration

For $b=a(aE-L)$, write the radial polynomial as

$$
R(r)=(E^2-m^2)r^4+2m^2r^3+A r^2+2Kr+B,
$$

where $A=2Eb-K-m^2(a^2+q^2)$ and $B=b^2-(a^2+q^2)K$. Evolve $r''=\tfrac12\,dR/dr$, where primes on the path mean Mino derivatives. The reciprocal first integral is

$$
(x')^2=E^2-m^2+2m^2x+Ax^2+2Kx^3+Bx^4,
$$

so the corresponding acceleration is

$$
x''=m^2+A x+3Kx^2+2Bx^3.
$$

Acceleration form passes through ordinary radial turns without manually reversing a square root. Numerical drift in the first integral still requires control.

For [separable plasma](../physics/plasma.md#separable-background), subtract $\tfrac12\partial_r(\Delta f_r)$ from direct acceleration, or half the $x$ derivative of $x^2(1-2x+(a^2+q^2)x^2)A_p/(1+r_0^2x^2)$ from reciprocal acceleration. Replace $K$ by $K+f_r$ in regular null transport. Timelike observers retain vacuum mass terms. The independent Hamiltonian reference differentiates the density and inverse metric directly.

## Discrete integration

| Solver                        | Scheme                              | Local estimate and budget                                                                                                          |
| ----------------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Host                          | Dormand–Prince 5(4)                 | Default $10^{-10}$ over at most 10,000 attempts. Proper-time evolution divides Mino rates by $\Sigma$.                             |
| GPU, ordinary vacuum          | Taylor expansion and quadrature     | $10^{-5}$ on local estimates. All GPU steps share 2048 attempts per ray.                                                           |
| GPU, remaining separated flow | Classical RK4 with embedded order 3 | $10^{-5}$ on the embedded difference and radial projection                                                                         |
| GPU, near a triple root       | Order-18 Taylor series              | $10^{-5}$ on the last two increments, shared radial projection and attempt budget                                                  |
| GPU, heated annulus           | Dormand–Prince 5(4)                 | $10^{-7}$ on the embedded estimate, including the heating phase. $10^{-5}$ on momentum corrections. Shares the remaining attempts. |

The host advances with the fifth-order solution of the [Dormand–Prince pair](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html). Its last stage gives the derivative for the next step. Changing the radial coordinate, null chart or bifurcation patch invalidates that derivative. Rejected trials and searches for earlier events reuse the derivative at the unchanged start.

In the [separated step](../../src/gpu/wgsl/geodesics/step.wgsl), replacing the fourth stage $k_4$ in the RK4 sum by the final derivative $k_5$ preserves order three. Use $h(k_4-k_5)/6$ as the embedded difference. Reuse the final derivative for interpolation. Scale radial variables and angular momentum by one plus their magnitudes. Direction and the incremental rotation phase use absolute errors. The separated controller uses exponent $1/4$ and the heated controller uses $1/5$. The extremal throat controller uses $1/17$. These estimates control local steps. Image error also depends on the path's sensitivity to initial conditions and on source sampling.

### Vacuum Taylor step

The [vacuum shader](../../src/gpu/wgsl/geodesics/vacuum.wgsl) advances positive-energy photons in the ordinary reciprocal chart. It also covers the direct chart for $a\ne0$ and the centered chart of a distinct horizon pair. The extremal throat and spherical core retain separate equations. The unrecorded capture pass uses the [radial RK step](#vacuum-capture-mask).

Let $x$ stand for $r$ or $1/r$ in the active chart, and $v=x'$. With $A,B$ from the [radial equation](#radial-flow-and-integration), the acceleration $F=x''$ is cubic. In a centered direct chart evaluate the coefficients at $r=1+\rho$ and advance the displacement $\rho$. Its expansion about the initial coordinate is

$$
\begin{aligned}
F(x+\delta)&=F(x)+[A+3x(2H+Cx)]\delta+3(H+Cx)\delta^2+C\delta^3,\\
(H,C)&=\begin{cases}
(0,2E^2)&x=r,\\
(K,2B)&x=1/r.
\end{cases}
\end{aligned}
$$

Use $B=-a^2\mathcal C-q^2K$ in the reciprocal chart to avoid subtracting large terms. In Schwarzschild geometry the [Binet equation](https://arxiv.org/pdf/2010.08735#page=3) in Mino time gives $F(x)=Kx(3x-1)$ and $w_\epsilon'=K/(E+\epsilon v)$. This form includes radial rays. Near the photon sphere, subtract the nearest f32 value of $1/3$ before multiplying by three. Include the low coordinate and the exact remainder $3\,\mathrm{f32}(1/3)-1=2^{-25}$.

Use the [coefficient recurrence](#long-polar-transits) at step fraction $t$. Retain position through $a_8t^8$ and velocity through $b_7t^7$. Check the last two terms of each series, the leading interpolation corrections and the change under [radial projection](#radial-constraint).

In the co-rotating frame let $\mu=(aE)^2$. The [angular invariants](#pole-free-angular-motion) give

$$
\boldsymbol n''=-(J_0^2-\mu n_{0z}^2+2\mu n_z^2)\boldsymbol n+\mu n_z\boldsymbol e_z.
$$

For $a\ne0$ expand $\boldsymbol n$ and $\boldsymbol J$ through degree six. The coefficients of $n_z\boldsymbol n$ supply both $n_z^2$ and the transverse torque. For $a=0$, $\boldsymbol J$ stays constant. Rotate through $\alpha=h|\boldsymbol J|$ using the [series](https://dlmf.nist.gov/4.19) of $\cos\alpha-1$ and $\sin\alpha/\alpha$ through degree eight, including the limit at zero.

Set $z=h^2(J_0^2+3\mu)$ and reject $z>1/4$. For a great circle, $z^2/384$ bounds the cubic Hermite error of each exact direction component before rounding. With spin, the same expression serves as a local estimate.

For chart time and the axial rotation phase, sample each rate $f$ at the endpoints, the midpoint and the [Gauss nodes](https://dlmf.nist.gov/3.5) $t_\pm=1/2\pm\sqrt3/6$. Simpson and Gauss give averages $S,G$. Their combination $(2S+3G)/5$ integrates polynomials through degree five. Use $|h(G-S)|$ as a local estimate.

For $x,v,w_\epsilon$ and phase, add $Q t^2(1-t)^2$ to the cubic [event interpolant](#ordered-events). A monomial $t^i$ with $i\ge4$ needs $Q_i=2i-8+2^{4-i}$ to match its midpoint. Sum these coefficients against the retained radial terms. For time and phase the rate samples give

$$
Q=\tfrac32 h\left[f(1)-f(0)-\sqrt3\big(f(t_+)-f(t_-)\big)\right].
$$

This matches the midpoint through degree five in the integrated quantity. Clipping to fraction $s$ at a turn scales the leading coefficient by $s^4$. The projected turn state and its new rate fix the other coefficients.

### Vacuum capture mask

In vacuum, $R$ depends only on radius and the launch constants. The unrecorded [capture pass](../../src/gpu/wgsl/geodesics/trace.wgsl) uses the radial equation alone. It asks which boundary comes first in the past, the outer horizon or reciprocal infinity. It never uses the [projected guide](../physics/spacetime.md#vacuum-critical-curve) to color pixels. Inspecting a direction still integrates angle and time.

For inward launches in [extremal Kerr](#extremal-kerr-throat), a [direct test](../../src/gpu/wgsl/geodesics/barriers.wgsl) can resolve a pair of turning points even when a stepper cannot separate them. Let $E>0$, $0\le p\le E$ and $\rho=r-1>0$. The two factors of $R$ are

$$
E\rho^2+(2E\pm\sqrt K)\rho+p.
$$

The code restricts the launch to $r\ge4$ and bounds the Carter terms so $\sqrt K<5E$. Here $P/\rho=E(\rho+2)+p/\rho\ge5E$ and the launch is outside the minimum at $\rho=\sqrt{p/E}$. For $p>0$, escape requires $\sqrt K>2E+2\sqrt{Ep}$. Equality gives a double root reached only asymptotically. Compare without square roots using

$$
H=K-4E(E+p)=\mathcal C-3E^2-6Ep+p^2,\qquad D=H^2-64E^3p.
$$

- $H>0$ and $D>0$ imply escape.
- For $p>0$, either $H<0$ or $D<0$ implies capture.
- All other cases remain unresolved. This includes the horizon asymptote at $p=0$, $H\le0$.

The sign test is exact for the **stored** constants in its accepted range. Scale $E$ into $[1,2)$ by a power of two, scaling $p$ likewise and $\mathcal C$ by the square. Since $E\le aL\le2E$, the subtraction for $p$ is exact. Four base-256 digits including the units digit suffice for both linear terms. Keep eight fractional digits for the two Carter terms. Reject a residual that needs more. Convolve $H$, $8E^2$ and $8Ep$ and carry from right to left before forming $D$. Each first-stage subtotal includes at most four groups of products bounded by $(1+3+6)255^2$ each. Even with the Carter digits and carries it stays below $2^{22}$ in magnitude. The second convolution needs at most 18 products per digit. All integer steps fit the [f32 significand](https://www.w3.org/TR/WGSL/#floating-point-accuracy). A zero final carry indicates equality only if every remainder vanishes.

Other launches use numerical tracing. Without a polar error estimate, a ray close to a radial minimum could take too long a step. Bound $|h|\max(|E|,|\boldsymbol J_{\rm launch}|)$ by $1/4$. In the centered extremal Kerr flow with $|p|<E/128$, replace the squared rate by a local bound on $|R''/2|$,

$$
|A|+2E|p|+6E^2|\rho|(2+|\rho|).
$$

In the extremal Kerr fallback with $p=0$ the horizon is at least a double root. A past ray moving outward escapes. For an inward ray the [interval calculation](../../src/gpu/wgsl/geodesics/barriers.wgsl) tests $A=3E^2-\mathcal C$ including the low Carter term. A strictly negative upper bound guarantees a simple turn at $\rho=\sqrt K/E-2>0$ followed by escape. Otherwise the mask leaves the ray unresolved. A numerical step through this asymptote cannot establish a horizon crossing.

### Heated momentum constraint

The [heated step](../../src/gpu/wgsl/geodesics/medium.wgsl) uses the [annulus Hamiltonian](../physics/plasma.md#hamiltonian-in-the-annulus). Compute the embedded error from the differences of the stage weights before adding increments to the state. Divide the radial error by $1+|r|$ and each momentum error by $r$ plus the magnitude of that component. Direction uses an absolute error. For the null clock $w$ take the larger of $|\delta w|/(1+|w|)$ and $\omega_h|\delta w|$. Reduce the clock by whole periods between steps and keep the elapsed time for transfer and inspection.

Normalize $\boldsymbol n$ and remove the component of $\boldsymbol J$ parallel to it. At fixed $\mathcal J$, half the momentum gradient of $R_h=2\Sigma\mathcal H$ in the tangent space is

$$
N=\left(u,\ \boldsymbol\eta+
 \left[\frac{(a-\Omega(r^2+a^2))d}{\sqrt\Delta}
 -a\Omega\eta_z\right]\boldsymbol t\right).
$$

Leave $|R_h|\le 2^{-20}\max(u^2+|\boldsymbol\eta|^2+F,d^2)$ alone. Otherwise take one [normal correction](https://www.math.mcgill.ca/gantumur/docs/down/Hairer9899.pdf#page=44) $\delta(u,\boldsymbol J)=-R_h N/(2|N|^2)$. Reject the trial if $|N|^2\le|R_h|$ or the correction exceeds the momentum tolerance. Near comoving cutoff the normal can vanish.

At entry from separated motion, recover the signed radial speed from the first integral away from cancellation. Subdivide if that would move the speed beyond tolerance. Check the momentum at entry, full endpoints inside the annulus and the interpolated exit. A corrected full endpoint supplies the next step's first derivative. A rejected step keeps its original first derivative. A clipped exit returns to separated motion with fresh constants. The [reference calculation](../../tests/reference/heated.ts) uses fixed Boyer–Lindquist time steps and no projection.

### Radial constraint

For active coordinate $x$ and velocity $v$, write the first integral as $v^2=F(x)$. Use up to three Newton corrections along the scaled normal to $F-v^2=0$. Velocity takes most of the correction on radial legs and the coordinate takes it near a simple turn. The correction contributes to the acceptance estimate. An unusable gradient rejects the step. Bifurcation patches use their own equations.

Near an unstable spherical orbit the sign of $P^2-\Delta(K+f_r)$ can disappear in the subtraction. Successive radial steps can also fall below the spacing between f32 coordinates. Losing them changes the time spent winding around the hole, even if the ray takes the correct branch.

For the [separated null constraint](../../src/gpu/wgsl/geodesics/shell.wgsl), let $H$ be the larger absolute term of the radial potential $F$. Use pairs of f32 values when $v^2<0.004H$. Also switch to pairs if the ordinary roundoff allowance $2^{-20}H$ exceeds $\varepsilon |v|(1+|v|)$. Since $v^2=F$, the latter test keeps the estimated ordinary velocity error below half its local budget. An abrupt correction larger than that budget can stall the integrator even as the step tends to zero. Split each 24-bit head into two 12-bit parts, recover the product residual and renormalize the pair. The discriminant retains its low term in both $1/r$ and $r-1$. Form the RK increment before adding it to the state and carry the radial remainder across accepted steps within a chart. These operations follow [compensated summation and multiplication](https://www.tuhh.de/ti3/rump/intlab/ActaNumerica2010.pdf#page=19). [WGSL](https://www.w3.org/TR/WGSL/#reassociation-and-fusion) permits reassociation, fusion and subnormal flushing. Explicit exponent checks separate intermediate results. Precision still requires device tests.

Inside the centered extremal Kerr branch, the imaging pass can recover the speed directly from $F$ on a well-resolved leg. Require $v^2$ and $F$ both above $\varepsilon^2H$ and $|hv'|<|v|/2$. Keep the integrated sign. This removes a persistent speed error without selecting a branch at a turn.

In a separable plasma, evaluate the [radial profile](../physics/plasma.md#separable-background) as a quotient $N/D$. In the reciprocal chart it is $A_p/(1+r_0^2 x^2)$. Retain the remainder $(N-qD)/D$ after computing the rounded quotient $q$. One [WGSL division](https://www.w3.org/TR/WGSL/#floating-point-accuracy) can be off by 2.5 ulps over the specified normal divisor range. A single rounded result can therefore change the sign at the minimum. The curvature calculation includes both derivatives of the plasma term.

For near-tangent launches and returns from heating, recover a correction to $K$ from the initial radial identity when the coefficient is positive and resolved. Bound the correction by $10^{-5}K$ even when $f_r$ is much larger. This preserves the launch velocity and leaves strictly radial rays radial. Near a quadratic minimum with $B=F''/2>0$, the estimate

$$
F_{\min}\simeq F-\frac{(F'/2)^2}{B}
$$

distinguishes passage from reflection. If neither term clears the arithmetic noise, reject the trial. Where $|F'/2|\le 2|v|\sqrt B$, limit the coordinate scale to half the absolute step length times the velocity scale. A correction to the final velocity changes the integrated position by about $h\,\delta v/2$. An isolated simple turn retains full freedom to adjust the coordinate.

## Bifurcation continuation

A horizon-critical ray satisfies $P(r_h)=0$. A simple radial turn there can cross a bifurcation sphere. The patch covers exactly $E=0$, $aL=0$ at nondegenerate horizons. Near-zero values keep ordinary evolution.

For the selected horizon $r_h$ and other radial root $r_o$, write

$$
s_h=r_h^2+a^2,\qquad \kappa_h=\frac{r_h-1}{s_h},\qquad
\Omega_h=\frac a{s_h},\qquad \mathcal B=K+m^2r^2+f_r(r).
$$

Here $\mathcal B>0$, $R=-\Delta\mathcal B$, $v=dr/d\gamma$, and $f_r=0$ in vacuum. For null-chart sign $\sigma$ and $w=w_\sigma$, replace divergent $w_\sigma$ and longitude with

$$
\beta_h=\sigma\kappa_h w-\log|v|,\qquad \widetilde\psi=\psi_\sigma-\Omega_h w.
$$

For this exact family, $P=aL=0$, $w_\sigma^\prime=\sigma(r^2+a^2)v/\Delta$ and $v^\prime=-\partial_r(\Delta\mathcal B)/2$. Differentiation cancels the selected horizon factor, giving

$$
\frac{d\beta_h}{d\gamma}=-v\left[\frac{1-\kappa_h(r+r_h)}{r-r_o}+\frac{d\mathcal B/dr}{2\mathcal B}\right].
$$

The angular-vector system adds axial rate $-\sigma\Omega_h(r+r_h)v/(r-r_o)$. Both rates are finite at $r_h$. The nearest root selects the patch. Its overlap midpoint is a coordinate choice.

At a radial turn on that bifurcation surface the finite change of null-chart sign is

$$
\begin{aligned}
\beta_{h,\rm new}&=-\beta_h+2\kappa_h r-\left(1+\frac{r_o^2+a^2}{s_h}\right)\log|r-r_o|-\log\mathcal B,\\
\widetilde\psi_{\rm new}&=\widetilde\psi+2\sigma\Omega_h\left(r+2\log|r-r_o|\right).
\end{aligned}
$$

Outer bifurcation joins black/white-hole blocks of the same universe. Inner bifurcation joins black-hole $n$ to white-hole $n+1$. The inverse reverses the increment. CPU proper-time and GPU null flow use the same cancellation. Ordinary null coordinates can be recovered away from the sphere. Direct placement on it remains unsupported.

## Ordered events

A cubic Hermite step of length $h$ with scalar endpoints $a,b$ and rates $u,v$ has Bernstein coefficients

$$
a,\quad a+hu/3,\quad b-hv/3,\quad b.
$$

For the heated flow, add $Q t^2(1-t)^2$ to the Hermite cubic at step fraction $t$. This gives a [quartic continuous extension](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html) with the same endpoint values and slopes. The [shader](../../src/gpu/wgsl/geodesics/medium.wgsl) uses its own choice of weights $Q=h\sum_i d_i k_i$, with $d_7=0$. For the Dormand–Prince tableau $A$ and stage abscissas $c$, the order conditions are

$$
d^\top[\mathbf 1,c,c^2,Ac,c^3,c\odot(Ac),Ac^2,A^2c]
 =(0,0,0,0,1/4,1/8,1/12,1/24),
$$

where powers of $c$ act componentwise. Both the heated flow and the [vacuum step](#vacuum-taylor-step) use the quartic Bernstein coefficients

$$
a,\quad a+hu/4,\quad (a+b)/2+[h(u-v)+Q]/6,\quad b-hv/4,\quad b.
$$

In both cases the sign variations bound the number of interior zeros of the polynomial. The [event screen](../../src/gpu/wgsl/geodesics/events.wgsl) splits potentially ambiguous steps before bisection. It also keeps the direction's control polygon in an open hemisphere so the normalized dense direction exists. These tests constrain the interpolant. A poorly resolved step can still miss a feature of the exact path.

The GPU compares endpoint signs directly. Multiplying two tiny latitudes can produce zero even when both positions lie on the same side of the equator. For a boundary at $x_e$, interpolate the offsets $a-x_e$ and $b-x_e$ to keep the small residuals. Bisect the scalar polynomial 24 times, then evaluate the full state at the upper end of the final bracket. This bounds the fraction interval by $2^{-24}$ in exact arithmetic. It does not bound trajectory or rounding error. At an equatorial hit, test the two disk edges using the same relative interpolation.

1. Check the equator and radial velocity. In the heated medium check both edges of the annulus and, for a coplanar ray, the opaque disk edges.
2. In separated flow, clip the segment at a bracketed radial turn. Set the radial velocity to zero and correct a simple turn by $-F/F'$ before refreshing its derivative. Reject a correction beyond the local tolerance. The [spherical core](#spherical-singularity-and-turning-points) and bifurcation patches have separate rules. This separates radial legs before culling material. On the CPU, reintegrate shortened steps when refining a turn or finite endpoint.
3. Compare event fractions for the equator, coplanar disk entry, heating edges, signed infinity and singular boundaries. Use the active radial coordinate throughout. A separated ray may turn within one ulp of the disk edge. Retain the remainder in $1/r$ at launch and at each edge. Subtract the high and low terms of the two coordinates separately. Interpolate these signed distances at the equator or bisect them for coplanar entry. [WGSL reassociation](https://www.w3.org/TR/WGSL/#reassociation-and-fusion) can otherwise erase their signs. A radiating surface requires a valid emitter and a propagating photon of positive local frequency.
4. [Transfer](image-formation.md#path-and-material-sampling) runs up to the first boundary. If transmission rounds to zero earlier, retain the accumulated foreground and terminate for opacity.
5. Count equatorial crossings up to that point. Determine horizon departures from the current block, so ending one step on the horizon and starting the next there counts one transition. At an ordinary heating boundary change equations and keep tracing.

The capture mask has its own boundary condition at the outer horizon. Other views follow the [atlas](../physics/spacetime.md#analytic-extension-versus-implemented-atlas). At $a\ne0$ a ray can cross zero radius away from the ring. For $a=0$ the entire zero-radius set is singular. Simultaneous events and general horizon-critical motion remain difficult cases.

## Source exclusion and analytic endpoints

A [radial barrier](../../src/gpu/wgsl/geodesics/barriers.wgsl) can exclude both asymptotic skies and every emitting region. Let $s>0$ lie no farther out than the first disk edge, jet base or heated region. The launch radius and its representation in the integration chart must both lie strictly between $-s$ and $s$. Inside this band, the stationary plasma contribution $f_r$ is even and the vacuum case has $f_r=0$. For a massless ray,

$$
R(s)=P(s)^2-\Delta(s)[K+f_r(s)],\qquad
R(-s)=R(s)-4s[K+f_r(s)].
$$

A lower bound $K+f_r(s)\ge0$ and a strict upper bound $R(s)<0$ block passage through either end. This argument permits regular passage through $r=0$. A singularity encountered inside the band also contributes no light. The classifier tries a stationary point of the vacuum quartic and the outer edge of the search interval. It tests the sign independently at each candidate. In plasma it clears the positive denominator $s^2+r_0^2$ before computing the sign.

Near a double root the two terms in $R$ can agree to six or more decimal places. The sign test splits each number into a head with 12 significant bits and an interval for the remainder. Head products fit exactly in 24 bits. Adding heads at most 11 exponents apart leaves one bit for a carry. For a larger gap, move the smaller head into the remainder interval. The interval widens each rounded endpoint by one neighbor and covers possible flushing of subnormal values under [WGSL arithmetic](https://www.w3.org/TR/WGSL/#floating-point-accuracy).

The proof limits nonzero heads to magnitudes of at least $2^{-32}$ and its polynomial inputs to at most $2^{14}$, keeping the degree-eight evaluation in range. The search radius can stop short of a more distant source. Inputs outside the proof range and uncertain signs leave ordinary tracing active. The proof concerns the stored constants, including the low Carter term. It does not establish the accuracy of the launch or a final crossing count.

Exactly represented Schwarzschild and selected extremal horizon generators with zero reduced vacuum data can resolve as source-free below all sources. A single recorded position suffices because the reduced constants lose the generator's affine scale. The test requires exact zeros.

### Spherical singularity and turning points

For $a=0$ set $D=J^2+f_r$ and $J=|\mathbf J|$. The radial equation is

$$
R=E^2r^4-\Delta D,\qquad \Delta=r^2-2r+q^2.
$$

A strictly radial vacuum ray has $D=0$. Directed toward zero, it reaches the singularity in finite affine time and infinite Mino time. Below all sources the charged and disconnected branches continue analytically to $r=0$ in the regular null chart, counting any intervening inner horizon. The endpoint marks the boundary. No metric is evaluated there.

For $qJ\ne0$, $R(0)<0$ forces a turn before the singularity. The [Reissner–Nordström extension](https://arxiv.org/abs/1812.07705) can then lead to another exterior. The [stepper](../../src/gpu/wgsl/geodesics/step.wgsl) controls radius error relative to the size of the core, rescales the constraint by $D$ when needed and restores $R=0$ after clipping a simple turn. A failed or nonlocal Newton correction requests a shorter step.

For small charge, the gap between the turning radius $r_t$ and $r_-$ can be smaller than one ulp of $r_t$. At the turn, use $\Delta_t=E^2r_t^4/D$ instead of subtracting the two radii. The [chart change](../../src/gpu/wgsl/geodesics/atlas.wgsl) uses

$$
 I_t=\frac{2\log(r_+-r_t)-\log\Delta_t}{2\sqrt{1-q^2}},\qquad
 r_*(r_t)=r_t+2\log(r_+-r_t)+r_-^2 I_t .
$$

Even for $J=0$ a plasma can reflect a ray. In the source-free spherical core with a horizon, use $d\eta=|r|\,d\gamma$ to remove the common radial factor,

$$
\left(\frac{dr}{d\eta}\right)^2
= E^2 r^2-\Delta\,\frac{A_p}{r^2+r_0^2}.
$$

The [scaled flow](../../src/gpu/wgsl/geodesics/orbit.wgsl) enters at $|r|<1/4$ and returns to Mino time at $|r|\ge 1/2$. A step in this parameter cannot reach an exterior emitter. The positive-radius Schwarzschild branch uses the separate endpoint below.

### Final Schwarzschild arc

Inside $0<r<2$ the Schwarzschild radial polynomial is $R=E^2r^4+r(2-r)(J^2+f_r)$ with $J=|\mathbf J|$. An inward backward ray cannot turn. Once the ray is below all sources, its image response is known. The accepted states stop here.

A nonradial ray can still cross the equator. For inspection and the crossing map, advance the great circle through the remaining angle from radius $r_*$,

$$
\alpha=\int_0^{r_*}\frac{J\,dr}{\sqrt{R(r)}}
\le\int_0^{r_*}\frac{dr}{\sqrt{r(2-r)}}=\arccos(1-r_*)<\pi.
$$

The [vacuum bound](https://arxiv.org/abs/1406.6043) also holds for the nonnegative radial plasma term. The remaining arc can cross at most once. Test the sign of $n_z$ against $n_z\cos\alpha-(\mathbf J\times\mathbf n)_z\sin\alpha/J$. A ray starting on the equator already counted its arrival. A radial ray has no angular advance.

Set $r=r_*x^2$ to remove the square-root singularity at zero. Evaluate the integral with 96 midpoints in $0<t<1$ and $x=t^5/(t^5+(1-t)^5)$. The [quadrature](../../src/gpu/wgsl/geodesics/events.wgsl) concentrates nodes near both ends for small $J$ or small $E$. It scales $J,E$ and the plasma frequency together.

For the [path diagram](../design/experience.md#inspect-a-direction), let $\alpha(r)$ denote the same integral with upper limit $r$. The [inspector](../../src/gpu/wgsl/passes/image.wgsl) rotates the last direction backward through $\alpha(r_*)-\alpha(r)$ at 32 radii ending at zero. These are projected angles. They add no accepted states, times, material interactions or block transitions.

## Result semantics

| Code | Inspector kind | Geometric meaning                                           | Image treatment                                               |
| ---- | -------------- | ----------------------------------------------------------- | ------------------------------------------------------------- |
| 0    | `unresolved`   | Insufficient work, unsupported evolution or failed transfer | Missing weight                                                |
| 1    | `infinity`     | Signed infinity in a recorded source domain                 | Require positive source frequency and valid spectral transfer |
| 2    | `surface`      | First opaque disk hit                                       | Add attenuated surface emission to the foreground             |
| 3    | `singularity`  | Singular endpoint or applicable analytic termination        | Retain foreground light                                       |
| 4    | `source-free`  | Proven exclusion with the homogeneous boundary solution     | Resolved darkness                                             |
| 5    | `opacity`      | Transmission rounded to zero inside material                | Retain all light received up to that point                    |
| 6    | `horizon`      | Outer horizon in the capture mask                           | Captured direction                                            |

A geometric destination may still lack a usable spectrum. The [inspection record](../../src/gpu/optics/inspection.ts) stores accepted states and clipped endpoints. A source-free path may show only a finite prefix. The recording cap does not change the tracing budget.

## Arithmetic rules

Quantize shared inputs before comparing CPU and GPU results. WGSL optical arithmetic uses f32. The host and independent references use binary64 or higher precision. Verify formula changes against tolerances for the physical quantity they affect.

Guard divisions and roots before evaluation. WGSL `select` evaluates both arguments. Neither a NaN nor reaching the minimum step establishes a physical endpoint. See the [shader contracts](../engineering/shaders.md).
