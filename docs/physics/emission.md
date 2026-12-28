# Emission and source boundaries

A ray can collect light from a volume before it reaches a surface, an asymptotic sky or a singularity. [Transport](transport.md) determines how much reaches the detector. The matter is prescribed on a [fixed Kerr–Newman spacetime](spacetime.md). It does not evolve through fluid dynamics.

## Source boundaries

The [atlas](spacetime.md#analytic-extension-versus-implemented-atlas) determines which events can communicate. Ordinary horizon crossings change the block. The outer horizon serves as an endpoint in the dedicated [capture mask](spacetime.md#vacuum-critical-curve).

- At signed infinity the sky direction is $\operatorname{sign}(r)\boldsymbol n$. A future photon has positive source frequency $\eta E$, where $\eta$ is the stationary block's time orientation. A finite outer radius cannot supply this limiting direction.
- Universe 0 on side $+1$ is illuminated. **Other exteriors** scales sky and jet intensity and disk thermal flux on the opposite side and in other stationary copies. The default is zero. **Between horizons** uses 40%. Disk extinction remains active. Horizonless and disconnected components have their own illuminated skies.
- The homogeneous solution on a proven source-free trapped characteristic is zero. A [radial barrier](../numerics/geodesics.md) can establish exclusion. Exhausting a work budget leaves missing weight.

## Disk visibility

Let $r_{\rm in}$ denote the inner radius of the circular profile and $r_{\rm edge}$ the innermost emitting radius. They coincide except for a [plunging surface](#plunging-surface), where $r_{\rm edge}<r_{\rm in}=r_{\rm ISCO}$.

An opaque annulus has two equatorial faces. The first transverse crossing in $[r_{\rm edge},r_{\rm out}]$ is a hit. A ray that crosses the central hole can still meet the disk later. An exactly coplanar incoming ray hits the first radial edge. Near-coplanar rays use the transverse crossing test.

[Scene preparation](../../src/scene/preparation.ts) rejects detector placement on the equatorial annulus. Only **Prescribed temperature** with positive thickness uses volume transfer. All other disks are opaque surfaces.

## Neutral circular emitter

For radius $r>q^2$, orbital orientation $s=\pm1$ and time orientation $\eta=\pm1$, write $u=\sqrt{r-q^2}$. The neutral [circular velocity](../../src/physics/circular-orbits.ts) follows from radial force balance,

$$
\partial_rg_{tt}+2\Omega_s\partial_rg_{t\phi}+\Omega_s^2\partial_rg_{\phi\phi}=0,\qquad
\Omega_s=\frac{su}{r^2+sa u}.
$$

The emitter has four-velocity

$$
u_{\rm em}=\eta\widehat u^t(\partial_t+\Omega_s\partial_\phi),\qquad
\widehat u^t=[-(g_{tt}+2\Omega_s g_{t\phi}+\Omega_s^2 g_{\phi\phi})]^{-1/2}.
$$

Require $\Delta>0$ and a timelike orbit. The disk uses $s=+1$, prograde for positive spin and retrograde for negative spin. The block chooses $\eta$ independently. See [Pugliese, Quevedo and Ruffini](https://arxiv.org/abs/1303.6250).

For specific constants $\varepsilon=-u_t$ and $\ell=u_\phi$ held fixed, define

$$
\mathcal R_m=[\varepsilon(r^2+a^2)-a\ell]^2-\Delta[r^2+(\ell-a\varepsilon)^2].
$$

Circular orbits satisfy $\mathcal R_m=\mathcal R_m'=0$. Put $h=u-sa$ and $D=\Delta-h^2$. On the timelike branch $D>0$,

$$
\mathcal R_m''=-2\frac{r\Delta-4u^2 h^2}{D}.
$$

Negative curvature means radial stability. **Follow ISCO** uses the timelike marginal orbit on the branch connected to large radius. [Scene preparation](../../src/scene/preparation.ts) rounds that radius outward for the GPU. A fixed inner radius below it rejects the edit. The outer edge stays fixed in both modes.

### Extremal inner edges

At $a^2+q^2=1$ set $b=sa$ and $z=u+b$. Then $r=1+z(z-2b)$ and the stability numerator factors as

$$
r\Delta-4u^2h^2=h^3(z^3-3z+2b).
$$

The largest cubic root $z=2\cos[\arccos(-b)/3]$ gives a timelike exterior orbit when $b<1/\sqrt2$. For the adopted orientation this gives $4\,M$ in extremal Reissner–Nordström and $9\,M$ in Kerr with $a=-1$. See [Ulbricht and Meinel, section 5](https://arxiv.org/pdf/1503.01973#page=4).

For $b\ge 1/\sqrt2$ the limiting radius is $1\,M$. The horizon generator is null. A [limiting Boyer–Lindquist radius](https://arxiv.org/abs/1107.5081) does not supply a timelike emitter there. Use a fixed edge outside the horizon. Horizonless scenes also require a fixed annulus. When no disk input is given, these two cases default to $16$–$32\,M$. The profile checks sampled orbits and flux and makes no claim about continuous stability on other branches.

## Disk emission

For zero inner torque, the dimensionless flux from one face follows [Page and Thorne, equations 11b–12](https://articles.adsabs.harvard.edu/pdf/1974ApJ...191..499P). Evaluate the orbit constants with $\eta=+1$. Primes denote radial derivatives.

$$
\widehat F(r)=-\frac{\Omega'(r)}{4\pi r[\varepsilon(r)-\Omega(r)\ell(r)]^2}
\int_{r_{\rm in}}^r[\varepsilon(x)-\Omega(x)\ell(x)]\ell'(x)\,dx.
$$

The factor $r$ is the reduced determinant in proper vertical height. The full Boyer–Lindquist determinant is $-\Sigma^2\sin^2\theta$. The [radial quadrature](../../src/physics/disk.ts) uses $(\varepsilon-\Omega\ell)\ell'=-\mathcal R_m''/(4ru)$ on the selected branch. This keeps the stability zero at the ISCO. The ordinary circular disks share the normalized radial temperature $(\widehat F/\max\widehat F)^{1/4}$.

### Steady surface

Choose a mass in nominal solar masses and a rest-mass accretion rate $\dot M$ in kg/s. The [IAU nominal solar mass parameter](https://arxiv.org/abs/1510.07674) sets $r_g=GM/c^2$. In SI units,

$$
F_{\rm face}=\frac{\dot M c^2}{r_g^2}\widehat F,\qquad
T_{\rm eff}=\left(\frac{F_{\rm face}}{\sigma_{\rm SB}}\right)^{1/4}.
$$

The steady surface is smooth and opaque. At fixed dimensionless radii, $T_{\rm eff}\propto(\dot M/M^2)^{1/4}$. For example, a Schwarzschild annulus at $6$–$14\,M$ with $M=10\,M_\odot$ and $\dot M=10^{14}$ kg/s peaks near $1.78\times10^6$ K. The **Steady disk** preset instead uses $10^{10}\,M_\odot$, $\dot M=10^{22}$ kg/s, $a=0.5$, $q=0.25$ and an ISCO-to-$24\,M$ annulus. Its peak near 7623 K puts much of the signal in the visible band.

The color correction factor is one. The model omits plunging emission and returning-radiation heating. The image covers only the selected spectral band.

### Adjustable temperature and thickness

The temperature control sets the unperturbed peak between 1000 and 30000 K. The local structure can raise or lower this value. For $x=(r-r_{\rm in})/(r_{\rm out}-r_{\rm in})$ in $(0,1)$ use $e(x)=\sqrt{27x/4}(1-x)$ and set it to zero outside. The coordinate scale height is $H=h_0 r e(x)$. The unperturbed optical-depth profile is $\tau_0 N e(x)^2(r_{\rm in}/r)^2$. For $b=(r_{\rm out}-r_{\rm in})/r_{\rm in}$ its unit-peak normalization is

$$
x_*=\frac{2}{3+b+\sqrt{(3+b)^2+4b}},\qquad
N=\frac{(1+bx_*)^2}{e(x_*)^2}.
$$

The [clouds](../../src/gpu/wgsl/imaging/structure.wgsl) carry two correlated signals. Write $C=(C_x,C_y)$ and $F=(F_x,F_y)$ for the broad and fine fields after blending two generations. For effective strength $s_c$ and blend fraction $b$, set $A=s_c\sqrt{26/35}/\sqrt{(1-b)^2+b^2}$. The numerator preserves the cycle average of the squared weights. This reduces periodic changes in contrast as generations overlap. Use

$$
\ln D_c=2.4A(C_x+F_x),\qquad
\ln(T/T_0)=A(0.17C_y-0.07C_x+0.4F_x+0.56F_y).
$$

Density and heating share some fine structure. The broad temperature pattern rotates at $\Omega/2$ and the fine pattern at $\Omega$, both evaluated at the [retarded emission event](../numerics/image-formation.md#source-clocks). Different pattern and fluid speeds occur in [simulated black hole images](https://arxiv.org/abs/2304.03826). The speed ratio and amplitudes here are illustrative. The strength fades near the axis where longitude is undefined.

For $z=r\cos\theta$, displacement $\delta z=0.6s_c C_x H$ and width $H_c=(1+0.4s_c C_x)H$, let $G=\exp[-(z-\delta z)^2/(2H_c^2)]$. Use

$$
\alpha_{\rm em}(r,z)=\frac{\tau_0N e(x)^2(r_{\rm in}/r)^2D_c}{\sqrt{2\pi}H_c}G,\qquad
T_0^4=T_{\rm radial}^4[1-\tfrac12 s(1-G)].
$$

The configured structure strength $s$ also sets how much cooler the skin is than the midplane. At $s=0$ the smooth Gaussian has the stated column in $dz$ before truncation at $|z|=(4.5+2.4s)H$. Structure varies with height, so the integrated depth changes. Coordinate height differs from proper height away from the midplane. At finite height the equatorial angular velocity generally requires acceleration. The [Milne angular law](transport.md#polarization) is a local closure in vacuum. Multiple scattering is absent.

### Plunging surface

**Inside the ISCO** extends an opaque disk into a Kerr inflow. It requires vacuum, $q=0$, $|a|\le0.998$ and **Follow ISCO**. Let $r_i$ be the ISCO radius. The photosphere ends at $r_{\rm edge}=r_++0.05(r_i-r_+)$, leaving a finite gap to the horizon.

For $r\ge r_i$ add $0.03\,\ell_i/\widehat u_i^t$ to the integral in the [flux law](#disk-emission). The cutoff, stress coefficient and drift are model choices. Inside the ISCO the radial velocity follows [Mummery and Balbus, equation 14](https://arxiv.org/pdf/2209.03579#page=2) with an added drift that keeps the speed finite and nonzero at the junction. For $x=r_i/r$ and $\epsilon=0.02$,

$$
u^r=-\sqrt{\frac{2}{3r_i}}
\begin{cases}
(x-1)^{3/2}+\epsilon & x>1,\\
\epsilon\sqrt{x} & x\le1.
\end{cases}
$$

Use $A=\ell-a\varepsilon$ of the positive-time circular orbit outside and $A=r_i/\sqrt3$ inside. Solve the timelike mass shell with $P=\sqrt{(r^2 u^r)^2+\Delta(r^2+A^2)}$. The emitter constants satisfy $-u_t=\eta(P+aA)/r^2$ and $u_\phi+a u_t=\eta A$. Finite drift changes the energy and angular momentum from their geodesic values. The [surface shader](../../src/gpu/wgsl/imaging/surface.wgsl) contracts the full velocity with the photon momentum, including the radial term.

Inside the ISCO assume adiabatic inflow dominated by gas pressure, with electron scattering dominating the opacity. For temperature $T_i$ at the ISCO, [Mummery et al., equation A34](https://arxiv.org/pdf/2405.09175#page=18) gives

$$
T_{\rm radial}=T_i\,x^{5/4}\left[1+(x-1)^{3/2}/\epsilon\right]^{-1/4}.
$$

Transport the structured ISCO temperature contrast along [infalling streamlines](../../src/physics/plunge.ts) using the time and longitude at which the gas crossed $r_i$. The flow assumes an optically thick surface throughout. It includes neither a self-consistent stress solution nor ray heating of the disk.

### Orbiting flare

**Light echo** puts a single pulse on the far side of an opaque annulus. Let $r_0$ be the midpoint of the annulus, $\sigma_r=\min(0.07r_0,(r_{\rm out}-r_{\rm in})/6)$ and $w,\psi$ the ingoing time and longitude. The pulse peaks at $w=0$, $r=r_0$, $\psi=\pi$. Its angular distance $d$ is the chord on the unit circle from $\pi+\Omega(r)w$. With the peak temperature set to one and $B=0.3(\widehat F/\max\widehat F)^{1/4}$, the [flare law](../../src/gpu/wgsl/imaging/surface.wgsl) is

$$
T^4=B^4+(1-B^4)\exp\!\left[-\tfrac12\left(
\frac{w^2}{(0.15r_0)^2}+\frac{(r-r_0)^2}{\sigma_r^2}+\frac{d^2}{0.07^2}\right)\right].
$$

Beyond twelve time widths only the background remains. Each ray sees the pulse at its own emission event. [Different light paths](https://arxiv.org/abs/1910.12873) give separate arrival times. Disk occultation still applies.

## Prescribed jets

The optional bipolar outflow launches outside the outer horizon when one exists. Write $s=|z|/r_{\rm out}$ using the jet's own outer radius. The nominal cylindrical width is

$$
w(z)=r_{\rm out}\tan\theta_{\rm out}\,s^{0.6}
\left(\frac{1+16s^2}{17}\right)^{0.2}.
$$

The launch plane is $|z|=z_{\rm base}$ and the outer cutoff is at oblate radius $r_{\rm out}$. The displaced axis stays within $0.13w$ of the rotation axis. The profile vanishes at $1.35w$ from the displaced axis, so a cylindrical radius of $1.5w$ bounds the support. As $w/|z|$ decreases, the [widest enclosing cone](../../src/physics/jet.ts) occurs at launch.

The transition from nearly parabolic to nearly conical streamlines is inspired by [Asada and Nakamura](https://arxiv.org/abs/1110.1793). A circular zero-angular-momentum observer is boosted along the poloidal tangent at fixed cylindrical radius divided by $w$. For this ratio $\xi$ the local speed is $\beta_0(0.65+0.35e^{-4\xi^2})$. The [source field](../../src/gpu/wgsl/imaging/jet.wgsl) prescribes a faster diffuse core, a slower bright sheath, helical displacement and advected knots. Its inverse-area dilution $[w(z_{\rm base})/w(z)]^2$ includes launch, outer and transverse tapers. It does not solve jet launching or relativistic continuity.

### Synchrotron spectrum

Let $\rho=n/n_0$ be the local relativistic-electron density relative to the jet control. Use a tangled field $B=B_0\sqrt\rho$. For pitch angle $\alpha$ and cyclotron frequency $\nu_B$, the critical frequency is $\tfrac32\nu_B\gamma^2\sin\alpha$. The [spectral table](../../src/physics/synchrotron.ts) integrates the kernel $F(v)=v\int_v^\infty K_{5/3}(t)\,dt$ over the isotropic pitch distribution and electrons. See [Dexter, appendix A2](https://arxiv.org/pdf/1602.03184) and the [Crusius–Schlickeiser pitch average](https://arxiv.org/pdf/astro-ph/0203040#page=10).

Visible light uses a local cooling break. Equate the [isotropic synchrotron cooling time](https://arxiv.org/pdf/1202.5949#page=59) to one light crossing of the local width, $t_w=w(z)r_g/c$. With $B$ in gauss and $t_w$ in seconds, put $b=\gamma_{\min}/\gamma_b=\min(1,t_w B^2\gamma_{\min}/(7.75\times10^8))$. Preserve the electron count above $\gamma_{\min}$,

$$
\frac{dn}{d\gamma}=\frac{2n\gamma_{\min}^2}{1-b^2/3}\gamma^{-3}\min(1,\gamma_b/\gamma).
$$

This broken power law approximates continuous injection locally. It omits the cooling history along a streamline. For emitted frequency $\nu_e=\varepsilon_e\nu_o$ define $x=\nu_e/(\tfrac32\nu_B\gamma_{\min}^2)$. The [integrated spectrum](../numerics/image-formation.md#synchrotron-quadrature) rises as $\nu_e^{1/3}$ and falls as $\nu_e^{-3/2}$ above both breaks. The affine emissivity scales as $\rho^{3/2}/\varepsilon_e^2$ times this shape and the dimensional normalization. The path length uses the same $r_g$ as the disk.

The tangled field gives zero net polarization. Disk opacity attenuates jet light in path order. The [narrowband prescription](plasma.md#jet-prescription) retains the unbroken index 3 with refractive suppression. Both versions assume optically thin jet emission.

## Distant sky

The [HYG 4.4 subset](../../NOTICE.md#hyg-star-catalogue) supplies 108,067 sources with $m_V\le10$. In J2000 equatorial coordinates, $+x$ points to zero right ascension at the equator and $+z$ to the north celestial pole. The fixed backdrop omits parallax, proper motion, extinction correction and variability.

[Ballesteros, equation 14](https://arxiv.org/abs/1201.1809) maps $b=B-V$ to a blackbody proxy,

$$
T(b)=4600\,\mathrm K\left(\frac1{0.92b+1.7}+\frac1{0.92b+0.62}\right).
$$

Missing colors use 6500 K. The artistic flux scale $F_Y=4\times10^{-5}10^{-0.4m_V}$ approximates relative CIE Y by relative V flux. Store amplitude $F_Y/[Y(T)/Y(6500)]$ alongside temperature.

The synthetic Galactic band uses blackbody populations at 4500, 6500 and 12000 K. Its pole follows the [J2000 Galactic orientation](https://docs.astropy.org/en/stable/_modules/astropy/coordinates/builtin_frames/galactic.html). The GPU generates 256-pixel cube faces and solid-angle-weighted mipmaps. Brightness and dust are prescribed.

[Stellar filtering](../numerics/sky.md) uses a 0.65-pixel Gaussian detector response and a $10^{-6}$ radian source width. These regularize the images. The [Schwarzschild lens map](../numerics/stellar-lens.md) evaluates frequency and area for each projected stellar image. Local footprints in other views use the receiving ray's frequency. Sky brightness scales stars and diffuse light together. The plasma preview uses diffuse light alone.
