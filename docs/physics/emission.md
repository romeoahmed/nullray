# Emission and source boundaries

A ray can collect light from a volume before it reaches a surface, an asymptotic sky or a singularity. [Transport](transport.md) determines how much reaches the detector. The matter is prescribed on a [fixed Kerr–Newman spacetime](spacetime.md). It does not evolve through fluid dynamics.

## Source boundaries

The [atlas](spacetime.md#analytic-extension-versus-implemented-atlas) determines which events can communicate. Ordinary horizon crossings change the block. The outer horizon serves as an endpoint in the dedicated [capture mask](spacetime.md#vacuum-critical-curve).

- At signed infinity the sky direction is $\operatorname{sign}(r)\boldsymbol n$. A future photon has positive source frequency $\eta E$, where $\eta$ is the stationary block's time orientation. A finite outer radius cannot supply this limiting direction.
- Universe 0 on side $+1$ is illuminated. **Other exteriors** scales sky and jet intensity and disk thermal flux on the opposite side and in other stationary copies. The default is zero. **Between horizons** uses 40%. Disk extinction remains active. Horizonless and disconnected components have their own illuminated skies.
- The homogeneous solution on a proven source-free trapped characteristic is zero. A [radial barrier](../numerics/geodesics.md) can establish exclusion. Exhausting a work budget leaves missing weight.

## Disk visibility

An opaque annulus has two equatorial faces. The first transverse crossing in $[r_{\rm in},r_{\rm out}]$ is a hit. A ray that crosses the central hole can still meet the disk later. An exactly coplanar incoming ray hits the first radial edge. Near-coplanar rays use the transverse crossing test.

[Scene preparation](../../src/scene/preparation.ts) rejects detector placement on the equatorial annulus. Only **Prescribed temperature** with positive thickness uses volume transfer. At zero thickness or in **Steady thin disk** mode, the surface is opaque regardless of the optical-depth setting.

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

The dimensionless flux from one face uses the zero-inner-torque conservation law of [Page and Thorne, equations 11b–12](https://articles.adsabs.harvard.edu/pdf/1974ApJ...191..499P). Evaluate the orbit constants with $\eta=+1$. Primes denote radial derivatives.

$$
\widehat F(r)=-\frac{\Omega'(r)}{4\pi r[\varepsilon(r)-\Omega(r)\ell(r)]^2}
\int_{r_{\rm in}}^r[\varepsilon(x)-\Omega(x)\ell(x)]\ell'(x)\,dx.
$$

The factor $r$ is the reduced determinant in proper vertical height. The full Boyer–Lindquist determinant is $-\Sigma^2\sin^2\theta$. The [radial quadrature](../../src/physics/disk.ts) uses $(\varepsilon-\Omega\ell)\ell'=-\mathcal R_m''/(4ru)$ on the selected branch. This keeps the stability zero at the ISCO. Both disk modes share the normalized radial temperature $(\widehat F/\max\widehat F)^{1/4}$.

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

For structure strength $s_c$, cloud field $C$ and fine field $f$, the density multiplier is $D_c=\exp[6s_c(0.5C+0.5f)]$. Temperature is multiplied by $\exp[0.9s_c(0.2C+0.8f)]$. With $z=r\cos\theta$, displacement $\delta z=0.6s_cCH$ and width $H_c=(1+0.4s_cC)H$, the extinction coefficient is

$$
\alpha_{\rm em}(r,z)=\frac{\tau_0N e(x)^2(r_{\rm in}/r)^2D_c}{\sqrt{2\pi}H_c}
 \exp\left[-\frac{(z-\delta z)^2}{2H_c^2}\right].
$$

The smooth Gaussian has the stated column in $dz$ before truncation at $|z|=(4.5+2.4s_c)H$. Structure varies with height, so the integrated depth changes. Coordinate height also differs from proper height away from the midplane.

[Clouds](../../src/gpu/wgsl/imaging/structure.wgsl) shear at the local $\Omega$ in ingoing longitude and null time at emission. Two cohorts blend over two inner-edge orbital periods. The angular variations fade near the axis where longitude becomes undefined. At finite height the equatorial angular velocity generally requires acceleration. The [Milne angular law](transport.md#polarization) is a local closure in vacuum. Multiple scattering is absent.

## Prescribed jets

The optional bipolar outflow launches outside the outer horizon when one exists. Write $s=|z|/r_{\rm out}$ using the jet's own outer radius. The nominal cylindrical width is

$$
w(z)=r_{\rm out}\tan\theta_{\rm out}\,s^{0.6}
\left(\frac{1+16s^2}{17}\right)^{0.2}.
$$

The launch plane is $|z|=z_{\rm base}$ and the outer cutoff is at oblate radius $r_{\rm out}$. The displaced axis stays within $0.13w$ of the rotation axis. The profile vanishes at $1.35w$ from the displaced axis, so a cylindrical radius of $1.5w$ bounds the support. As $w/|z|$ decreases, the [widest enclosing cone](../../src/physics/jet.ts) occurs at launch.

The transition from nearly parabolic to nearly conical streamlines is inspired by [Asada and Nakamura](https://arxiv.org/abs/1110.1793). A circular zero-angular-momentum observer is boosted along the poloidal tangent at fixed cylindrical radius divided by $w$. For this ratio $\xi$ the local speed is $\beta_0(0.65+0.35e^{-4\xi^2})$. The [source field](../../src/gpu/wgsl/imaging/jet.wgsl) prescribes a faster diffuse core, a slower bright sheath, helical displacement and advected knots. Its inverse-area dilution $[w(z_{\rm base})/w(z)]^2$ includes launch, outer and transverse tapers. It does not solve jet launching or relativistic continuity.

### Synchrotron spectrum

Let $\rho=n/n_0$ be the local relativistic-electron density relative to the jet control. Use a tangled field of strength $B=B_0\sqrt\rho$ and $dn/d\gamma=2n\gamma_{\min}^2\gamma^{-3}$ for $\gamma\ge\gamma_{\min}$. For pitch angle $\alpha$ and cyclotron frequency $\nu_B$, the critical frequency is $\tfrac32\nu_B\gamma^2\sin\alpha$. The [spectral table](../../src/physics/synchrotron.ts) integrates the kernel $F(v)=v\int_v^\infty K_{5/3}(t)\,dt$ over the isotropic pitch distribution and electrons. See [Dexter, appendix A2](https://arxiv.org/pdf/1602.03184) and the [Crusius–Schlickeiser pitch average](https://arxiv.org/pdf/astro-ph/0203040#page=10).

For emitted frequency $\nu_e=\varepsilon_e\nu_o$ define $x=\nu_e/(\tfrac32\nu_B\gamma_{\min}^2)$. If $R(v)$ is the unit-area pitch average, the vacuum shape is $x^{-1}\int_0^xR(v)\,dv$. It approaches $\nu_e^{1/3}$ and $\nu_e^{-1}$ on the low and high sides. The affine emissivity scales as $\rho^{3/2}/\varepsilon_e^2$ times this shape and the dimensional normalization. The path length uses the same $r_g$ as the disk.

The tangled field gives zero net polarization. Disk opacity attenuates jet light in path order. The [narrowband prescription](plasma.md#jet-prescription) adds refractive suppression. Both versions assume optically thin jet emission.

## Distant sky

The [HYG 4.4 subset](../../NOTICE.md#hyg-star-catalogue) supplies 108,067 sources with $m_V\le10$. In J2000 equatorial coordinates, $+x$ points to zero right ascension at the equator and $+z$ to the north celestial pole. The fixed backdrop omits parallax, proper motion, extinction correction and variability.

[Ballesteros, equation 14](https://arxiv.org/abs/1201.1809) maps $b=B-V$ to a blackbody proxy,

$$
T(b)=4600\,\mathrm K\left(\frac1{0.92b+1.7}+\frac1{0.92b+0.62}\right).
$$

Missing colors use 6500 K. The artistic flux scale $F_Y=4\times10^{-5}10^{-0.4m_V}$ approximates relative CIE Y by relative V flux. Store amplitude $F_Y/[Y(T)/Y(6500)]$ alongside temperature.

The synthetic Galactic band uses blackbody populations at 4500, 6500 and 12000 K. Its pole follows the [J2000 Galactic orientation](https://docs.astropy.org/en/stable/_modules/astropy/coordinates/builtin_frames/galactic.html). The GPU generates 256-pixel cube faces and solid-angle-weighted mipmaps. Brightness and dust are prescribed.

[Stellar filtering](../numerics/sky.md) uses a 0.65-pixel Gaussian detector response and a $10^{-6}$ radian source width. These regularize the images. The [Schwarzschild lens map](../numerics/stellar-lens.md) evaluates frequency and area for each projected stellar image. Local footprints in other views use the receiving ray's frequency. Sky brightness scales stars and diffuse light together. The plasma preview uses diffuse light alone.
