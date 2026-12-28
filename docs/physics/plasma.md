# Narrowband plasma refraction

**Thermal refraction** follows one detector frequency through a prescribed cold, unmagnetized plasma. Heating reduces the electron density at fixed pressure. The image is a monochrome brightness preview. The propagating medium and the emitting disk and jet are separate prescriptions.

## Normalized Hamiltonian

Divide the future photon momentum by the detector angular frequency $\omega_o=2\pi\nu_o$. With $\chi=\omega_p^2/\omega_o^2$, the ray Hamiltonian and equations of motion in the rescaled affine parameter $\lambda$ are

$$
\mathcal H=\tfrac12(g^{\mu\nu}p_\mu p_\nu+\chi)=0,\qquad
\frac{dx^\mu}{d\lambda}=g^{\mu\nu}p_\nu,\qquad
\frac{dp_\mu}{d\lambda}=-\tfrac12(\partial_\mu g^{\alpha\beta})p_\alpha p_\beta
 -\tfrac12\partial_\mu\chi.
$$

[Perlick and Tsupko, sections II–III](https://arxiv.org/pdf/1702.08768) give the Kerr dispersion and separability conditions. The radial substitution of Kerr–Newman $\Delta$ leaves the separation below intact. Nullray uses [future momentum with backward integration](observers.md#camera-rays). The detector looks along $\boldsymbol\ell$ and launches

$$
p_o^\mu=u_o^\mu-\sqrt{1-\chi_o}\,\ell^i e_{(i)}^\mu,\qquad 0\le\chi_o<1.
$$

At any event, an observer with velocity $u$ measures frequency $\varepsilon=-p\cdot u$ in detector units. The squared refractive index is $\mathfrak n^2=1-\chi/\varepsilon^2$. The actual cutoff depends on both the local plasma and the measuring frame.

## Separable background

The [density profile](../../src/physics/plasma.ts) has scale $n_0$ in cm⁻³ and radius $r_0$ in $r_g$. The equatorial density at $r_0$ is $n_0/2$.

$$
n_{\rm el}=n_0\frac{r_0^2r^2}{\Sigma(r^2+r_0^2)},\qquad
\chi_{\rm bg}=\frac{f_r(r)}{\Sigma},\qquad
f_r=A_p\frac{r^2}{r^2+r_0^2},\qquad
A_p=\frac{(10^6 n_0)e^2 r_0^2}{4\pi^2\epsilon_0 m_e\nu_o^2}.
$$

The factor $10^6$ converts the density to m⁻³. The constants follow [CODATA 2022](https://physics.nist.gov/cuu/Constants/). The profile is even in $r$ and falls as $r^{-2}$. Outside the heated interval, $E,L,\mathcal C$ are constant and

$$
R=P^2-\Delta(K+f_r),\qquad
\Theta=\mathcal C+a^2E^2\cos^2\theta-L^2\cot^2\theta.
$$

The radial acceleration includes the derivative of $f_r$. The neutral observer follows the same worldline as in vacuum.

In Schwarzschild geometry, a radial turn at $r>2$ satisfies

$$
K=H(r),\qquad H(r)=\frac{E^2r^3}{r-2}-f_r(r).
$$

A minimum of $H$ gives an unstable circular ray. This is the [static spherical orbit condition](https://arxiv.org/pdf/1507.04217#page=4) in detector units. For $E=1$, $A_p=100$ and $r_0=8$, the minimum at $r=4$ gives $K=12$. The [critical-orbit test](../../tests/gpu/critical.test.ts) varies $\mathcal C$ by one f32 spacing on either side while keeping $L=1$.

## Heated annulus

Inside $r_0<r<3r_0$ use ingoing longitude $\psi_+$ and null time $w_+$, even in the outgoing integration chart. Define

$$
s=\frac{r-r_0}{2r_0},\qquad W(s)=64s^3(1-s)^3,\qquad
\omega_h=\frac{1.5}{r_0^{3/2}},
$$

$$
f=\tfrac12[1+\sin^6\theta\cos(6\psi_+-\omega_h w_+ + 2\pi s)],\qquad
\frac{T}{T_0}=1+c_hWf,\qquad \chi=\frac{\chi_{\rm bg}}{1+c_hWf}.
$$

Here $T_0=10^5\,\mathrm K$ and $0\le c_h\le9$. The window and its first two derivatives vanish at the edges. The pattern rotates at $\omega_h/6$. [Validation](../../src/scene/plasma.ts) requires the whole annulus to lie outside the ergoregion and applies a conservative bound on the pattern speed.

In a chart of sign $\epsilon$, the radial derivative of the cosine argument at fixed $(w_\epsilon,\psi_\epsilon)$ is

$$
\frac{2\pi}{r_{\rm out}-r_{\rm in}}+
(1-\epsilon)\frac{6a-\omega_h(r^2+a^2)}{\Delta}.
$$

Here $r_{\rm in},r_{\rm out}$ denote the two heating edges. The [step controller](../../src/gpu/wgsl/geodesics/trace.wgsl) uses the active chart sign. The radial force below holds Boyer–Lindquist time and longitude fixed, which amounts to setting $\epsilon=0$ in this derivative.

### Propagation throughout playback

At a fixed detector position the minimum of the cosine gives the maximum cutoff over a full period,

$$
\chi_{\max}=\frac{\chi_{\rm bg}}{1+\tfrac12 c_h W(s)(1-\sin^6\theta)}.
$$

[Scene preparation](../../src/scene/plasma.ts) requires this maximum to round below one, using the same quantized profile and window edges as the GPU. Outside the annulus it checks $\chi_{\rm bg}$. A new observer endpoint needs a new check.
The [launch calculation](../../src/physics/plasma.ts) writes the temperature ratio $D=T/T_0$ as its minimum plus $c_h W \sin^6\theta\cos^2(\Phi/2)$, where $\Phi$ is the full phase in $f$. This keeps $D$ above or at the bound through a rotation. The host evaluates $(D-\chi_{\rm bg})/D$ in binary64 before rounding the squared index to f32. Rounding the cutoff first can erase the last propagating directions. The [image and ray inspector](../../src/gpu/wgsl/passes/image.wgsl) use that same index and effective radial amplitude $A_p/D$ at launch.

### A conserved combination

$E$, $L$ and the Carter data can change across the annulus. A shift in $w_+$ by $\delta$ together with a shift in $\psi_+$ by $\omega_h\delta/6$ preserves both the metric and the pattern. Contracting the canonical momentum with this symmetry generator gives the negative of

$$
\mathcal J=E-\frac{\omega_h}{6}L.
$$

The [heated flow](../../src/gpu/wgsl/geodesics/medium.wgsl) recovers $E=\mathcal J+\Omega J_z$ at each stage, with $\Omega=\omega_h/6$. On exit it reconstructs the separated constants. The [independent reference](../../tests/reference/heated.ts) evolves energy and angular momentum separately.

### Hamiltonian in the annulus

Use the [angular vectors](../numerics/geodesics.md#pole-free-angular-motion) $\boldsymbol n,\boldsymbol J$ of the active null chart. Write $\boldsymbol t=\boldsymbol e_z-n_z\boldsymbol n$, $\boldsymbol\eta=\boldsymbol J-aE\boldsymbol t$ and $F=\Sigma\chi=f_r/(1+c_hWf)$. Throughout the annulus $\Delta>0$. Rescale the Boyer–Lindquist radial momentum and multiply the Hamiltonian by $\Sigma$ to evolve on the constraint in Mino time,

$$
u=\sqrt\Delta\,p_r^{\rm BL},\qquad d=\frac{P}{\sqrt\Delta},\qquad
2\Sigma\mathcal H=u^2+|\boldsymbol\eta|^2+F-d^2=0.
$$

Hamilton's equations give

$$
\begin{aligned}
r'&=\sqrt\Delta\,u,\\
u'&=d\left(2rE-\frac{(r-1)P}{\Delta}\right)
 -\tfrac12\sqrt\Delta\,\partial_r F\big|_{t,\theta,\phi},\\
\boldsymbol J'&=a^2E^2 n_z(\boldsymbol n\times\boldsymbol e_z)
 +\varpi\boldsymbol e_z\times\boldsymbol J
 -\tfrac12\boldsymbol n\times\nabla_{\boldsymbol n} F.
\end{aligned}
$$

Use the same $\boldsymbol n'$ and $w_\epsilon'$ as in separated motion, with $\varpi=a[(P+\epsilon r')/\Delta-E]$. The angular gradient holds $r,w_\epsilon$ fixed. Writing the oscillating term as the real part of $(n_x+i n_y)^6$ times a phase factor gives a finite torque on the axis. The [momentum correction](../numerics/geodesics.md#heated-momentum-constraint) respects both the helical symmetry and the tangency of $\boldsymbol J$.

## Radiation preview and limits

For two transverse modes with this isotropic dispersion, $I_\nu=(2h\nu^3/c^2)\mathfrak n^2 f_{\rm occ}$. Collisionless propagation preserves the occupation $f_{\rm occ}$, hence $I_\nu/(\nu^3\mathfrak n^2)$. See [Broderick and Blandford](https://arxiv.org/pdf/astro-ph/0311360) for the more general occupation-number treatment.

### Thermal sources

At a propagating surface use $I_{\nu,e}=\mathfrak n_e^2 B_\nu(T)$. With $g=1/\varepsilon_e$ the detector receives $\mathfrak n_o^2 B_{\nu_o}(gT)$. The [narrowband shader](../../src/gpu/wgsl/imaging/transfer.wgsl) expresses this in Rayleigh–Jeans brightness temperature relative to 6500 K,

$$
\frac{T_b}{6500\,\mathrm K}
=\frac{\mathfrak n_o^2}{6500\,\mathrm K}
 \frac{T_q}{\exp[T_q/(gT)]-1},\qquad T_q=\frac{h\nu_o}{k_B}.
$$

This retains the Planck correction. The diffuse sky uses its three thermal populations at mip zero. All sources use the same intensity reference $2k_B(6500\,\mathrm K)\nu_o^2/c^2$. Apply $\mathfrak n_o^2$ once to the combined light.

A volume cell of backward affine width $d\ell$ covers rest-frame distance $ds_e=|p-\varepsilon_e u_e|d\ell=\varepsilon_e\mathfrak n_e\,d\ell$. At a comoving turn this distance can vanish. The surface and volume calculations use the [local components](transport.md#projecting-momentum-at-an-emitter) of $p-\varepsilon_e u_e$ to avoid cancellation in $\varepsilon_e^2-\chi$. For circular $u_e$, the squared length of the projected azimuthal basis is $g_{\phi\phi}+u_\phi^2=\Delta\sin^2\theta\,(u^t)^2$. A zero spatial momentum gives a zero path length in a volume and no propagating ray at a surface. The equatorial [turning-ray reference](../../tests/reference/disk.ts) integrates both legs in radius using the scalar dispersion law.

### Jet prescription

For optically thin emission the occupation-normalized source per unit affine length is $j_{\nu,e}/(\varepsilon_e^2\mathfrak n_e)$. Nullray prescribes a factor $\mathfrak n_e$ in the local emissivity, motivated by the transverse [density of states in cold plasma](https://arxiv.org/pdf/2110.10539). It cancels the reciprocal index before evaluation. This is a modeling choice.

The radio [synchrotron spectrum](emission.md#synchrotron-spectrum) uses electron index 3 throughout and includes high-harmonic Razin suppression. At electron Lorentz factor $\gamma$, replace the pitch kernel $F(v)$ by

$$
f_R F(v/f_R^3),\qquad f_R=(1+\gamma^2\chi/\varepsilon_e^2)^{-1/2}.
$$

This weak-dispersion approximation follows [Van Loo, Runacres and Blomme, equations 1–3](https://arxiv.org/pdf/astro-ph/0401389). Continuing it toward cutoff is an extrapolation. It does not establish quantitative emissivity near cutoff or for mildly relativistic electrons.

The preview omits catalogue stars, polarized emission, Faraday effects, magnetized propagation, collisions and jet self-absorption. The detector bypasses the linear analyzer and white balance. The polarization maps are unavailable. The thermal density pattern has no dynamical backreaction.
