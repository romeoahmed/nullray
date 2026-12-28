# Radiation, polarization and display

A [camera ray](observers.md#camera-rays) carries future photon momentum even while the integrator follows it into the past. [Emission](emission.md) sets the local source. This page follows its light to the detector. [Image formation](../numerics/image-formation.md) describes how the detector samples and filters it.

## Vacuum spectral transfer

Take the frequency ratio at the two endpoints. In vacuum, $I_\nu/\nu^3$ is conserved between interactions.

$$
g=\frac{-p_\mu u^\mu_{\rm obs}}{-p_\mu u^\mu_{\rm em}},\qquad
I_{\nu,o}(\nu)=g^3 I_{\nu,e}(\nu/g).
$$

For unit detector frequency and a [neutral circular emitter](emission.md#neutral-circular-emitter),
$g=1/[\eta\widehat u^t(E-\Omega_sL)]$. The denominator must be positive even when $E\le 0$. Lensing changes the apparent solid angle. A second radiance multiplier for magnification would count it twice.

The Planck densities per frequency and per wavelength differ by a Jacobian.

$$
B_\nu(T)=\frac{2h\nu^3}{c^2[\exp(h\nu/k_BT)-1]},\qquad
B_\lambda(T)=\frac{2hc^2}{\lambda^5[\exp(hc/\lambda k_BT)-1]}.
$$

$$
g^3B_{\nu/g}(T)=B_\nu(gT),\qquad
g^5B_{g\lambda}(T)=B_\lambda(gT).
$$

Evaluate the thermal spectrum once at $gT$. Bolometric intensity scales as $g^4$ after integrating over frequency. The [CPU integrator](../../src/physics/radiation.ts) weights $B_\lambda$ in W sr⁻¹ m⁻³ by the CIE matching functions. The [spectral test](../../tests/cpu/sources.test.ts) computes the same $Y$ from $g^3B_{\nu/g}(T)$ using $|d\nu/d\lambda|=c/\lambda^2$.

## Projecting momentum at an emitter

A circular observer measures $u^t(E-\Omega L)$. Close to the extremal Kerr horizon the two terms in parentheses can almost cancel. Set $A=r^2+a^2$, $P=AE-aL$ and $B=A\Omega-a$. The [frequency calculation](../../src/gpu/wgsl/imaging/transfer.wgsl) near $r=1$ uses

$$
E-\Omega L=\frac{P-BL}{A},\qquad
P=[E+a(aE-L)]+E(r-1)(r+1).
$$

For the [circular disk](emission.md#neutral-circular-emitter), $u=\sqrt{r-q^2}$ and $B=r^2(u-a)/(r^2+a u)$. Evaluate $u-a$ by rationalization for positive spin. The [plunging surface](emission.md#plunging-surface) uses a separate projection with nonzero radial velocity. For the locally nonrotating frame used by the [jet](emission.md#prescribed-jets), $B=-a\Delta/(g_{\phi\phi}/\sin^2\theta)$. Use the regular limit of the denominator on the axis.

The radial and polar basis vectors are the same for both circular frames. From the [angular momentum vector](../numerics/geodesics.md#pole-free-angular-motion) and the Mino radial rate $r'$, the [shader](../../src/gpu/wgsl/imaging/transfer.wgsl) obtains

$$
p^{(r)}=\frac{r'}{\sqrt{\Sigma\Delta}},\qquad
p^{(\theta)}=\frac{\boldsymbol J\cdot\boldsymbol e_\phi}{\sqrt{\Sigma}},\qquad
\frac{p_\phi}{\sin\theta}=-\boldsymbol J\cdot\boldsymbol e_\theta.
$$

The last quantity is a scaled covariant component. Each emitter still needs its own azimuthal projection. See [Slaný and Stuchlík, equations 51–55](https://inspirehep.net/files/54a04382cb54f83460db59fc14ac0562#page=9) with the cosmological constant set to zero. Keeping these components avoids recovering a small radial velocity from large Cartesian terms. This matters especially [near plasma cutoff](plasma.md#thermal-sources).

## Spectral lookup and color

Integrate $B_\lambda(\bar x,\bar y,\bar z)$ by the trapezoidal rule over the 471 [CIE 1931 two-degree samples](https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer) from 360 to 830 nm. The spacing is $10^{-9}$ m. Precompute the wavelength weights including $2hc^2/\lambda^5$. Each temperature then contributes only the occupation factor $1/[\exp(hc/\lambda k_BT)-1]$. Normalize to $Y(6500\,\mathrm K)=1$ and transform XYZ to signed linear sRGB. These coefficients describe one spectrum. The tracer follows one vacuum ray for all wavelengths.

A uniform grid in temperature would undersample cool sources. A finite log-temperature grid would impose an artificial upper temperature. The [shader](../../src/gpu/wgsl/imaging/radiation.wgsl) instead interpolates 512 rows in $u=\log(1+\Theta/T)$ with $\Theta=21000\,\mathrm K$. Each row holds

$$
C(T)=\frac{\mathrm{RGB}(T)}{T\exp(-\Theta/T)}.
$$

The hot endpoint at $u=0$ uses the analytic Rayleigh–Jeans slope $B_\lambda/T\to 2ck_B/\lambda^4$. Restore the denominator after interpolation. A temperature below 100 K contributes negligible visible light. Negative temperatures and unsupported arithmetic leave missing weight. [Radio brightness](plasma.md#thermal-sources) uses its own frequency and normalization.

## Polarization

### Emission angle

Use the height $z=r\cos\theta$ for both the surface and the prescribed disk column. Its gradient is orthogonal to a circular emitter and, on the equator, to the radial drift of plunging gas. For emitted frequency $\varepsilon_e=-p\cdot u_e$,

$$
g^{zz}=\frac{r^2\sin^2\theta+\Delta\cos^2\theta}{\Sigma},\qquad
\mu=\frac{|p^z|}{\varepsilon_e\sqrt{g^{zz}}}.
$$

This normal stays regular on the axis, where a ray along the axis has $\mu=1$. The conservative [Milne solution, Table 4, $h=0$](https://arxiv.org/pdf/1901.06842#page=7) gives the angular intensity $A$ and polarized intensity $P$. Normalize $2\int_0^1\mu A(\mu)\,d\mu=1$ so one face emits flux $\pi B_\nu(T)$. [Resample](../../src/physics/atmosphere.ts) $A,P$ together. Interpolating the polarization fraction separately would change the polarized emissivity. At normal incidence $P=0$.

### Screen transport

The local electric vector is orthogonal to $p$, $u_e$ and the disk normal. Since the normal covector is $dZ$, the Hodge product reduces to the ordinary cross product of $(p_T,p_X,p_Y)$ and $(u_{eT},u_{eX},u_{eY})$ for the $(T,X,Y)$ components of the electric vector. Its $Z$ component vanishes. The common scale and sign cancel in the normalized linear Stokes parameters, so rescale only after projection onto the detector screen.

For a unit vector $f$ parallel transported along a vacuum null geodesic with $p\cdot f=0$, the closed conformal Killing–Yano tensor $h$ and its Hodge dual give a conserved complex number

$$
\kappa=h(f,p)+i\,{*h}(f,p),\qquad
h=dT\wedge(X\,dX+Y\,dY+Z\,dZ)+a\,dX\wedge dY.
$$

Use Cartesian Kerr–Schild orientation $\epsilon_{TXYZ}=+1$. The gauge change $f\mapsto f+\zeta p$ leaves $\kappa$ unchanged. Its norm is $|\kappa|^2=K=(L-aE)^2+\mathcal C$. This hidden symmetry survives the charged radial metric function. See [Frolov, Krtouš and Kubizňák](https://arxiv.org/abs/1705.05482).

The [screen shader](../../src/gpu/wgsl/imaging/polarization.wgsl) contracts the electric vector's invariant with those of the detector axes. On a principal null ray $K=0$, so both contractions vanish. In the aligned chart the radial direction is constant and Cartesian transverse vectors are parallel. Transform the detector axes to that chart, add multiples of $p$ to set their time components to zero and compare transverse components directly. Use this limit only at the f32 noise scale relative to $E^2\Sigma$ at the detector and the disk. After a radial turn the ordinary contractions apply in the other chart. An indeterminate direction with nonzero polarized light makes a requested Stokes sample unresolved. Scalar inspection uses the same angular intensity without requesting a screen.

### Detector

Project camera up onto the screen. Right is $\boldsymbol\ell\times\boldsymbol u_{\rm screen}$ for the outward sight direction $\boldsymbol\ell$. With angle $\chi_s$ from up toward right, $Q=P_\nu\cos 2\chi_s$ and $U=P_\nu\sin 2\chi_s$. The sky and tangled-field jet are unpolarized. All sources have $V=0$.

Accumulate I, Q and U in that basis. The [polarimeter](../../src/gpu/wgsl/passes/polarimeter.wgsl) reads the means to apply a linear analyzer,

$$
I_\alpha=\tfrac12[I+Q\cos(2\alpha)+U\sin(2\alpha)].
$$

The fraction map uses $\Pi_L=\sqrt{Q_Y^2+U_Y^2}/I_Y$ at positive luminance. The angle map encodes $\tfrac12\operatorname{atan2}(U_Y,Q_Y)$ modulo $\pi$ as hue and $\Pi_L$ as brightness. Unpolarized light has no assigned angle.

## Ordered volume transfer

Let $d\ell=-d\lambda>0$ be the detector-normalized backward affine increment. The rest-frame vacuum path is $ds_e=\varepsilon_e\,d\ell$. At local frequency $\nu_e=\nu_o\varepsilon_e$, use

$$
\widehat j_\nu=\frac{j_{\nu,e}(\nu_e)}{\varepsilon_e^2},\qquad
\widehat\alpha=\varepsilon_e\alpha_{\nu,e}(\nu_e).
$$

For $j_{\nu,e}=\alpha_{\nu,e}B_{\nu_e}(T)$ this gives $\widehat j_\nu=\widehat\alpha B_{\nu_o}(gT)$. Apply the disk's angular law to emission. Extinction is scalar. See [Younsi, Wu and Fuerst](https://arxiv.org/abs/1207.4234).

Integrate a homogeneous cell of width $\Delta\ell$ exactly with the _incoming_ foreground transmission $\mathcal T$.

$$
\tau=\widehat\alpha\Delta\ell,\qquad
I\leftarrow I+\mathcal T\widehat j_\nu\Delta\ell\,\varphi(\tau),\qquad
\mathcal T\leftarrow\mathcal T e^{-\tau},
$$

$$
\varphi(\tau)=\begin{cases}(1-e^{-\tau})/\tau,&\tau>0,\\1,&\tau=0.\end{cases}
$$

Use the same attenuation with signed emissivities for Q and U. For $\tau\le0.05$ the [cell update](../../src/gpu/wgsl/imaging/transport.wgsl) avoids cancellation with $1-\tau/2+\tau^2/6-\tau^3/24+\tau^4/120$. A bright background can still contribute through a very dark column. Stop for opacity only when transmission rounds to zero. Spatial variation within a sampled cell remains a source of error. [ipole](https://arxiv.org/abs/1712.03057) treats a more general polarization matrix.

In plasma the rest-frame path is $ds_e=\varepsilon_e\mathfrak n_e\,d\ell$. Extinction gains $\mathfrak n_e$ and occupation-normalized emissivity gains $1/\mathfrak n_e$. Apply the detector factor $\mathfrak n_o^2$ once after transfer. The [plasma prescription](plasma.md#radiation-preview-and-limits) specifies the source limits at cutoff.

The [frequency diagnostic](../../src/gpu/wgsl/imaging/emitters.wgsl) ranks disk and jet samples by the local rate $\mathcal T e^{-\tau/2}\widehat j_Y$ at the midpoint, where $Y$ denotes luminance. The near half of the same cell already attenuates both sources. The chosen sample supplies one radius and frequency shift. Two comparable peaks can exchange rank under refinement or small changes of direction.

## Storage and missing light

The [path pass](../../src/gpu/wgsl/imaging/frame.wgsl) stores signed I, Q and U in `rgba16float` layers. Zero alpha marks a missing sample. Otherwise alpha is $1+k$ and the stored RGB values have been divided by $2^k$. For the largest absolute component $m$ across I, Q and U, use $k=0$ up to 65504 and $k=\lfloor\log_2 m\rfloor-14$ above it.

The [unpolarized sky](../../src/gpu/wgsl/passes/stars.wgsl) contributes only to I. Restore foreground intensity before addition. Increase the exponent of I if the sum needs more range. Q and U retain their original scale, so adding a bright star cannot round away a weak polarized foreground. Restore the scales before averaging or applying an analyzer.

The [accumulator](../../src/gpu/wgsl/passes/accumulate.wgsl) stores linear means in `rgba32float`. The three alpha channels hold coverage, the count above the ordinary half-float range and the missing count. The field `extendedSamples` counts rays with a positive exponent. Those rays retain their weight and brightness to half-float precision. Very weak components can still round to zero.

A geometric destination does not guarantee a usable spectrum. Missing samples contribute zero to the [image estimator](../numerics/image-formation.md#sampling-and-missing-weight) and retain their missing weight. Diagnostic maps add magenta in proportion to that weight.

## Display transform

[Glare](../numerics/image-formation.md#bloom) mixes $(1-b)I+b\mathcal B[I]$ before color conversion. [Presentation](../../src/gpu/wgsl/passes/present.wgsl) converts signed linear sRGB to linear Display P3/D65 using [W3C coefficients](https://www.w3.org/TR/css-color-4/#color-conversion-code), then maps the result into gamut. For vacuum photographs let $m$ be the lowest P3 component and $Y$ the P3 luminance. If $m<0<Y$, replace $c$ by $(c-m\boldsymbol 1)Y/(Y-m)$. This reduces saturation toward D65 at constant luminance. Nonpositive luminance maps to black. Radio and diagnostics clamp negative primaries independently. Vacuum photographs then apply diagonal gains that neutralize a selected 2500–12000 K blackbody while preserving its reference Y. Exposure multiplies the light by $2^{EV}$.

For exposed color $c$ and display peak $H$, let $p=\max(c)/H$. The vacuum response is linear through $p=0.7$. Above it,

$$
p'=1-\frac{0.09}{p-0.4},\qquad w=0.08\,\frac{(p-p')^2}{2+p-p'},\qquad
c_{\rm out}=Hp'\frac{c/(Hp)+w\boldsymbol 1}{1+w}.
$$

This joins with unit slope and desaturates strong highlights. [NOTICE](../../NOTICE.md#photographic-tone-mapping) describes the changes from [Khronos PBR Neutral](https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral). Radio images use the channel response $Hc/(H+c)$ without white balance. Diagnostic maps bypass photographic controls and tone compression.

The SDR peak is 1 and the HDR peak is 4. Encode the Display P3 transfer curve once. SDR uses the browser's preferred 8-bit canvas format. HDR requests `rgba16float` and [extended tone mapping](https://www.w3.org/TR/webgpu/#gpucanvastonemapping). Auto follows `(dynamic-range: high)`. The OS, browser and panel determine actual headroom. Photographs export through the SDR path.
