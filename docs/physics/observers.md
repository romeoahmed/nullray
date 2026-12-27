# Observers and camera rays

The [observer](../../src/physics/observer.ts) supplies a timelike velocity and three spatial axes. The [camera](../../src/scene/camera.ts) specifies a direction, roll and vertical field of view in that frame. Moving the viewpoint updates its position without adding physical velocity. A change to the observer's velocity can produce aberration and a Doppler shift.

## Regular reference frame

In the [KS chart](../numerics/geodesics.md#regular-coordinates), let $F=(2r-q^2)/\Sigma$ and $\boldsymbol n=(\sin\theta\cos\psi_\epsilon,\sin\theta\sin\psi_\epsilon,\cos\theta)$. A regular tetrad is

$$
\begin{aligned}
 u_0^\mu&=(1+F/2,-\epsilon F\boldsymbol n/2),\\
 e_r^\mu&=(\epsilon F/2,(1-F/2)\boldsymbol n),\\
 e_\theta^\mu&=(0,\cos\theta\cos\psi_\epsilon,\cos\theta\sin\psi_\epsilon,-\sin\theta),\\
 e_\phi^\mu&=(0,-\sin\psi_\epsilon,\cos\psi_\epsilon,0).
\end{aligned}
$$

The frame satisfies $u_0^2=-1$, $e_i\cdot e_j=\delta_{ij}$ and $u_0\cdot e_i=0$. It is generally accelerated. On an axis the angular basis retains an orientation choice without evaluating $1/\sin\theta$.

For measured local velocity $\boldsymbol\beta$, $|\boldsymbol\beta|<1$, set $b^\mu=\beta^i e_i^\mu$ and $\Gamma=(1-|\boldsymbol\beta|^2)^{-1/2}$. The boost is

$$
 u^\mu=\Gamma(u_0^\mu+b^\mu),\qquad
 \widetilde e_i^\mu=e_i^\mu+\beta_i
 \left(\Gamma u_0^\mu+\frac{\Gamma^2}{\Gamma+1}b^\mu\right).
$$

$\Gamma^2/(\Gamma+1)=(\Gamma-1)/|\boldsymbol\beta|^2$ for nonzero speed and tends to $1/2$ at rest, avoiding cancellation and division by zero.

## Observer choices

| Choice                | Definition and domain                                                                                                                                                |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Horizon-regular frame | The accelerated tetrad above at a regular representable event                                                                                                        |
| Static                | Future unit tangent along $\partial_t$ where $g_{tt}<0$ and the chart time orientation permits it                                                                    |
| Zero angular momentum | Circular zero-angular-momentum observer (ZAMO), $\Omega_Z=-g_{t\phi}/g_{\phi\phi}$ away from the axis. Evaluate its regular limit on the axis and check timelikeness |
| Coordinate velocity   | $d(X,Y,Z)/dT$ in the chosen KS chart                                                                                                                                 |
| Free fall             | Neutral unit-mass geodesic launched by a local boost of the regular frame, advanced by requested proper time                                                         |

For a custom trial tangent $v^\mu=(1,\boldsymbol v_{\rm coord})$, require $g(v,v)<0$ and $-g(u_0,v)>0$. Then $u=v/\sqrt{-g(v,v)}$. The Euclidean bound $|\boldsymbol v_{\rm coord}|<1$ cannot determine whether this tangent is timelike. Switching from free fall to coordinate velocity uses $u^i/u^T$ at the launch event. Both the position and the four-velocity belong to the placement chart.

## Free fall and gyroscopes

[Scene preparation](../../src/scene/preparation.ts) advances a neutral timelike geodesic to a requested proper time. The endpoint retains its block, time orientation and chart-time offset. Camera-only edits reuse it. Playback advances the source epoch independently. The choice of spatial frame determines how the scene turns in the camera.

- **Local rest frame** reconstructs axes by boosting the endpoint's regular frame to the final velocity.
- **Gyroscope** carries the launch axes without torque. A geodesic observer has zero proper acceleration, so Fermi–Walker transport reduces to parallel transport.

For a carried axis $e$ and the worldline tangent $v=dx/d\gamma$, integrate

$$
\frac{de^\mu}{d\gamma}=-\Gamma^\mu_{\nu\rho}v^\nu e^\rho.
$$

The [transport routine](../../src/physics/transport.ts) contracts the connection of $g=\eta+F k\otimes k$ before raising the free index. Its transverse derivatives stay regular on the axis. The triad uses the same integration stages and step acceptance as the worldline. On a chart overlap, push each axis through the tangent map. Carrying axes across an exact bifurcation patch is unsupported. Reject the scene update if the endpoint cannot be reached or the tetrad fails its metric check.

### Circular-orbit check

For the positive-time [neutral equatorial branch](emission.md#neutral-circular-emitter) with $s=+1$, let $u=\sqrt{r-q^2}$, $\Omega=u/(r^2+au)$ and $D=\Delta-(u-a)^2$. In Boyer–Lindquist coordinates choose the comoving radial and azimuthal axes $\sqrt{\Delta}\,\partial_r/r$ and $(\ell\,\partial_t+\varepsilon\,\partial_\phi)/\sqrt{\Delta}$, with specific angular momentum $\ell$ and energy $\varepsilon$. Circular force balance reduces the rotation rate of this pair relative to the gyroscope to

$$
\frac{\partial_r g_{t\phi}+\Omega\partial_r g_{\phi\phi}}{2r}
=\frac{u}{r^2}.
$$

One revolution takes proper time $2\pi r\sqrt D/u$. The gyroscope's net precession modulo a full turn is $2\pi(1-\sqrt D/r)$. This checks charged as well as uncharged orbits in the [relativity tests](../../tests/cpu/relativity.test.ts). For a complementary analytical treatment of bound Kerr orbits see [van de Meent](https://arxiv.org/abs/1906.05090).

## Camera rays

Let $\boldsymbol\ell$ be a unit local vector pointing out of the camera toward an apparent source. The [launch shader](../../src/gpu/wgsl/passes/image.wgsl) constructs the future-directed arriving photon in vacuum,

$$
p^\mu=u_o^\mu-\ell^i e_{(i)}^\mu,\qquad
 -p_\mu u_o^\mu=1.
$$

Trace toward the past while keeping future momentum in frequency contractions. Positive detector energy can coexist with nonpositive Killing energy.

At each prepared event the [host](../../src/physics/observer.ts) maps the four tetrad axes to $(E,dr/d\gamma,p_\theta,L/\sin\theta)$ before rounding the columns to f32. The last component uses its regular axis limit. The GPU applies this matrix to detector-frame momentum and forms the quadratic Carter constant. The Cartesian tetrad remains available for polarization.

In a radially aligned spherical frame the two transverse components are exactly $r$ times the local polar and azimuthal momenta. This preserves a vanishing impact parameter away from the poles. A tiny spurious transverse component can change a [charged radial endpoint](../numerics/geodesics.md#spherical-singularity-and-turning-points) from a singularity to another exterior.

For raster width $W$, height $H$, pixel $(i,j)$, subpixel offset $(\delta_x,\delta_y)$ and vertical field of view $\vartheta$,

$$
x=\frac{i+1/2+\delta_x-W/2}{H},\qquad
 y=\frac{j+1/2+\delta_y-H/2}{H},
$$

$$
\boldsymbol\ell=\operatorname{normalize}\left[
 \boldsymbol f+2\tan(\vartheta/2)(x\boldsymbol r_c-y\boldsymbol u_c)\right].
$$

Camera forward/right/up are expressed in the same prepared tetrad for every sample. The minus sign on $y$ maps downward raster rows to camera up. The [plasma launch](plasma.md#normalized-hamiltonian) reduces the spatial momentum magnitude according to the local cutoff while retaining unit detector energy.
