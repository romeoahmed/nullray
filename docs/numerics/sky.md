# Filtering a lensed sky

The [celestial pass](../../src/gpu/wgsl/passes/stars.wgsl) adds vacuum light to the foreground. A broad patch of diffuse sky can use a filtered texture. A point star needs both a position and an integrated flux.

- In Schwarzschild spacetime at $R\ge6M$, [project the catalogue onto the detector](stellar-lens.md). The inverse lens map can place an image between neighboring ray centers.
- In every other vacuum view, estimate a local map from the detector to the sky. The [linear](#locally-linear-stellar-images), [fold](#local-folds) and [spherical](#einstein-rings) models below cover different shapes of that map.

[Sky sources](../physics/emission.md#distant-sky) supply the spectral and photometric inputs. Apply [frequency transfer](../physics/transport.md#vacuum-spectral-transfer) once. The footprint integral already accounts for changes in projected area.

## Summing stellar light

A companion can be too faint to change a bright star's radiance in f32. A cluster of such companions can still make a measurable difference. Both catalogue paths use [compensated summation](https://www.tuhh.de/ti3/paper/rump/Ru08b.pdf#page=3) in each color channel before adding the diffuse sky.

Let $a,b$ be the larger and smaller terms in absolute value, with their signs intact. Form $s=\operatorname{fl}(a+b)$ and accumulate $\operatorname{fl}(\operatorname{fl}(a-s)+b)$ separately. The [shader](../../src/gpu/wgsl/sources/stars.wgsl) observes each exponent to preserve the intermediate roundings under [WGSL reassociation](https://www.w3.org/TR/WGSL/#reassociation-and-fusion). It flushes subnormal terms to zero. For a [wide footprint](../engineering/shaders.md#wide-stellar-footprints), carry both sums through the workgroup reduction. The residual sum itself rounds, so order can still affect the low bits.

## Diffuse sky

Generate the sky once using explicit f32 interpolation of eight lattice values. Keep coefficients for three thermal populations until [frequency transfer](../physics/transport.md#vacuum-spectral-transfer). Each cube texel's area is the sum of two spherical triangles. For unnormalized corners $a,b,c$ use

$$
\Omega=2\operatorname{atan2}\!\left(|a\cdot(b\times c)|,
|a||b||c|+(a\cdot b)|c|+(b\cdot c)|a|+(c\cdot a)|b|\right).
$$

On one cube face the triple product reduces to the squared texel side length. This avoids cancellation between corner primitives. Weight four children by area in f32 before independently rounding each mip to f16. A binary64 rectangular-area reference checks coefficients and flux.

## Locally linear stellar images

The [catalogue tree](../../src/physics/stars.ts) uses 10-bit Morton ordering per axis, bottom-up bounds and stackless escape indices. Branches come first. Contiguous, sorted leaves serve both a single lookup and a [parallel search](../engineering/shaders.md#wide-stellar-footprints). Each integer sorting key combines a 30-bit Morton code with an 18-bit catalogue index. All 48 bits fit exactly in binary64. Sorting the keys preserves input order for coincident sources and leaves their f32 directions intact. The host partitions by spatial prefix as in [Karras](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees).

Neighbor rays must reach the same source domain. Cartesian differences also require a chord distance of at most $1/8$. In a rotating geometry require the same number of equatorial crossings. In spherical vacuum the conserved angular vector gives the orbital angle $\alpha=\lVert J\rVert\int |d\gamma|$ along the accepted Mino steps. Require $|\Delta\alpha|\le\pi/2$. This distinguishes winding even for coplanar rays and keeps smooth branches connected across the celestial equator.

Combine consistent one-sided slopes into a central derivative. Otherwise take the smaller admissible slope or the unlensed detector width when isolated. These derivatives also filter the diffuse cube.

For one-pixel increments $x,y$ in the source tangent plane, set $p=0.65^2$ for the Gaussian detector response and $s=10^{-12}$ for the source variance. The [stellar kernel](../../src/gpu/wgsl/sources/stars.wgsl) convolves them with covariance $C=p(xx^T+yy^T)+sI$. Use nonnegative sums so a nearly rank-one footprint retains its small eigenvalue,

$$
\det C=p^2(x\times y)^2+sp(|x|^2+|y|^2)+s^2,
$$

$$
d^TC^{-1}d=\frac{p[(d\times x)^2+(d\times y)^2]+s|d|^2}{\det C}.
$$

Here $d$ is the source offset and the 2D cross product denotes the scalar determinant. Normalize by $2\pi\sqrt{\det C}$. Truncation at four standard deviations omits $e^{-8}$, about 0.034% of an ideal 2D Gaussian.

To query the tree, project the ellipse onto each Cartesian axis. For the matrix $B$ of the two tangent basis vectors, the half-width on axis $i$ is $4\sqrt{(BCB^T)_{ii}}$. The sum of the squared half-widths bounds the squared transverse displacement $r^2$. On the visible hemisphere the remaining component along the ray lies between $\sqrt{1-\min(1,r^2)}$ and 1. Include that interval and a small f32 margin in the box. This avoids searching the corners of a rotated rectangle.

An axis-aligned box can be a poor fit to a long thin beam. A second test projects the tree node across the longer image increment. For a unit normal $h$ in the tangent plane, a source can contribute only if $|h\cdot d|\le4\sqrt{h^T C h}$. Reject a whole node if its projected interval misses this strip. The [spherical chart](#einstein-rings) uses its own bound. A fold keeps the full box.

## Local folds

Where all nine rays in a $3\times3$ stencil agree on the source branch, estimate both Hessians of the source map. The [fold kernel](../../src/gpu/wgsl/sources/fold.wgsl) selects a dominant bending direction only if the other second derivatives and the odd diagonal residuals are small in the source normal. It also limits the support to the local tangent chart. A failed selection keeps the linear footprint.

For the local lens geometry and paired images, see [Gaudi & Petters](https://arxiv.org/abs/astro-ph/0112531). In detector standard deviations the retained map has the form $a u+b v+c v^2$. Integrate the Gaussian along the linear axis $a$ analytically. Project $b v+c v^2-d$ parallel and perpendicular to $a$ and divide by $\sqrt{|a|^2+s}$ and $\sqrt{s}$ respectively. Calling those residuals $A(v),B(v)$, the kernel weight is

$$
\frac{\int\exp[-(v^2+A(v)^2+B(v)^2)/2]\,dv}
{(2\pi)^{3/2}\sqrt{s(|a|^2+s)}}.
$$

An oblique image can be narrow along either source coordinate. Rotate $(A,B)$ to put the quadratic coefficient on one axis. Call the two resulting residuals $L(v)=l_0+l_1v$ and $P(v)$, with positive quadratic coefficient in $P$. Complete the square in the detector response and $L$,

$$
s_v=(1+l_1^2)^{-1/2},\quad h=s_vl_0,\quad
\mu=-s_vl_1 h,\quad v=\mu+s_v w,\quad
v^2+L(v)^2=h^2+w^2.
$$

The integrand now has the constant factor $s_v e^{-h^2/2}$ including the Jacobian. Truncate $|h|,|w|,|v|$ and $|P(\mu+s_v w)|$ at four. Since $v^2+A^2+B^2=h^2+w^2+P^2\le 48$, the catalogue search retains offsets up to $\sqrt{48(a_i^2+b_i^2+s)}+16|c_i|$ along tangent axis $i$. Clipping the original residuals independently at four would miss part of the rotated support.

Solve for both monotone arms of the parabola, using the product of the roots to avoid subtraction at a shallow intersection. Integrate $e^{-(w^2+P^2)/2}$ on each retained interval with a [12-point Gauss–Legendre rule](https://dlmf.nist.gov/3.5). This resolves peaks much narrower than the original detector width. A [direct image-plane integral](../../tests/gpu/sources.test.ts) checks the brightness within one pixel. A separate test checks the total flux and centroid of the pair.

## Einstein rings

In spherical symmetry, [radial and tangential distances](https://arxiv.org/pdf/gr-qc/0307072#page=5) respond differently to a change of direction. Near alignment the entire Einstein ring can map to one point. Finite differences of Cartesian endpoint directions then introduce a spurious transverse width. The [spherical branch](../../src/gpu/wgsl/passes/stars.wgsl) differentiates the orbital plane at launch and measures the star in that rotating plane. The rotation term vanishes for a star exactly on the axis.

To bound that query, write $(u,v,z)$ for the source components along the ray's east, north and radial axes. Let $(S,C)$ be the sine and cosine of the great-circle angle in the ray plane. A detector displacement contributes an angular shift $D$ and rotates the plane by $\omega$. Before including the intrinsic source width, the linearized equations are

$$
u+\omega C v=D,\qquad v-\omega C u=\omega S z.
$$

The inverse scales lengths by $1/\sqrt{1+\omega^2 C^2}$. Over the four-standard-deviation detector disk, bound $|D|\le a$ and $|\omega|\le k$. The squared transverse radius is at most $(a^2+\omega^2 S^2)/(1+\omega^2 C^2)$, whose maximum occurs at zero or $k^2$ in $\omega^2$. For $k\le1$, $|v|\le k(|C|a+|S|)/(1+k^2 C^2)$. Add four intrinsic source widths to both bounds on length. The second equation also gives a narrow test for each node. Project its box onto the north axis and onto the tangent through the lens axis. Reject the node if the smallest possible $|v|$ exceeds $k$ times the largest possible $|C u+S z|$ plus four intrinsic widths.

### Curvature across the primary ring

Near the first antipode, use the signed angle $\theta=\pi-\alpha$. Both $|\theta|$ and each accepted neighbor's $|\Delta\alpha|$ must be below $\pi/4$. Keep this chart throughout that interval, even where the local footprint misses the axis. Switching back to a Cartesian derivative there can bias one of the two images of an offset star as the camera moves. Both charts limit the four-sigma plane rotation to one radian. Outside this neighborhood, use the projected Cartesian differences with a span of at most $1/2$.

Keep individual stars with $z\ge1/2$ in the polar chart. Their projected radius is at most $\sqrt{3}/2$. Use that cap on the search bounds above, even for a wider beam. Rejecting the entire beam would discard stars near the axis on the steep inner side of the ring.

Write $m$ for the centered detector difference of $\theta$ and $b$ for the gradient of plane rotation. A centered circular image at radius $\rho$ has $\nabla^2\theta=\theta''+\theta'/\rho$ and $\theta_x b_y-\theta_y b_x=-\theta'/\rho$ in downward raster coordinates. Estimate the radial curvature from the four neighbors,

$$
B=\frac{\nabla^2\theta+m_x b_y-m_y b_x}{2|m|^2}.
$$

The finite spacing matters here. For a one-dimensional angular displacement $h(D)=D/(1-\beta D)$ with $D=g\,x$, a centered one-pixel difference gives $m=g/(1-\beta^2g^2)$ and $Bm=\beta g$. Use the corresponding correction

$$
f=\max(3/4,1-B^2|m|^2),\qquad g=fm,\qquad \beta=B/f.
$$

The lower bound limits $|Bm|$ in the correction to $1/2$, keeping the estimate away from the pole of the rational model. These radial formulas are local approximations on an oblique detector. Keep the linear slope and set $\beta=0$ if a neighbor is missing or the slope is no larger than the source width.

Measure the in-plane offset by $h=\operatorname{atan2}(u,z)$. A Gaussian detector displacement gives a plane rotation with variance $V=(0.65)^2|b|^2\le 1/16$. Keep the first-order coupling to the star and replace the transverse offset by $v(1-V/2)$, the second-order approximation to $v\,\mathbb E[\cos\omega]$.

Invert the radial model by $D(h)=h/(1+\beta h)$. Beyond $|\beta h|=1/4$, continue the inverse along its tangent. Linearizing at the star replaces the radial offset by $D(h)/D'(h)$ and the gradient by $g/D'(h)$. Keep only the intersection of the original and corrected four-sigma supports. The [parallel search](../engineering/shaders.md#wide-stellar-footprints) uses the same bounds and weights.

## Direction precision and limits

An f32 direction alone can move an aligned star by several percent of its angular width. The host saves the rounding residual of the optical axis. For a unit catalogue direction $n$, let $v=n\pm e_z$ with the sign of $n_z$ (positive at zero). The Householder reflection $I-vv^T/(1+|n_z|)$ takes its tangent plane to the $xy$ plane. Store just those two residual components and reflect them back in the shader. The denominator stays away from zero at either pole. See also [Duff et al.](https://jcgt.org/published/0006/01/01/) on stable tangent bases.

An unresolved ring can fall outside the local chart and lose flux. The [projection model](stellar-lens.md#detector-response-at-the-shadow) has different limits. Both methods specify detector width in pixels. Refine quadrature at fixed pixel area and angular response when comparing flux. See [coverage](../validation/coverage.md#stellar-images) and [Bruneton, section 3.3.2](https://arxiv.org/pdf/2010.08735) for another treatment of stellar filtering.
