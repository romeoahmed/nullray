# Controls and diagnostics

For a guided example, [follow a ray and save a photograph](../first-observation.md). Select the **Nullray** wordmark for a short guide in the application.

## Move the camera

Focus the canvas before using shortcuts.

| Input               | Action                                                   |
| ------------------- | -------------------------------------------------------- |
| Drag or arrow keys  | Orbit the scene or turn the free camera                  |
| Wheel, pinch, + / − | Approach or retreat                                      |
| W/A/S/D, Q/E        | Move along camera axes in Free mode                      |
| Space               | Play or pause the source clock                           |
| H                   | Hide or restore controls                                 |
| Esc                 | Close the most recently opened panel or restore controls |
| R or Home           | Reset placement and camera if the scene permits it       |

Navigation changes the viewpoint without adding physical velocity. Set the observer's motion under **Settings → Observer**.

In **Free fall**, enter the launch velocity in the horizon-regular frame and set **Elapsed proper time** to advance along the geodesic. Under [**Camera axes**](../physics/observers.md#free-fall-and-gyroscopes), choose **Gyroscope** to carry the launch axes or **Local rest frame** to construct a frame at the endpoint.

Switching to **Coordinate velocity** returns to the launch point with the same initial motion expressed in the placement chart.

**Play** advances the source clock independently. **Static sources** means the scene has no evolving pattern to animate. A reduced-motion preference starts the application paused.

## Choose a starting view

**Views** opens presets and local saved views. Choosing either pauses the clock. Narrow screens get a wider field of view when opening a preset. Reopening a saved view keeps its recorded camera.

| Preset              | Look for                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------- |
| Classic disk        | A warm disk from 6 to 14 M, the lensed far side and the brightness contrast across the disk |
| Blue accretion flow | A hotter atmosphere from 4 to 30 M around a black hole with spin 0.7                        |
| Relativistic jets   | Brightness differences between the approaching and receding flows                           |
| Between horizons    | Two illuminated exteriors and a band of trapped rays                                        |
| Naked singularity   | A rotating geometry without a horizon                                                       |
| Thermal refraction  | A single radio band in a rotating pattern of heated plasma                                  |
| Steady disk         | A smooth disk at a fixed accretion rate with its inner edge at the ISCO                     |
| Capture boundary    | A vacuum capture mask with an independent prediction of the critical curve                  |

### Trace light from two exteriors

Open **Between horizons** in a 16:9 window. Choose **Source domain**, then **Inspect**. The center ray reaches exterior 0 on side $-1$. About a quarter of the way across the image on the same horizontal line, the ray reaches exterior 0 on side $+1$. Above the center, near 25% of the image height, a [radial barrier](../numerics/geodesics.md#source-exclusion-and-analytic-endpoints) can exclude both skies.

Press Esc to close **Inspect**, then select **Image**. In **Settings → Light sources**, lower **Other exteriors** from 40% to zero. The right-hand loop goes dark. Close **Settings** and inspect the center again. Its endpoint is unchanged, but the dark sky supplies no frequency reading.

## Edit and compare

In **Settings**, drag a slider or edit the number beside it. Focus the number to see its full precision. Press Enter to apply or Esc to revert. Invalid edits leave the scene unchanged.

- **Spacetime** sets spin, charge and mass. The mass sets dimensional emission scales. Radii are in gravitational radii, denoted by $M$ in geometrized units.
- **Light sources** selects the disk model. If a geometry change would put a fixed inner edge below the stable orbit range, move it out first or select **Follow ISCO**. A horizonless geometry or an [ISCO limit on the horizon](../physics/emission.md#extremal-inner-edges) requires a fixed edge. Switching to a [steady disk](../physics/emission.md#steady-surface) sets the initial accretion rate to match the prescribed peak temperature at the current mass. Subsequent changes to mass, rate or geometry can change the peak. Switching back restores the prescribed temperature, thickness, depth and structure.
- **Medium** selects vacuum or [narrowband plasma](../physics/plasma.md). The radio image uses brightness temperature. Catalogue stars and polarized transport are absent.
- **Detector** adjusts **Exposure**, **White balance**, **Bloom** and the optional linear analyzer. Raising exposure by one stop doubles the signal before tone mapping. Radio bypasses white balance and the analyzer. Both settings return when you switch back to vacuum.

**Compare** freezes the original view as A. Change spin or charge for B, then switch between the two. Both use the same observer inputs, camera, epoch, light-source parameters and exposure. Open **Derived values** to compare horizon type and radii, ISCO, disk inner edge, observer position, chart, clock offset, four-velocity and forward axis. **1 (limit)** means the limiting radius coincides with the extremal horizon. A dash means the value is unavailable. The vector components belong to the indicated Cartesian Kerr–Schild chart. The same observer inputs can produce different physical frames.

Use **Both views** to compare emitted light, the vacuum sky or the capture mask. Choose **Hide parameters** for a clearer view or **Show parameters** to resume editing. **Keep A** or **Keep B** accepts the current view. Closing the panel or pressing Esc restores the original.

## Inspect a direction

**Inspect** pauses the scene and traces the center ray. Select more points on the image without closing the panel. Use the arrow keys for single-pixel steps or hold Shift for ten pixels. In the inspector heading, the crosshair returns to the center and the arrow button moves the panel to the opposite edge. Esc closes the inspector. If you opened it over a photograph, the photograph controls return with the accumulated samples intact.

The readings distinguish [where the ray ends](../numerics/geodesics.md#result-semantics) from where the measured light was emitted. Transmission is the fraction surviving foreground extinction. A volume reading identifies the [strongest sampled contribution](../physics/transport.md#ordered-volume-transfer) per unit affine length after foreground attenuation. If none contributes, the inspector can report a surface or illuminated sky frequency.

**Path** plots signed radius horizontally and polar angle vertically, from north to south. The horizontal coordinate $\operatorname{sgn}(r)(1-1/\sqrt{1+|r|})$ places both infinities at the edges and $\pm3\,M$ halfway along each side.

Cyan marks horizons, gold stationary limits and red the singularity. A gold dot marks a stationary contour narrower than the line width. Where stationary limits coincide with horizons, cyan covers gold.

Solid green segments join accepted integration points. They only approximate crossing locations, so use the block sequence to identify region changes. The dashed green [final Schwarzschild arc](../numerics/geodesics.md#final-schwarzschild-arc) can cross the equator once more before reaching the singularity.

**Crossings so far** and **Last sampled block** describe a partial path. Expand the visit count for the full recorded sequence on long paths.

## Read the diagnostics

The selector near the top groups the available views under **Observation**, **Vacuum references** and **Polarization in vacuum**. Press Esc to dismiss the picker without changing the view. Expand **Legend** for color meanings. The scale stays visible when you collapse the legend. Magenta on a diagnostic map marks missing weight. In a photograph missing light contributes zero and the report gives the missing counts separately.

| View                 | Interpretation                                                                                                                                                                                                                                     |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Image                | Light from all enabled sources through the selected detector                                                                                                                                                                                       |
| Frequency shift      | Observed / emitted frequency. Red below one, green at one, blue above one. The color scale spans ¼× to 4×. Gray means no frequency measurement.                                                                                                    |
| Equatorial crossings | Counts up to the endpoint, including crossings through the central hole. The last color covers five or more. Gray marks a ray with proven source exclusion and no final count.                                                                     |
| Source domain        | Blue for the primary sky, green for another exterior and violet for negative infinity. Brighter blue or green marks a disk surface. Orange marks extinction, dark gray a singularity and blue-gray proven source exclusion.                        |
| Capture mask         | Black reaches the outer horizon, white reaches the sky. The cyan [critical curve](../physics/spacetime.md#vacuum-critical-curve) comes from spherical photon orbits and their horizon limits. Requires the positive-time exterior of a black hole. |
| Vacuum sky           | The same observer and sky without a disk, jet or plasma                                                                                                                                                                                            |
| Linear polarization  | Grayscale from zero to unit linear polarization fraction                                                                                                                                                                                           |
| Polarization angle   | From screen up toward the right, repeating every 180°. Brightness tracks the polarized fraction. Zero polarization has no defined angle.                                                                                                           |

The two vacuum references preserve your source settings for **Image**. Polarization maps require vacuum and measure the [Stokes images](../physics/transport.md#detector) before the analyzer.

## Display and files

Native pixels are the default. Fixed scales remain fixed on pause. **Auto** adapts during animated playback and returns to native resolution on pause. The application shows the actual raster after [device limits](../engineering/architecture.md#resolution-and-scheduling). HDR availability depends on the display path.

**Photograph** works in Image and Vacuum sky. It freezes the epoch and takes 64 samples per pixel. The progress bar counts completed rays. The image updates when every tile has completed the same number of samples. **Save PNG** contains the SDR Display P3 result without controls. **Save JSON** records the view, dimensions, sample sequence and coverage. Choose **Photograph** again or press Esc to close the panel and return to the preview scale. Load the record through **Views → Open photograph**. The new image uses the current screen dimensions.

In **Views → Saved views**, enter a name and press Enter or choose **Save current view**. The list stays in this browser. **Share view** puts scene inputs in the URL fragment. Local audio plays only on your device. Links and photographs exclude the audio.

## Visual review

Keep the central view clear and units next to their values. Preserve visible keyboard focus and a way to close each panel. Review narrow touch layouts, forced colors, reduced motion and reduced transparency. Inspect disk edges, secondary images, stellar motion and frequency contrast before tuning bloom. See [image acceptance](../validation/methods.md#image-and-interface-acceptance).

[NPGS's volume shader](https://github.com/baopinshui/NPGS/blob/master/NPGS/Sources/Engine/Shaders/BlackHole_common.glsl) informed the separation of geometric and material sampling. Nullray implements its own [frequency transfer](../physics/transport.md#vacuum-spectral-transfer) and includes no code or assets from that [GPL-3.0 project](https://github.com/baopinshui/NPGS/blob/master/LICENSE).
