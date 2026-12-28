# Follow a ray and save a photograph

[Start Nullray](../README.md#get-started) and choose **Views → Classic disk**. This restores the camera and pauses the source clock at $258\,M$. Leave the camera in place throughout the exercise.

## Compare two directions

1. Choose **Inspect**. The first reading follows the center ray. Read **Trace result**, **Equatorial crossings** and **Frequency source**. Open **Path** to see the recorded trajectory.
2. Select the bright upper arc directly above the center. The inspector stays open. Use its arrow button to move it out of the way. Choose the crosshair in the inspector heading (**Center ray**) to repeat the first measurement.
3. Press **Esc**. In the view selector near the top, try **Source domain** and **Frequency shift**. Gray in the frequency map means the ray has no measured source frequency. Return to **Image**.

These readings are for a 16:9 viewport, with positions measured from the upper left. On narrow screens the preset widens the field of view, so aim for the arc itself.

| Image point                        | Trace result | Equatorial crossings | Frequency source | Observed / emitted frequency |
| ---------------------------------- | ------------ | -------------------- | ---------------- | ---------------------------- |
| Center, 50% across and 50% down    | Singularity  | 0                    | Disk volume      | About 0.885                  |
| Upper arc, 50% across and 13% down | Distant sky  | 1                    | Disk volume      | About 0.854                  |

The center ray collects light from the disk atmosphere without crossing the equatorial plane. The upper ray passes through the disk and continues to the sky. In both cases the frequency reading identifies the strongest sampled volume contribution per unit affine length. Each reading follows one unjittered direction.

## Change the spin

1. Choose **Compare** and set **Spin B** to 0.6. Leave charge at zero.
2. Switch between **A · Original** and **B · Adjusted**. Open **Derived values**. Both inner edges should stay at $6\,M$. The observer inputs are fixed, though the local frame depends on the geometry.
3. Set **Both views** to **Capture mask**. Compare the boundary in each view with the cyan [critical curve](physics/spacetime.md#vacuum-critical-curve). The mask omits all emitting matter.
4. Press **Esc** to return to the original image.

Under **Settings → Detector**, lower **Exposure** from 5.9 to 4.9 EV. This halves the signal entering the display transform. Screen brightness can change by a different factor. Close Settings and inspect the center again. Its destination, crossing count and frequency shift should be unchanged.

## Keep the observation

1. Close Inspect. With **Image** selected, choose **Photograph**. Wait for 64 samples per pixel. Read the dimensions and sampling report.
2. **Save PNG** downloads the 8-bit SDR Display P3 image. **Save JSON** downloads the view, epoch, detector settings and sampling report. Keep the two files together.
3. Try a different preset. Use **Views → Open photograph** to load the JSON file. Nullray restores the paused view and retraces it at the current window size.

For a link, use **Share view → Copy link**. A localhost link needs a server at that address. Links omit the raster and sampling report.

Missing weight is the fraction of unresolved samples. It gives no bound on their brightness. Even with zero missing weight, fine features can fall between samples. See [controls and diagnostics](design/experience.md), [sampling](numerics/image-formation.md#sampling-and-missing-weight) and [validation limits](validation/coverage.md).
