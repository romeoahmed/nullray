# Nullray

Trace light through Kerr–Newman spacetime in your browser. Inspect individual rays, compare two geometries or save a photograph with the settings that produced it. Nullray is an unreleased prototype built with TypeScript and native WebGPU.

![A warm disk crosses the dark center. Light from its far side forms arcs above and below the disk.](docs/media/classic-disk.png)

[Classic disk](docs/media/classic-disk.png) · [Settings and sample report (JSON)](docs/media/classic-disk.json) · 4K (3840 × 2160) · 64 samples per pixel · SDR Display P3

## Get started

Use Node.js 26+, pnpm and a browser with [the required WebGPU features](docs/engineering/development.md#native-browser-baseline). From a local checkout, run

```sh
pnpm install --frozen-lockfile
pnpm dev
```

Open the URL printed by Vite. Choose **Views → Classic disk** and then **Inspect**. Compare the center ray with one from the bright upper arc. The two rays end in different places, yet both collect light from the disk.

[Follow a ray and save a photograph](docs/first-observation.md) · [Controls](docs/design/experience.md) · [Model and limits](docs/validation/coverage.md)

<details>
<summary>See the blue jets above and below a Kerr disk</summary>

![A warm, tilted disk crosses two blue jets. A thin arc of light wraps around the dark center.](docs/media/blue-jets.png)

[Blue jets](docs/media/blue-jets.png) · [Settings and sample report (JSON)](docs/media/blue-jets.json) · 4K (3840 × 2160) · 64 samples per pixel · SDR Display P3

</details>

To revisit either photograph, save its JSON file and choose **Views → Open photograph**. Nullray restores the scene and time, then traces a fresh image at the current size.

## What the image means

The observer's position and velocity affect which light arrives and at what frequency. A bright arc can be another image of the disk. Its outline alone cannot locate the event horizon. Use **Views → Capture boundary** to compare a vacuum capture mask with a [critical curve](docs/physics/spacetime.md#vacuum-critical-curve) computed from photon orbits.

- In **Views → Light echo**, move **Epoch** from 143 to 148 M to see the same flare arrive along two paths.
- In **Views → Inside the ISCO**, the emitting surface extends inside the innermost stable circular orbit. Set **Settings → Detector → Shutter time** from 1.25 M to zero to compare the time average with an instantaneous image.

Each scene uses a fixed geometry and prescribed matter distributions. You can explore other spacetime regions, linear polarization in vacuum and refraction at a single radio frequency. [Coverage](docs/validation/coverage.md) describes which predictions have independent checks and where the calculation can fail.

## Development

Run `pnpm build` for static checks and a production build. Use `pnpm test:cpu` for CPU tests alone. The full suite (`pnpm test`) requires Chromium and a WebGPU adapter. See [development](docs/engineering/development.md) for all commands and the [validation matrix](docs/validation/methods.md#checks-by-change-type) for targeted checks.

When reporting a problem, include a view link, browser, GPU, steps and expected result. For a photograph, attach the PNG and JSON together.

[Documentation](docs/README.md) · [Architecture](docs/engineering/architecture.md) · [MIT license](LICENSE) · [Credits and licenses for images, data, fonts, icons and shaders](NOTICE.md)
