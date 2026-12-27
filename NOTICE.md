# Third-party attribution

The [MIT license](LICENSE) covers Nullray's original code and documentation. The following material retains its own terms.

## Interface

The interface uses named icons from [Lucide](https://lucide.dev/license). [Lucide's license file](public/licenses/Lucide.txt) includes the ISC terms for Lucide and the MIT terms for icons derived from Feather.

[Geist](https://fontsource.org/fonts/geist) and [Geist Mono](https://fontsource.org/fonts/geist-mono) are distributed through Fontsource. The browser loads the Latin variable-weight WOFF2 files locally. The [Geist](public/licenses/Geist.txt) and [Geist Mono](public/licenses/Geist-Mono.txt) notices reproduce the SIL Open Font License 1.1 and the authors' copyright statements.

## Example photographs

[Classic disk](docs/media/classic-disk.png) and [Blue accretion flow](docs/media/blue-accretion-flow.png) are rendered with Nullray, © 2026 Romeo Ahmed, and distributed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). They use the HYG catalogue and CIE colour-matching data credited below. The renderings apply Nullray's source, spectral and display models to those data.

## Photographic tone mapping

The highlight shoulder in [present.wgsl](src/gpu/wgsl/passes/present.wgsl) adapts the peak-compression and neutral-highlight construction of the [Khronos PBR Neutral tone mapper](https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral), copyright 2024 The Khronos Group, Inc., under [Apache-2.0](public/licenses/Khronos-Apache-2.0.txt). Nullray omits the surface-reflection offset, changes the compression/desaturation parameters and applies the shoulder to Display P3 with an explicit SDR/HDR content peak. Only the shoulder is adapted. No Khronos endorsement is implied.

## CIE 1931 standard colorimetric observer

[cie1931.ts](src/data/cie1931.ts) reproduces the [CIE 1931 colour-matching functions for the 2° observer](https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer). The International Commission on Illumination (CIE, Vienna, Austria) published the [dataset](https://doi.org/10.25039/CIE.DS.xvudnb9b) in 2019 from Table 6 of CIE 018:2019. The [metadata](https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv_metadata.json) specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for these data. That license applies to this conversion.

The [original CSV](https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv) has SHA-256 `fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1`. The conversion preserves all 471 triples. Row zero corresponds to 360 nm and the last row to 830 nm in steps of 1 nm. No CIE endorsement is implied.

## HYG star catalogue

[bright-stars.ts](src/data/bright-stars.ts) and [faint-stars.bin](src/data/faint-stars.bin) adapt [HYG Database 4.4](https://codeberg.org/astronexus/hyg) by David Nash / Astronexus. The [catalogue license](https://codeberg.org/astronexus/hyg/src/commit/53e3df311869e813ace5f1ad2ec4ce909f13256c/data/hyg/CURRENT/LICENSE) is [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which applies to the bundled catalogue and its adaptations. No endorsement is implied.

### Pinned source

Use the original HYG catalogue in [`data/hyg/CURRENT/hyg_v44.csv.gz`](https://codeberg.org/astronexus/hyg/media/commit/53e3df311869e813ace5f1ad2ec4ce909f13256c/data/hyg/CURRENT/hyg_v44.csv.gz) at commit `53e3df311869e813ace5f1ad2ec4ce909f13256c` of 2026-07-12. The link resolves the Git LFS object. The same repository hosts a separate AT-HYG/HYGLike dataset. The [HYG notes](https://codeberg.org/astronexus/hyg/src/commit/53e3df311869e813ace5f1ad2ec4ce909f13256c/data/hyg/README.md) describe duplicate removal, labels and astrometric changes.

| Artifact                  |      Bytes | SHA-256                                                            |
| ------------------------- | ---------: | ------------------------------------------------------------------ |
| Upstream gzip             | 13,636,362 | `00b349893b9a53106dd488d8371e8d2fa586043e500bb3cdb8bff3931682197d` |
| Decompressed CSV          | 33,929,696 | `ea0e1699a1e7d48daa197b5fe567fcf447420e367f37619862ee1d6f077599cd` |
| Bundled faint-star binary |  1,586,352 | `ff74992bccb2773567a2d901b64ad58de42c3eee1fadc742a6d30c3b886cd886` |

### Selection and conversion

Decode the gzip as UTF-8 CSV with a header. Keep row order. Exclude the Sun (`id = 0`) and select finite apparent visual magnitudes $m_V\le10$. This retains 108,067 of the 119,614 data rows. The fields `rarad` and `decrad` give right ascension and declination in radians in the catalogue's J2000 frame.

- For the 8,920 bright sources with $m_V\le6.5$, retain `[id, rarad, decrad, mag, ci]` without additional rounding. Keep `null` for the 40 missing B−V color indices.
- For the 99,147 fainter sources, store four little-endian f32 values per star. Use `rarad`, `decrad`, `mag` and the estimated temperature in kelvin, in that order. Compute the [Ballesteros approximation](docs/physics/emission.md#distant-sky) in binary64 before rounding to f32. Use 6500 K for the 319 missing colors. Each record occupies 16 bytes. The file contains no header, identifiers or padding.

The [sky model](docs/physics/emission.md#distant-sky) supplies the blackbody approximation, flux normalization and diffuse background.

## Milne scattering atmosphere

[src/data/milne.ts](src/data/milne.ts) records selected numerical results for the nonmagnetic conservative atmosphere (h = 0) from Table 4 of N. A. Silant’ev, G. A. Alekseeva and Yu. K. Ananjevskaja, [“Radiation intensity and polarization in an atmosphere with a chaotic magnetic field”](https://doi.org/10.1093/mnras/stz123), MNRAS 484, 2786–2792 (2019). The paper is © 2019 The Author(s), published by Oxford University Press on behalf of the Royal Astronomical Society. The numerical intensity and polarization values at the selected angular nodes are retained. Nullray interpolates Stokes intensities and normalizes the hemispheric flux. No article prose or implementation code is included.
