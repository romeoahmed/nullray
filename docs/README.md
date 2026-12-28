# Nullray documentation

## Observe

- [Run Nullray](../README.md#get-started) and [follow a ray](first-observation.md). Compare a bright arc with the center of the image, then export a photograph.
- [Follow a light echo](design/experience.md#follow-a-light-echo) to see when light from one flare arrives on different paths.
- [Controls and diagnostics](design/experience.md) explain navigation, false colors and the difference between camera motion and observer motion.
- [Coverage](validation/coverage.md) lists what the tests establish and where the model has limits.

[Compare two geometries](design/experience.md#compare-geometries) with a [vacuum critical curve](physics/spacetime.md#vacuum-critical-curve), or [open a recorded photograph](first-observation.md#keep-the-observation).

## Understand the image

| Question                                             | Read                                               |
| ---------------------------------------------------- | -------------------------------------------------- |
| What do the units, horizons and block labels mean?   | [Spacetime](physics/spacetime.md)                  |
| Which ray reaches a pixel?                           | [Observers and cameras](physics/observers.md)      |
| Where does the light originate?                      | [Disk, jets and sky](physics/emission.md)          |
| How do frequency, intensity and polarization change? | [Radiative transfer](physics/transport.md)         |
| What changes in a refracting medium?                 | [Single-frequency plasma](physics/plasma.md)       |
| How does a ray cross a horizon or find a source?     | [Integration and events](numerics/geodesics.md)    |
| How are diffuse light, stars and folds filtered?     | [Filtering a lensed sky](numerics/sky.md)          |
| How can one star form several images or a ring?      | [Schwarzschild lens map](numerics/stellar-lens.md) |
| Why can a photograph have missing light?             | [Image formation](numerics/image-formation.md)     |

## Work on the renderer

[Development](engineering/development.md) covers setup and conventions. [Architecture](engineering/architecture.md) follows a scene from the browser to the worker. [Shader contracts](engineering/shaders.md) cover GPU arithmetic and memory layout. Choose [checks and measurements](validation/methods.md) for the change.

Keep equations with the model, implementation status in coverage and data provenance in [NOTICE](../NOTICE.md). Coding agents start with [AGENTS.md](../AGENTS.md).
