# Pinned Depth Anything 3 source

Upstream: https://github.com/ByteDance-Seed/Depth-Anything-3

Revision: `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`.
The 93 Python/YAML files under `src/` are unmodified upstream Git blob bytes;
`LICENSE` is the upstream Apache-2.0 license. `source_inventory.json` records every
runtime file and its SHA256. The preparation script additionally pins the inventory
SHA, and refuses changed, missing or additional runtime source files.

This source travels with the FVTR-Omega checkout. Cluster preparation needs no
GitHub/Hugging Face access. It copies these small files locally and reads only
`config.json` and `model.safetensors` from the user-provided OBS directory.

Geometry baseline: `depth-anything/DA3-GIANT`, Hugging Face revision
`7cd62ae9315b9dff094d2d300e4ad012640607dd`.

- `config.json`: SHA256 `74626a50d6dee2a11820291a4305c1a34aa5adc4f7260908bbdbc9a939ba8e93`
- `model.safetensors`: SHA256 `1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001`

No model weights are stored in this Git directory. The FVTR adapter invokes the
official tensor network directly, with ImageNet normalization, explicit patch14
padding, first-view reference, no GT camera conditioning and no Gaussian output.
The public API's CUDA dtype probe and default image resize are not invoked.

The official checkpoint stores one copy of a LayerNorm shared by four auxiliary
head modules. The adapter reconstructs only genuine shared-Parameter aliases and
then loads the full state strictly; no unrelated missing keys are tolerated.
