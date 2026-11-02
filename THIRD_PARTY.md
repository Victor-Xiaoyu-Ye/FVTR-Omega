# Pinned upstream sources

| Source | Revision | Included code |
|---|---|---|
| https://github.com/facebookresearch/vggt-omega | b2c61f6631d9f344a2d914bfba5d9529d6fc1d35 | `third_party/omega/vggt_omega` |
| https://github.com/apple/ml-fastvlm | 592b4add3c1c8a518e77d95dc6248e76c1dd591f | official `mobileclip/mci.py` as `third_party/apple/fastvithd.py` |

Each source retains its original copyright notices and license. Model licenses are separate; the Apple model license is included. Do not assume one project-wide license overrides the upstream terms.

Omega modifications include these optional interfaces:

1. `Aggregator.__init__(patch_embed=None)` allows an injected encoder/Identity without allocating the original DINO frontend. Default behavior is unchanged.
2. `DenseHead.forward(grid_hw=None)` propagates an explicit token grid to reshape. Default behavior and all weight shapes are unchanged.
3. `DenseHead.forward(depth_feature_upsampler=None)` optionally restores fused depth features before the existing projection. It propagates through frame chunks; the confidence path and all pretrained parameter shapes remain unchanged. The separately registered v10 module is loaded after the strict pretrained backend, and the default path remains numerically unchanged.

The v10 decoder follows the feature-before-depth PixelShuffle placement observed
in the local Spatial4R `heads/hr_refine_dualdpt.py` reference. Its separable
convolutions, initialization and integration are implemented locally in
`src/fvtr/models/depth_upsampler.py`; no ADS semantic/LLM or S2/S3 memory branch is copied.

`src/fvtr/models/backend.py` preserves original frame/inter-frame ordering and original camera/register semantics. Numerical interface tests cover native/external-grid DenseHead equality and native/external-token aggregator equality. These are operator tests; they do not establish real NPU equivalence.

DL3DV mask semantics and the camera interpretation were checked against https://github.com/CUT3R/CUT3R/blob/main/src/dust3r/datasets/dl3dv.py and its preprocessing script. The online loader here is implemented independently.

Pretrained model origins:

- `facebook/VGGT-Omega`, revision `1041e80fc0e911235d3426b0a3d9a81075111a53`, `vggt_omega_1b_416_reproduce.pt`.
- `apple/FastVLM-0.5B`, revision `16375720c2d673fa583e57e9876afde27549c7d0`, vision_tower tensors extracted from `model.safetensors` without changing tensor values. Classification expansion/head tensors remain in the asset for provenance but are explicitly unused by the S4 encoder adapter.

Downloaded assets and per-file SHA256 are outside Git in the dependency bundle.
# v12 optional local depth feature hook

Omega DenseHead also accepts an optional depth-only S2/S3 refiner with explicit
batch/view chunk slicing. The original parameters, default computation and
confidence path are preserved. Implementation of the local refiner lives in
`src/fvtr/models/depth_skip.py`; it is inspired by the reference Spatial4R
high-resolution residual path, and does not copy its attention or ADS branches.
