# Joint geometry tuning: local checks and cluster acceptance

The opt-in policy is `model.joint_finetune: {encoder_norm: frozen_stats}` with
`freeze_encoder=false`, `freeze_backend=false` and no `partial_unfreeze`.
It trains FastViTHD, the adapter, all 24 Omega frame/inter-frame pairs, Camera
Head and the depth part of Dense Head. The confidence projection stays frozen
because the loss does not supervise confidence. Existing v8/default behavior is
unchanged when this policy is absent.

BatchNorm affine parameters are trainable. Every BatchNorm running mean,
variance and batch counter stays fixed, including after `eval()` / `train()`
transitions. The joint policy preserves activation checkpointing for both
Omega attention stacks; it does not enable the research branch's rerouted
attention, memory, cache or Scene Parallel.

## Parameter audit

Constructed the official Apple/Omega modules on the meta device and counted
every trainable tensor. Optimizer prefixes below are disjoint and cover the
complete trainable model:

| Group prefix | Trainable parameters | Tensors |
|---|---:|---:|
| `encoder.` | 121,500,576 | 490 |
| `adapter.` | 1,579,008 | 6 |
| `backend.aggregator.` | 604,764,160 | 866 |
| `backend.camera_head.` | 203,565,065 | 64 |
| `backend.dense_head.` | 32,326,672 | 58 |
| Total | 963,735,481 | 1,484 |

Only 4,112 confidence-projection parameters are frozen. Aggregator count includes
the original camera/register tokens. These counts concern the training model;
they are not an inference speed or memory measurement.

## Executed on 2026-09-24

- Loaded local pinned official weights strictly: 622 Apple encoder tensors and
  1,043 retained Omega tensors. Only the existing, explicit classification and
  DINO/text exclusions apply.
- CPU FP32 forward/backward with 2 frames at 256 x 448, activation checkpointing
  enabled and depth/camera/gradient/point losses completed. Every trainable
  parameter received a finite gradient; all five group gradient norms were
  positive. All 132 BatchNorm persistent statistics/counters stayed identical.
- All 48 aggregator QKV bias tensors had zero-valued gradients. Independent
  checkpoint inspection confirmed that the released aggregator `bias_mask`
  buffers are entirely zero, while the Camera Head uses the ordinary masked-K
  pattern. This is preserved checkpoint behavior, not a detached gradient path;
  no upstream weight or buffer was changed to force a nonzero gradient.
- 13 joint/partial/scene tests passed, including exact stage export/import,
  mixed-view training recovery and the new v8-partial-to-joint initialization.
  The initialization test checks every source-policy tensor and verifies that
  all newly trainable base tensors retain their original values. Optimizer and
  schedule are deliberately new for a new stage.

Diagnostic scripts/logs are local artifacts under
`D:/workspace/FVTR-Omega-assets/validation/longrun-v9/`:
`joint_counts.py`, `joint_smoke.py`, `joint_smoke.json` and `joint_smoke.log`.
The full-model smoke used official base weights and a seeded random adapter;
it is not v8 checkpoint accuracy validation. No full CPU AdamW state was created.

## Required before a long cluster run

The local checks do not validate Ascend kernels, BF16, HCCL, optimizer allocation
or high-frame-count memory. The allocated topology must first pass a short real-data
job covering **2 / 4 / 8 / 16 views**, especially a complete 16-view forward,
backward and optimizer update on every NPU. Check group gradients, numerical
health and device memory after optimizer state has been allocated. Then test
save, dual publication and exact resume with the same topology, and confirm
the fixed 2-view/8-view evaluation identities before the long phase.

Future higher-resolution/memory/SP runs require new configurations and their own
gates. The dormant research branch is not ready to merge wholesale: it predates
the mixed-view scene and recovery contracts, its 96 default memory tokens enter
every Omega layer, and its routed inter-frame path bypasses the existing
activation-checkpoint wrapper. Cache is inference-only. These are separate
research increments, not switches enabled by joint fine-tuning.
