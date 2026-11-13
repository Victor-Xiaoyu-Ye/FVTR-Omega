# Final4096 matched reconstruction evaluation

This is an inference study, not another training stage. The original checkout is
`/cache/yexiaoyu/FVTR-Omega`; no additional worktree or altered cluster entry flow.
Training throughput and DI are platform monitoring only and are not paper/site results.

## Scope

- Models: Fovea3R final4096, original Omega 416-Reproduction, official DA3-GIANT.
- Content W×H: 876×584, 1314×876, 1752×1168; views: 1, 2, 4, 8, 16.
- 45 model/case cells, 48 fixed windows each, plus native16 SP8 timing for ours.
- Eight nodes execute independent lanes. Each case's three models run sequentially
  on the same node; its eight cards each evaluate six nonduplicated windows.
  There is no 64-rank distributed model barrier during SP1 measurements.
- Each device measures its first window with 10 warmups and 50 iterations. Timing
  includes depth/cameras/full-resolution FP32 unprojection, excludes data I/O,
  preprocessing, transfer, scoring and publication. Raw timings and hardware are saved.
  Native16 SP8 measures the same eight windows on the same node and reports scene
  critical-path latency, per-card memory and card-seconds. It is not single-card speedup.
- Existing DINO/pool4 training and completed measurements are not rerun.

## Metrics and fair comparison

All models use identical RGB content and ordered windows. Native source content
is cropped out of its old padding, then explicitly resized, never upsampled.
RGB uses antialiased bilinear half-pixel sampling; depth/mask nearest-exact;
intrinsics receive the same half-pixel affine transform. Per-model padding is
64/16/14 aligned for ours/Omega/DA3 respectively and removed before scoring.
Every result records content and network dimensions. These are matched-content
measurements, not equal padded-pixel counts. DA3 never internally resizes to 504.

The new common protocol uses one median GT/prediction depth-ratio scale per window
and independently expresses predicted and GT geometry in their first-camera frames.
That single scale also rescales predicted camera translations. No per-frame scale,
ICP, GT poses/intrinsics as model inputs, or confidence-based masking is used.

Outputs include AbsRel, delta1, boundary AbsRel/log-gradient error, all-pair relative
rotation and translation-direction errors, pose AUC, camera-center metric error,
metric correspondence errors, sampled cloud accuracy/completeness/Chamfer and
precision/recall/F1 at 1/2/5 cm. At most 50,000 deterministic shared valid-pixel
ordinals supply each visible-surface cloud. This is not official ScanNet++ whole-mesh
evaluation. Old target-normalized training validation scores must stay in separate tables.
Static GT camera pairs are excluded only from translation-direction/AUC, with counts.

The three-model comparison is pretrained references versus our adapted checkpoint,
not matched pretraining/training data. Hardware differences retain quality results
but suppress cross-model speedup. Single-view relative pose is undefined, not zero.
Device OOM records capacity_limit without reducing resolution/views. Other exceptions
remain failed; incomplete 48-window cells never enter quality averages.

## Preparation and recovery

Only the SHA-fixed manifest, fixed windows and 12 validation-scene records are staged.
No source audit, raw-depth repair, exhaustive geometry edges or window search is run.
RGB/depth remain online and are SHA-checked by the existing reader. Base weights and
the 11.6 GB final checkpoint are reused from each node's verified local cache.

DA3 is optional isolated inference code, pinned to official source
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` and HF revision
`7cd62ae9315b9dff094d2d300e4ad012640607dd`. Official runtime source and its license
ship with the repository in `third_party/da3`; the inventory verifies every source
file. The user supplies the two unmodified HF files, `model.safetensors` (5.42 GB)
and `config.json`, under the existing **plural** `dependencies` path:

`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/dependencies/v1/DA3/`

The launcher stages them from that OBS directory and reuses verified local files.
No GitHub/Hugging Face access is needed on the cluster. Manual staging is optional:

```bash
python scripts/prepare_da3.py \
  --local /cache/yexiaoyu/fvtr_omega/dependencies/da3_giant_v1 \
  --weights-root obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/dependencies/v1/DA3
```

`check_paper_dependencies.py` checks the installed environment before staging large
weights. It verifies DA3 imports, JPEG/EXR geometry decoding and exact cloud-neighbour computation. Compatible
installed packages are reused; the default `INSTALL_EVAL_DEPS=1` installs only
missing dependencies through the cluster's configured intranet pip index. No public
index is specified. It does not upgrade existing packages or replace Torch,
torch-npu, NumPy or CANN. Set `INSTALL_EVAL_DEPS=0` for check-only operation;
missing/incompatible packages produce an explicit early failure. The optional
requirements are listed in `requirements-da3.txt`; do not reinstall the full
training environment or install the upstream DA3 package with CUDA/3DGS extras.

CPU-only preparation/publication/wait stages use all-card supervised
keepalive with deadlines. Before reading expensive windows, each replica runs its
actual loaded model on a tiny two-frame tensor and checks finite valid outputs.
This does not replace a real NPU validation claim: GIANT real weights have not been
run on 910B during local development; CPU tests use geometry fixtures and official
small-model random forward, and GIANT checkpoint shape/alias validation.

Each cell saves replica logs/progress/results and six fixed RGB/GT/full-prediction/error
montages plus paired visible-cloud PLY files (windows 0,8,16,24,32,40). They are published
to owner OBS and platform output after that cell. Failed cells do not erase earlier
ones. The final report distinguishes complete, capacity_limit and partial_failed.

`RESUME=1` restores completed cell JSON evidence from owner OBS and validates model,
window, code and timing identity before reuse; current summary copies are republished.
Historical preview assets remain at their owner paths. A changed scientific plan/code
requires a new CAMPAIGN_ID. A fresh MATRIX_ATTEMPT_ID isolates node-completion receipts
after restarting the same plan. Node count may be 1–15 with eight devices per node;
changing node placement is a new plan, hence a new campaign.

## Launch on all eight ModelArts workers

Pull the updated main checkout using the existing startup flow, then execute the
same command on every worker; VC_TASK_INDEX supplies each distinct node rank.

```bash
CAMPAIGN_ID=paper_final4096_20261113_01 \
MATRIX_ATTEMPT_ID=paper_final4096_20261113_01_a1 \
NNODES=8 NPROC_PER_NODE=8 RESUME=1 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/measure_paper_matrix.sh
```

The default DA3_ROOT is the exact OBS prefix above. A restarted same campaign
should use a fresh attempt suffix, e.g. `_a2`; do not run two attempts
concurrently against the same campaign. Completed SP1 and SP8 cells are reused when their full identity matches. Each cell has a 90-minute wall deadline (below the platform's two-hour idle cutoff); coordinator
wait is bounded and reports available nodes. GPU workers are isolated process groups
and cleaned before CPU keepalive restarts.

Owner output prefix:
`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/measure_paper_matrix_<CAMPAIGN_ID>/`

- `cells/<resolution>_<views>_<model>/cell.json`: full quality/timing/replica evidence.
- `cells/.../replica*/samples/`: shared-protocol PNG/PLY previews.
- `attempts/<MATRIX_ATTEMPT_ID>/nodes/`: per-node completion and cell hashes.
- `attempts/<MATRIX_ATTEMPT_ID>/logs/node*/`: CPU dependency/staging/publication logs.
- `attempts/<MATRIX_ATTEMPT_ID>/report/{matrix.json,report.html}`: paper/site import.

Current native final4096 results are already in the paper/site. These new cells stay
pending until the report is returned; no projected accuracy or speed is filled in.

Primary model reference: https://github.com/ByteDance-Seed/Depth-Anything-3
