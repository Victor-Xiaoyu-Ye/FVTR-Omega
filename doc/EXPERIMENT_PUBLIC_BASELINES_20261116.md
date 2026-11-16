# Additional public-model inference, 2026-11-16

Scope: expand Table 1 with public pretrained VGGT-1B, Pi3X and MapAnything
V1.1. No optimizer or target-domain adaptation runs in this campaign. The user
allocated 24 hours and requested serial background model downloads.

## Scientific comparison

- RGB only, content 1752 x 1168, 1/2/4/8/16 frames, 48 fixed windows per cell.
- Reuse the original ordered frame identities and sealed RGB/depth/camera bytes.
  The new public WAI mirror matches all 3234 consumed payload hashes (1078 frames).
- The restored metadata bundle is
  `5f7bd8eafc2418f6e8542a3d1db05e6cd4cbe1ade44c05528d2ffcc425e883cc`.
  Original 8/16-view JSON files were unavailable locally; their exact ordered
  windows were recovered from matching archived ours and Omega result rows.
  Both new and original window hashes, and the recovery provenance, are retained.
- Use explicit patch14 padding, no hidden image-loader resize. The common scorer
  uses one window depth scale and the first-camera gauge, without GT inputs,
  per-frame alignment, ICP or model-confidence filtering.
- Pi3X and MapAnything predict ray geometry. Their adapters derive intrinsics
  from predicted rays and use the common depth/K/pose cloud protocol; these are
  not evaluations of their native free-ray point maps or a fused-mesh benchmark.
- Eight independent NPU replicas divide the same 48 windows. Any missing,
  failed, nonfinite or capacity-limited replica prevents a complete-cell mean.
- This campaign is quality-only: the new machines use Torch/torch_npu 2.9.0 and
  CANN 8.5.0. Do not merge these measurements with historical 2.7 inference-time
  comparisons. Public pretrained baselines must remain labelled as such beside
  the adapted student model.

## Execution

Optional entry points are `scripts/measure_extra_baselines.py` (one replica) and
`scripts/run_extra_baselines.py` (bounded independent cases). Existing training
contracts and default historical matrix behavior are unchanged.

The two machine allocations are 8 x 910B1 each. The producer downloads VGGT,
Pi3X, then MapAnything, one model at a time; HTTP ranges within that one model
are concurrent and resumable. Each checkpoint must pass its pinned full SHA256.
The producer evaluates VGGT and MapAnything; the consumer stages the verified
Pi3X artifact from the new personal OBS prefix and evaluates Pi3X.

Campaign: `public_baselines_20261116_01`, deadline Unix `1794915126`.
Remote cache: `/cache/yexiaoyu/fvtr_omega/inference_baselines_20261116`.
Results: `obs://bucket-2565/y00856278/y50046448/fvtr_omega/runs/public_baselines_20261116_01/`.
Weights: `obs://bucket-2565/y00856278/y50046448/fvtr_omega/dependencies/inference_baselines_20261116/`.

Private host orchestration and tunnel scripts live outside Git under
`D:/workspace/FVTR-Omega-assets/validation/fair-sft-access-20261116/`.
They carry no stored proxy credentials. Download networking relies on the local
PC's authenticated proxy through a loopback-only SSH reverse tunnel; the PC must
remain awake and connected until downloads finish. No training process starts.

One machine's root volume is full. All temporary files, HF caches, OBS logs and
CANN work/cache/log directories are explicitly under `/cache`. `HOME` is not
changed. The CANN work directory override is required even when TMPDIR is set.

The user explicitly disabled keepalive on these two SSH allocations. The consumer
supervisor was restarted after its old keepalive exited; the producer's future
waiters use an exact-output-directory policy. Default ModelArts behavior remains
unchanged. A read-only local monitor checks both machines every20minutes until
the original deadline; it does not extend the campaign.
Per-case deadlines and campaign-owned process cleanup bound resource use.
Publication has finite retries and preserves local evidence for later replay;
an output-service error cannot turn a failed case into a quality result.

## Validation boundary

CPU adapter/provenance/scoring/queue tests passed. Full upstream architectures
also completed small random-weight NPU operator smoke forwards. Random-weight
smokes are not pretrained quality evidence. Real checkpoint acceptance and
native-resolution results are produced only after the downloads complete.

No additional numeric row is accepted into the paper until its complete 48-window
receipt and qualitative outputs have been reviewed.

The background supervisors were initially started on both allocations and observed healthy
on 2026-11-16: producer PID 1991032 and consumer PID 4072678. Both reported all
eight keepalive workers active while waiting for verified weights. The campaign
receipt and deployed source archive were published and the receipt read back
successfully. The archive SHA256 is
`9fb13794ad88d1a14320079cb46dd4dc65b9a6b717dc6f466971d599712af9cd`.
That paragraph records the initial launch, before the explicit keepalive override.
At20:05CST on2026-11-16, pretrained VGGT native1/2/4/8-view cells had each completed
all48windows. Per-case elapsed time is not resident-input inference latency.
These outputs still require scientific review before promotion into the paper.

The extended serial download order is Pi3 then StreamVGGT then Fast3R, after all
three original checkpoints finish. Pi3 and StreamVGGT have pinned official sources,
strict checkpoint-shape checks and optional adapters. Fast3R remains pending
prediction-only camera/postprocessing validation. CUT3R is deferred: the official
download is quota-limited and its pure-Torch positional encoding needs an NPU-safe
signed-coordinate implementation. Deferred models are not fabricated results.
Lower-resolution cells reuse the established876x584 and1314x876 content settings,
the same48windows and a separate frozen evaluation checkout.
