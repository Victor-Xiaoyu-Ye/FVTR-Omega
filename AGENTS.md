# Working agreement

2026-11-14 v19 attempt02 stopped before training: node2's8 ranks fail only the
legacy camera_rotation_deg common-state step2 (.004099deg difference). Other
listed comparisons pass; this is not evidence of OOM or divergent optimization.
Gate v6 keeps .001deg and all output/loss/gradient/Adam checks. Whole-window
rotation is recombined from existing sign-aligned atan2 reference/nonreference
means with the actual trusted window view count. Legacy FP32 acos is retained
as finite-required diagnostic, not a veto; CPU regression reproduces its
near-identity conditioning issue, not the exact unavailable NPU tensors.
Production src/training metrics and scientific resume contract stay unchanged.
Old gate policies cannot satisfy new acceptance. Same suite and checkout,
RESUME=0/pilot, new ABLATION_ATTEMPT_ID=ablation_20261114_03; retain caches and
launcher evidence. Actual new NPU acceptance still requires rerun.

2026-11-14 follow-up allocation: eight nodes plus three nodes, available less
than three days. See doc/EXPERIMENT_PAPER_FOLLOWUP_20261114.md. Eight-node v19
defaults to no_spatial_recovery then no_query_context, each4096 updates from
the SAME pinned joint4 final1800 as the historical full model; no_scene_context
is optional. No additional seeds or rerun of completed encoder controls.
Explicit module_ablation retains state but freezes/bypasses disabled paths;
it does not change default/full behavior or relax exact resume. New variants
need fresh SP/capacity/real pilot checks, while sealed input metadata is reused
without geometry/window search. Three-node DTU is audit-first, fixed4 then16
views; not official49-view reproduction, no upstream-unseen claim. Prioritize
new module and external-domain evidence in the main paper; detailed scans and
execution settings in supplement. Prepared experiments are not measured results.

2026-11-14 reviewed evidence supersedes historical pending statuses below.
Read doc/EXPERIMENT_LEDGER.md, RESULT_PAPER_MATRIX_FINAL4096.md and
RESULT_PAPER_V18_THREE_ARM_FINAL.md first. Main16 final4096 is complete;
43/45 inference quality cells and native16 SP8 timing are complete. DA3 native8
is capacity_limit and native16 remains failed (allocation failure followed by
AICPU timeout); preserve both missing results. Native16 matched SP1 latency is
19.143x faster than Omega, but low-resolution depth loses across every view count
and native16 allocated memory exceeds Omega. No universal accuracy/memory claim.
All three DL3DV controls complete; simple FastViT transfer is a negative fixed-budget
control, with incompatible full-rank hardware for timing. Current paper retains
Omega global attention; Scene Tokens condition it, not replace it. Keep five protocol
families separate, especially old normalized validation vs new GT-scale-aligned
visible-cloud metrics. Formal full-mesh/generalization/module-retraining evidence
remains incomplete. Training DI/throughput is platform-only, never paper/site evidence.
This documentation update changes no production code or scientific resume contract.

2026-11-13 evaluation runtime: cluster pip has an intranet index, but no public
model/source access. DA3 source is vendored; user supplies config.json and
model.safetensors under fvtr_omega/dependencies/v1/DA3 (plural dependencies).
Use check_paper_dependencies before staging: reuse healthy installed packages,
install only missing optional runtime packages via configured pip, preserve
platform Torch/torch-npu/NumPy. No HF/GitHub download in cluster launch.

2026-11-13 final4096 evidence supersedes the incomplete-main16 status below.
Read doc/RESULT_MAIN16_V17_FINAL.md and latest PROJECT_CONTEXT. Training and95
evaluation JSONs complete; actual parent joint4. Main16 depth20.095%/rotation45.245%
improvement versus its initialization,edge only2.472%. Matched8v improves over
joint8,without proving individual module gains. No new inference timing or formal
fused-cloud benchmark; local empty/truncated preview exports must not be reused
as valid arrays. No all-rank final receipts/checkpoint payload in this local copy.
This result review changes no model,training,configuration or restore contract.

2026-11-13 manuscript scope supersedes the earlier sparse-target requirement:
the user selects the CURRENT architecture for the paper. Retain Omega's existing
frame/global schedule on FastViT's compact grid; replacing most global layers is
an optional profiling-driven follow-up, not a required unfinished paper module.
Scene Tokens provide conditioning, not a demonstrated global-attention saving.
Describe compact encoding, retained cross-view reasoning and local high-resolution
recovery; SP is execution support. Main text is a scientific argument and matched
evidence, not a technical report. Hyperparameters/additional controls go in the
supplement; run IDs/audits/receipts/fault histories stay in internal notes.
Do not promote the incomplete main16 export to final results or claim measured
speedup from 16x patch reduction. This editorial update changes no training code.

2026-11-13 paper followup: actual suite paper_20261111_02 pool4 completed2000
and independent measurement, all24 receipts and3 launcher exits verified. Final
collector failed because native history mixes16 B1+8 B2 while pool4 uses24 B2.
Keep strict compare default. paper_comparison allows only device_name differences
to produce quality-only with null timing/memory/speedup and explicit pending;
software/type/precision/windows/tasks remain strict. Whole matched environment
groups can have independent timing tables; never cherry-pick ranks automatically.
Explicit PAPER_REUSE_POOL4=1 binds reviewed small history evidence to suite_02,
continues fromFastViT with fresh launch/measurement IDs; no rerun of either DINO
control. See RESULT_PAPER_V18_POOL4 and latest EXPERIMENT_PAPER_V18 command.
Only scripts/tests/docs change; active main16 scientific source remains unchanged.

2026-11-12 user supersedes earlier v18 two-seed plan: single seed3407 only;
do NOT rerun completed DINO native. Same checkout/entry train_paper_v18.sh,
PAPER_PLAN=controls_followup/PAPER_SEEDS=1: pool4 -> FastViT -> native joint8
and joint4 measurements -> Omega1/2/4/8 measurements. Keep SUITE_ID=paper_20261111_01,
fresh launch/measurement IDs paper_20261112_controls_01; see v18 protocol.
Before GPU work, validate the pinned DINO measurement and original completion
evidence; dual-publish a small historical evidence bundle under report/history.
This is reused old timing, not a new measurement or proof of old platform access.
No checkpoints/PLY copying or fabricated current-run completion. Keep comparison
compatibility checks. Each new arm runs capacity3 -> pilot64 -> final2000 -> measure.
Final16 comparison waits for accepted trained weights; no seed-variance claim.
Do not change the active eight-node scientific source or launch workflow.

2026-11-12 preparation CPU fix: latest ps is CPU-bound ~one core for99min, not
proof of a particular remote stack. Native16 recovery stages exact reviewed4/8
anchor bundle pins instead of re-enumerating windows. Exact16 plans now shard
by node and spawn CPU workers, dual-cache full ordered lists with parent/record/
policy/algorithm SHA. Prepared-record equality removes redundant camera/window
replay; semantic memo always rechecks all payload SHA. Keep geometry/provenance/
exclusion checks and old algorithms; scientific source and device gates unchanged.
User requires restart, never hotpatch runningworkers. Same checkout/launcher,
samecampaign, freshcapacity prep_03 andinput recovery_03; reuse old state_04.
See doc/EXPERIMENT_MAIN16_RECOVERY.md for the full command. No NPU acceptance or
cluster timing claim from local tests. Training reader checks remain unchanged.

2026-11-12 runtime reuse correction: old receipts use torch.__version__, not
distribution metadata. User metadata2.7.1 differs from old runtime2.7.1+cpu;
three allocator env values match(null). Collect actual runtime version without
stripping build suffix; reject real changes and report recorded/current fields.
Use original runtime_memory_policy for fixture evidence, not the new helper.
Retry same campaign/pilot/RESUME=0 with fresh CAPACITY_ATTEMPT_ID runtime_02;
keep old source attempt state_04 and all data caches. See recovery protocol.

2026-11-12 main16 recovery: read doc/EXPERIMENT_MAIN16_RECOVERY.md. Export proves
all64 state_04 SP-v5 and native16/SP8 three-update synthetic capacity passed;
real training did not start. Preparation processed878/951 with6 failed scenes.
New campaign explicitly reuses verified old device evidence and v4 geometry
chunks, never bypasses gates by a Boolean alone. New v5 input recipe quarantines
only non-fixed16-anchor scenes with complete verified geometry-failure evidence;
I/O/decode/hash/shape/unknown errors remain fatal and publish immediately.
Old1/2/4/8 and selected16 anchors stay fixed; exclusions and source evidence are
published. Do not call this identical full-data continuation or repaired GT.
User requests convergence rather than a24h cap: explicit first budget4096,
real64pilot then full run; convergence and gains require actual validation.
Keep standard checkout/entry; stop old workers before updating their source.

2026-11-11 v18 collection fix: DINO native seed3407 completed2000 and independent
measurement; all24 exported ranks synced, all3 launchers exited0. Pool4 has only
launcher preparation. The collector incorrectly required historical phases in
the NEW allocation's OUTPUT_URL, and nonleader nodes advanced before node0's
collection finished. scripts/paper_collection.py records per-root availability/
SHA; explicit current phase still requires two identical copies. Historical
missing copies remain pending and OUT of tables; conflicting copies/access
errors still fail. All nodes synchronize collection success/failure under fresh
PAPER_ATTEMPT_ID before advancing. No production/scientific source changes.
Resume at control_dino_pool4_s3407, pilot/RESUME=0 while launcher-only, preserving
the completed DINO run. Read doc/RESULT_PAPER_V18_DINO_NATIVE.md and v18 protocol.

2026-11-11 latest main16 norm_03 evidence supersedes v4 below: step1 passes on
all64 ranks; independent step2 trajectories fail on a bounded DPT gradient spike,
an inherited Scene Token Adam difference, and eight ranks' degree metric. Gate v5
separates common-state SP1/SP2 steps1/2 from the genuine continuous two-update
trajectory. Common step2 MUST restore SHA-checked SP1 step1 model/Adam/scheduler/
per-rank RNG exactly; keep strict RMS AND Linf there. The continuous step2 retains
every gradient's RMS, with Linf diagnostic. Require BOTH arms. Inherited parameter
exceptions require the accepted immediately preceding proof, the same old outlier
coordinate, bounded new optimizer increment and both Adam replays, plus whole-
parameter RMS. No name whitelist. Four named rotation metrics use absolute0.001
degrees; encoded poses/losses retain original thresholds. Collect all finite
gradients even if an output/metric fails. Device proof is still pending.
Only scripts/tests/docs change; keep scientific source and active3-node jobs
unchanged. Standard path/entry, same preflight-only campaign, RESUME=0, fresh
CAPACITY_ATTEMPT_ID. Do not promote old or partial receipts.

2026-11-11 latest main16 numeric_02 evidence supersedes v3 below: only3/1576
gradient tensors fail, each one coordinate in FastViT network.7.{0,1,2}.qkv;
relative L2 4.74e-5–5.14e-5. All3 coordinates map to V rows/input column576;
this is a diagnostic clue, not proof of an activation or SP bug. No state error
is included in the complete-step exception. Gate v4 accepts EVERY gradient only
when RMS<=1e-8+1e-3*reference_RMS AND Linf<=1e-5+1e-3*reference_Linf. Keep old
elementwise counts/values as diagnostics, not a separate veto. No whitelist or
runtime threshold fitting. Output/Adam/state/fixture requirements remain.
Collect both finite disposable updates plus exact restore before final collective
accept/reject; runtime/nonfinite still abort, any failed step rejects capacity or
training. See latest main16 protocol. Scripts/tests/docs only; keep active3-node
sources unchanged. Same campaign/RESUME=0/new CAPACITY_ATTEMPT_ID for preflight retry.

2026-11-11 main16 latest numerical evidence supersedes v2 below.70/1576 gradient
tensors fail,282/967037369 elements;24 failures are inter-frame k_norm.bias near
softmax's null direction. Pure relative-L2/exact-zero checks were ill-conditioned.
Gate v3 uses gradient RMS <=1e-8 +1e-3*reference_RMS and an elementwise reference
RMS floor, with unchanged1e-3/1e-5 base coefficients. No ignored tensor list.
Scene geometry_output gradient PASSED; one post-Adam weight differs1.235e-5.
Only permit a previously failing parameter when its gradient passes, whole-tensor
drift is bounded, EVERY outlier has bias-corrected Adam RMS<=eps, and BOTH updates
replay from SHA-checked prior parameters/moments with actual used LR. Preserve
original mismatches/proof in JSON. All other state/output/fixture checks and exact
restore remain. No production model/loss/optimizer change; no NPU pass claim.
See doc/EXPERIMENT_MAIN16_V17.md. Keep v18 active source untouched; eight-node
preflight retry uses same campaign,RESUME=0,new CAPACITY_ATTEMPT_ID.

2026-11-11 v18 control startup fix: remove accidental consolidate_windows=True
from the ordinary DL3DV controls. That option belongs to the explicit recovery/
quality contracts; do NOT enable recovery_experiment or add skip just to pass it.
Six arm/seed configs now exercise the real quality/recovery contract hooks in
tests. Existing per-rank windows and independent measurement collection remain.
The reported failure precedes fresh-run/step0: same suite, start at the failed
control phase with RESUME=0 and a new PAPER_ATTEMPT_ID; preserve prior measurements.

2026-11-11 main16 retry reaches backward comparison: outputs/loss/scale pass,
HF32-off readback is verified, first out-of-tolerance forward boundary is Omega
frame_blocks.18 (not proof of the first nonzero error). First encoder gradient has
18/864 old-elementwise mismatches, max1.769e-4; other gradients were not checked.
See doc/EXPERIMENT_MAIN16_V17.md. Gate v2 separates full-model gradient acceptance:
rtol1e-3/atol1e-5 AND per-tensor relative L2<=1e-3, zero reference stays exact.
No runtime fitting/bypass. Outputs/loss, Adam/parameters, strict SP4/8 fixtures
and exact restore keep original rules. Record all gradients and all finite Adam
state failures in one attempt before collective rejection; no promotion on error.
Only scripts/docs/tests change; production model/loss/reduction/BF16 are untouched.
This is a diagnostic-policy correction, NOT proved NPU root cause or passed64rank
training. Fresh CAPACITY_ATTEMPT_ID, original path and campaign if only preflight
failed. Keep large files on D locally; do not update active worker sources.

2026-11-11 user additionally provides3 nodes/24 NPUs for3–5 days, independent of
the8-node main16 job. Read doc/EXPERIMENT_PAPER_V18.md. Standard-path v18 suite
remeasures native v16/Omega and trains matched fresh-base DINO native/pool4/FastViT
controls,2000 updates each,two seeds,learned recovery in BOTH compressed arms.
Reuse SHA-pinned snapshots; no full audit. Stage all nodes before rendezvous.
Old active source/resume contracts remain pinned; optional new model policies
change scientific source. No local CPU check implies NPU/OBS acceptance.
This suite does not claim Scene/Memory causal ablations, sparse-global acceleration,
DA3 or external official benchmarks are complete.

2026-11-10 main16 device preflight stopped at SP2 depth comparison on all64 ranks,
before native16 capacity or training. See doc/EXPERIMENT_MAIN16_V17.md: the gate now
explicitly disables NPU HF32 in its own process and saves numeric/boundary evidence;
rtol1e-4/atol1e-5 and BF16 training remain unchanged. Root cause still needs910B
readback; CPU full-base-weight SP2 passes, not trained-parent/HCCL proof. Legacy
TypedStorage warning was removed without changing tensor dtype/offset/stride.
Retry preflight-only failure with fresh CAPACITY_ATTEMPT_ID, RESUME=0, same entry.

2026-11-10 latest user correction/result review takes precedence over the older
implementation description below. Scene Tokens are intended to REPLACE much of
dense cross-frame attention and reduce SP communication. Current v17 retains19
global blocks and only adds conditioning: call it a quality/SP baseline, NOT the
final sparse-attention acceleration model. No architecture edits in this review.
Read doc/RESULT_QUALITY_V16_FINAL8.md: v16 joint8 has continuous2000 updates,
final/best SHA77969e4fab7922b814086590f5a79b7438291908e9e885c950c9aec513c71cc9.
8v depth improves9.88%, relative rotation24.34%; old4v depth improves4.53%,
edge only0.48%. New detail branch immediate-off effect0.02427%;1v mildly regresses.
Training35.147GiB/reserved66.187%, median5.302s/DI802.72. Measurement incomplete:
node0 preparation has no finish, node2 checkpoint prep, node1 TCPStore timeout.
Do not retrain2000 or invent8v latency. Onlyrank0 training/report receipts are
exported; all-rank completion/payload acceptance for a new parent remains required.

2026-11-10 reviewed implementation OVERRIDES the split-resource sprint below: ALL
8 nodes / 64 Ascend910B cards belong to ONE native16 full-accepted-data joint
experiment. Read doc/EXPERIMENT_MAIN16_V17.md and the latest context/roadmap first.
Normal checkout remains /cache/yexiaoyu/FVTR-Omega; do not mutate an active job's
source. New campaign main16_20261110_01 is weights-only initialization, NOT a
world24 resume. Accept joint8 only with final2000 + full completion evidence;
otherwise use user-pinned joint4 final1800 SHA d3dfac9f...f885df. Never accept
pilot final64 as convergence. Keep original1/2/4/8 anchors and separate16 SHA.
Latest user correction REQUIRES independent Scene Tokens + High-Res Memory +
fixed node-local SP, not just extending views. Candidate: SP8/DP8/accum4 =32
logical scenes/update; SP2/4/8 are explicit supported layouts, not fallbacks.
Reader/encoder/dense heads and Omega queries/MLPs are frame-local. Attention
gathers K/V; only final17prefix and the small CameraHead computation replicate.
Eight independent scene tokens are separate from the existing17 prefix tokens;
64 learned queries read native S2/S3 with Fourier coordinates (no8x8 avg pool).
Scene tokens condition Omega layers4/11/17 and DPT; original19 global layers stay.
New version2 modules add818048 parameters, zero residual init. No cache/ADS.
Full-model trusted4 center-crop SP1/SP2 + realOmega SP4/8 fixtures precede native16 capacity,
then real64rank pilot. No silent topology, frame-count or resolution fallback.
Capacity uses real SP8 loss/model paths, not replicatedSP1 training. Mainline
local implementation / CPU tests / real910B capacity /64rank training /
quality gain must be reported separately. Old scientific-source resumes remain
bound to their old source; keep all old run and checkpoint identities immutable.

All dated entries below are historical; the final steering above takes precedence.

2026-11-09 user has8 nodes/64 NPUs for only a few days. Read
doc/SUBMISSION_SPRINT_64_NPU.md: proposed48–72h parallel main/control/evaluation/
ablation allocation, not an implemented or launched suite. Preserve original8v
world24 resume. Prioritize matched Omega/DA3 quality-latency and continuation
controls; one bounded HR evidence candidate if time.16v/SP/cache remain pending.
Old DINO pooled control lacks the new learned restoration, and native ScanNet++
does not support arbitrary resizing; do not pass off old configs as matched v16.

2026-11-09: read doc/RESULT_QUALITY_V16_PILOT8.md. Joint4 independent measurement
completed with24 ranks/3node receipts:1/2/4v P50=189.916/207.320/312.789ms.
Joint8 has continuous64 steps,8x48-window evals; train35.142GiB/reserved63.851%.
User platform log confirms64 gate passed and automatic resume entered input
verification; final termination cause is absent. Do not attribute it to404/OOM.
First publication previously checksummed each absent destination before copying,
causing repeated404s. Use per-snapshot LIST hints, retain full SHA for existing/new
copies and independent destinations; progress every50 objects. IO-only change,
no scientific source/data/recipe/optimizer changes. Resume original joint8/train
with RESUME=1, fresh preparation attempt, same successful joint4 measurement ID.
Pilot depth mildly regresses; no8v convergence/quality claim.16v/SP/memory pending.

2026-11-07 v16 warm4/joint4 reviewed; read doc/RESULT_QUALITY_V16.md. Continuous
200+1800 updates, same48 windows/12 scenes; depth improves8.32%, edge2.93%,
normal1-cos35.75%, relative rotation5.98%, pointL1 6.50%. Last300 depth gain0.40%,
scene CI crosses0. Detail branch immediate-off difference only0.00633% AbsRel;
do not credit overall gain to it or equate normal loss with angular error.
Training peak26.52GiB/reserved48.14%, not inference. Onlyrank0 completion/report
receipts exported; checkpoint payload/fullworker receipts absent. User logs show
joint4 measurement consensus failed before8v: --config had node-specific paths.
Fix measurement semantic identity, preserve source/weight/window checks.
START_STAGE=measure with fresh MEASURE_ATTEMPT_ID retries timing then8v without
retraining4v or requiring old training files in new OUTPUT_URL. No model/loss/trainer
scientific changes. Recorded scientific source69 files vs local68; exact code
equivalence unproven. Keep standard checkout and quality-first expansion.

2026-11-06 latest user steering: prioritize actual quality and keep increasing
modules/views when measured memory permits. Read doc/PLAN_QUALITY_SCALE.md.
This supersedes E1/SP2 as a prerequisite for every expansion and one-component
ablation before each advance. Next candidate: true /8+C192 and /16+C384 detail
restoration with coarse/GT edge/multiscale/normal supervision, short frozen
warmup then joint tuning; keep Omega24 pairs, full v14 weights and existing Late.
Prepare real8v concurrently, then16v maximum; use short complete-update capacity
checks, insert E1/SP only when needed, and never silently lower views/resolution.
SP correctness checks remain required when SP is introduced. Significant quality
gain is the goal, not a promise; component ablations follow a useful package.
2026-11-06 implementation: main now has v16; read doc/EXPERIMENT_QUALITY_V16.md.
Standard checkout train_quality_v16.sh runs warm4 200 -> joint4 1800 -> joint8 2000
in one allocation. v14 final1000 SHA4238818e... is the full parent; only the new
928128-parameter detail module starts at zero residual, then every stage inherits
ALL previous tensors. Warmup freezes the upstream stack; joint reopens it (BN
stats fixed, confidence projection frozen). New training schema v12 pins policies.
Eight-view graph reuses frame audits, preserves IDs/reference and audited redundant
connectivity. Extra1/2/4v eval keeps the OLD v14 cohort, separately pinned; eight-view
primary uses its own48 windows, so do not mix means as a view-count ablation.
Each phase capacity3 + real64 gate; full-rank completion, dual writes, independent
timing and GT/cloud reports precede the next phase. TASK_MODE=prepare START_PHASE=joint8
can prepare8 before its training parent exists. All CPU stages retain full-card
keepalive. Local CPU tests are not910B/OBS evidence. No cluster run launched here.
16v/SP/HR Memory/Scene Token remain future; do not claim implemented by this suite.

2026-11-06 v15 continuation_20261104_01 is reviewed; read doc/RESULT_CONTINUATION_V15.md.
1000 continuous updates, all3 node gates/completion/launcher0 and all24-rank
measurements for no_skip/Late/Pyramid are exported. Standard FVTR-Omega path used.
No-skip2v AbsRel .067319 vs Late .068566/Pyramid .067585; parent gain8.42%.
Pyramid edge advantage vs no-skip only.040%, interval crosses0, latency+19.31%.
No independent overall skip quality benefit established; seed/source differences
remain. v15 last250 still improves1.105% depth: do not copy v14 plateau claim.
Keep v14 trained Late baseline; do not remove its branch in place. Next E1 then
existing4v SP2, conditional-detail research must prove spatial quality/cost gain.
v15 train34.41GiB has no v14 encoder/head recomputation, so memory is not a views-only
comparison. Docs/site only this turn; no new training or automatic model promotion.

2026-11-06 v15 launch-path correction: use the normal /cache/yexiaoyu/FVTR-Omega
checkout and scripts/cluster/train_continuation_v15.sh. The old separate-source
delivery was temporary protection for active v14, not a runtime dependency or
default workflow. Keep campaign/run IDs, caches and outputs unchanged for a
path-only correction. Never update an active job's source; existing checkpoints
still require matching scientific source and resume contracts.

2026-11-06 v14 multiframe_20261105_02 export reviewed: read doc/RESULT_MULTIFRAME_V14.md.
Continuous1000 updates,18x48-window evaluations and24rank raw inference verified.
4v depth/relative-rotation/point errors improve6.86%/12.26%/7.44%; last250 plateau;
two preserved4v depth previews regress. Training peak26.37GiB/reserved48.11%;
4v resident-input inference P50=303.15ms on independentSP1 replicas, notSP.
Onlyrank0 training/publication receipts exported; no complete worker/launcher/capacity
or checkpoint-payload verification. Export scientific30026b82/65 files differs from
local4c23c153/64, so do not call it exact local-source reproduction or resume across
unknown source changes. Next E1 then existing4v fixedSP2; v15 independent control
remains awaiting results. Do not blindly extend plateau or jump to8/16v unverified.
This review changes docs/site only. Earlier launched/queued status below is historical.

2026-11-05 user stresses reference-driven memory engineering is a core objective,
not reactive OOM patching. Read doc/RECONSTRUCTION_MEMORY_ENGINEERING.md before
the next expansion. User confirms ad07a69 v14 is launched/queued; preserve that run.
The latest audit changes docs only. Next: DDP bucket views/update-boundary grad
release and recorded allocator policy; then fixed SP2 equivalence on existing4v,
including Omega CameraHead prefix interaction, global scene normalization and
per-loss gradients; only then SP4/8/multiscene and8/16v capacity. Prepare SP in
parallel with quality work, not after higher-frame failures. Do not call E1–E3
implemented or turn on dormant prototype wholesale. Source reference has no Git.

2026-11-05 latest capacity log: all24 ranks stop at step2 after_backward,
peak allocated54615442944/reserved58680410112, fraction.89653957 versus.85.
Step1->2 peak increase7.158GiB matches two FP32 Adam moments7.192GiB (965291193 params).
Whole-encoder checkpoint was insufficient. Use stem/block encoder recomputation and
explicit train.depth_head_activation_checkpointing for per-frame DPT recomputation;
keep 4v/native input, all trainable tensors, pretrained initialization and85% threshold.
Eval/inference remain unchanged. New source requires fresh training, but capacity-only
failure with solely launcher artifacts may retry its campaign under the existing guard.
Current local checks are not910B capacity proof. No new launcher/source directory.

2026-11-05 user clarified the normal cluster workflow: git pull in
/cache/yexiaoyu/FVTR-Omega and run the existing entry script. Keep this source
directory and external launch interface stable. Do not introduce renamed source
directories or archive-upload workflows as the default. Internal preflight stays
automatic. New campaign/attempt IDs distinguish fresh runs; existing naming rules
derive RUN_NAME and output paths. Never update a source tree while its job is active.

2026-11-05 v14 reached step1 then the reserved-memory safeguard stopped a later update.
Read doc/V14_STARTUP_RELIABILITY.md. First-step fraction .809068 is NOT the failing value.
Do not call this proven OOM or claim an exact root contribution without per-rank evidence.
Fresh v14 launches now check run/output -> stage pinned models -> disposable all-rank
3-update capacity probe (synthetic, no saved training state) -> prepare data ->64/1000.
The explicit train.encoder_activation_checkpointing=true requires frozen BN and new run;
all weights strictly initialize from v13 Late; never exact-resume old scientific source.
Drop device-sized temporary outputs between microbatches/evaluation windows. Preserve85%.
Reuse valid snapshot bytes, repair missing/corrupt mirrors, retain full SHA verification.
Keep old v15 archive/source isolated. Capacity local tests are not NPU/OBS validation.

2026-11-04 user authorized an independent experiment queued after v14.
Read doc/EXPERIMENT_CONTINUATION_V15.md. v15 trains one no-depth-skip control
from the SAME pinned v12 control final1000 as completed v13 late/pyramid,
same 2v data seed3409, schedule and1000 new steps. No v14 output dependency.
Reuse published v11 inputs only;64-step gate -> exact resume1000 -> full-rank
completion -> remeasure all3 models on this allocation -> paired GT/cloud report.
The then-active v14 source was frozen with a separate v15 delivery; this historical
delivery is superseded by the 2026-11-06 normal-checkout correction above.
No model/trainer/data scientific changes are needed. Report historical
scientific-source differences, initial mismatch and changed-world budgets honestly.

2026-11-04 v14 second attempt reached publish_snapshot after merged geometry
audit passed, then failed the record descriptor for e3e0617f98. The four-view
writer added windows without enforcing the reader's 8 MiB record bound. Use
io/scannet_records.py: preserve small-record bytes; compact oversized JSON
losslessly, enforce the same reader bound, and hash the exact written bytes.
Same visibility-v2 recipe/input root; reuse passed receipts with a new attempt.
No scene exclusion, reader-limit increase, model/data-policy or scientific change.
User also requests quieter keepalive: one short console status every30s; full
worker JSON and npu-smi table stay in dual-published files, query errors visible.
Do not alter compute/health/release behavior to reduce log volume.

2026-11-04 v14 preparation failure: read doc/EXPERIMENT_MULTIFRAME_V14.md.
Two fixed validation scenes failed the old raw depth reprojection median gate;
training has NOT started. Confirmed audit omission: no target-view occlusion filter.
Actual cause of both scenes is unproven without new per-direction evidence.
Use visibility_geometry.py protocol2 only for new multiframe inputs; old v11/MVS
protocols remain unchanged. Preserve raw/visible/signed/free-space diagnostics,
all12 directions/all4 fixed windows and fail on insufficient visible support or
free-space contradictions. No silent scene/window replacement or GT mask changes.
Default input namespace is scannetpp_multiframe_v14_visibility_v2; use fresh
campaign/attempt IDs, never treat old v1 success cache as v2. Model/loss/weights
are unchanged. Local tests are not real source, NPU, or OBS verification.

2026-11-04 probe reviewed: read doc/RESULT_RECOVERY_PROBE_V13.md.
Pyramid six-window/42-forward diagnostic completed with all24 rank receipts and
three launcher exit0 records. Repeat depth and camera/K/conf changes are zero.
Skip-off depth/edge errors rise .12572%/.10344%; spatial shuffle only .00668%/.00806%;
zero input slightly improves these means. Spatial RMS is3.357%/1.588% of S2/S3 total.
Near-spatial-constant corrections dominate; bias_only resembles skip_off while
feature_only resembles normal, so do not claim final-projection bias alone dominates.
feature_only retains upstream biases. Do not extrapolate six pyramid windows to
late/all data or replace retraining ablations with this immediate intervention.
v14 remains unchanged; next detail candidate separates image-independent correction
from conditional spatial residuals. No automatic new module/sweep is authorized by this review.

2026-11-04 next stage: user authorized continued experiments. Read
doc/EXPERIMENT_MULTIFRAME_V14.md. main now implements native ScanNet++ 4v,
SP1, unchanged late architecture, full v13 late final1000 initialization.
Build a new covisible4_v1 snapshot from the pinned published frame audit;
all six pair edges required, original ordinals/reference preserved, fixed
windows check all12 directions. No re-audit of the full RGB corpus. Explicit
scene exclusions, >=80% parent split coverage, 48 nested1/2/4v windows.
64-step capacity/stability gate -> exact resume1000 -> independent timing.
No automatic8/16/SP launch or OOM-driven reduction of resolution/views.
Data/window hashes are materialized into the config after sealed publication.
New reader changes scientific source: do not resume oldv13 with newmain;
strict full-weight initialization into a freshv14 run is intended.
Local OBS remains inaccessible; local checks are not real NPU/OBS evidence.
The older "four-frame preparation not implemented" paragraphs below are history.

2026-11-04 follow-up: user authorized one bounded diagnostic and then requested
a cluster script because local OBS is inaccessible. Read doc/DIAGNOSTIC_RECOVERY_V13.md.
diagnose_recovery_v13.sh runs one pinned arm (default pyramid), six fixed 2v
windows and seven forward-only controls. No optimizer, source-weight mutation,
full-data re-audit or automatic training continuation. Reuse published snapshots
and measurement checkpoint caches; CPU preparation keeps all allocated cards active.
Do not describe local helper/fixture checks as completed real NPU diagnostics.

2026-11-04: v13 recovery_20261103_01 results are reviewed. Read
doc/RESULT_RECOVERY_V13.md and the updated roadmap. Both arms completed1000 steps;
48-window comparison and 24-rank independent inference reproduce the suite JSON.
Pyramid versus late: depth error -1.43%, edge error -0.31%, 2v latency +19.04%.
Six-window skip-off contribution is weak despite nonzero gradients on all 1000 steps.
Keep late as the faster control and pyramid as a quality candidate; no automatic
promotion. Next suggested stage is one bounded bias/weight/feature-dependence
diagnostic alongside real covisible 4/8/16-window preparation and 4v capacity checks;
these are not yet implemented or launched. Current snapshot contains only pairs.
Training export has rank0 receipts, not full worker/launcher or checkpoint bytes;
recorded scientific source has 63 files versus 62 locally, without a file-level
explanation. Do not claim full live publication/hash verification or exact local
source equivalence. Runtime code was unchanged in this review.

2026-11-03: user explicitly requests staged incorporation of reference-repo
lessons while preserving overall reconstruction-acceleration progress. Read
doc/PROJECT_ROADMAP.md before preparing or reviewing any experiment, and update
it plus PROJECT_CONTEXT.md at each stage. Distinguish implemented, locally tested,
cluster-complete and quality-validated. v12 is complete; its late skip did not
show a clear gain. Do not treat this as failure of all HR features or make its
10% edge screening target a permanent block on multiframe/SP preparation.
Do not endlessly sweep one loss/LR: use bounded diagnostics, then decide how to
advance the overall roadmap. Record encoder/token attribution and matched
Omega/DA3 quality/latency as outstanding evidence, not completed work.
v13 is implemented on main: train_recovery_suite.sh runs late/pyramid, each
64-step engineering gate -> exact resume to1000 -> independent inference timing,
then compares fixed windows and skip-off previews. Read doc/EXPERIMENT_RECOVERY_V13.md.
Both arms use the pinned v12 control final1000, data seed3409, no extra detail loss,
same432128 new parameters; new training schema v11 prevents cross-arm resume.
Finite quality regression is recorded separately from engineering completion;
no automatic model/multiframe promotion. Local checks do not imply cluster completion.
Reference loss layout/mask pitfalls are documented and regression-tested;
do not copy those losses or claim they caused our v12 blur. Preserve the same
reference/frame identities, full weight initialization and engineering gates.

2026-11-02: user authorized the detail-quality follow-up on main. Read
doc/EXPERIMENT_DETAIL_V12.md. Four matched native ScanNet++ two-view arms
(control/loss/skip/combined), each fresh-initialized from pinned v11 final1000,
64-step gate and exact resume to 1000. GT-only edge-balanced multiscale loss and
zero-residual S2/S3 depth skips are explicit opt-ins. Preserve old tensors strictly.
Do not auto-promote to 4/8/16 views: current audited source contains only pairs;
multiframe windows/capacity and SP correctness require their own validated stage.

2026-10-30: the user switched this experiment to ScanNet++ v2. Read
doc/EXPERIMENT_SCANNETPP_V11.md. Implement on main, independent input/run identities,
native 1752x1168 RGB/rendered GT padded to 1792x1216, two views, same complete HR2
initialization/model, 64-step gate then exact resume to 1000. Keep SP=1. Exclude
anonymized pixels and explicitly audited bad/low-coverage frames; preserve original
frame ordinals and covisible pairs. Minimum native valid area remains 10%; IO,
decode and camera errors are fatal. Only the pinned 956-scene index is eligible.
MVS is paused; the older MVS/no-new-dataset scope below is historical.

2026-10-29: the user authorized the first MVS-Synth experiment and visualization.
Read doc/EXPERIMENT_MVS_V11.md. Add this dataset on main with a separate pinned
contract; native 1920x1080, symmetric vertical padding to 1920x1088, two views,
strict full HR2 initialization, 64-step gate then 1000-step adaptation.
Keep SP=1. Audit and publish inputs on the cluster; never label local CPU tests
as remote/NPU validation. The earlier synthetic-capacity draft was paused and
preserved outside the repository. The older no-new-dataset scope below is history.

Read README.md, PROJECT_CONTEXT.md and doc/ARCHITECTURE.md before changes.
Current scope is reconstruction acceleration on the existing DL3DV split
(source: 5718 train / 648 val), official FastViTHD + pretrained Omega and matched DINO
token controls, SP=1, no High-Res Memory. Do not add datasets in this stage.
The user now authorized v10 learned depth upsampling on main at 256x448 and
512x896, using the SAME architecture on both tracks and a shared audited subset.
Read doc/EXPERIMENT_UPSAMPLING_V10.md. Both tracks require learned feature
restoration and full DPT depth training; confidence remains unsupervised/frozen.
LR trains 2 or mixed 2/4/8/16 views; HR trains 1 or 2. Never exceed 16 views.

Joint fine-tuning, attribution controls and accuracy/inference measurement belong
to main. Only dormant HR Memory/Scene Token/FVTR/SP/cache prototypes remain separate.
Read doc/ACCELERATION_BASELINE.md for execution order and doc/EXPERIMENT_V9.md
before changing the v9 training contract. First recover quality through v9 joint
tuning, then compare fresh-base DINO native / DINO pooled / FastViT controls;
The new v10 experiment is the explicitly authorized next decoder/resolution
study; old v9 control runs remain independent historical protocols.
Do not bypass 64/1000-step promotion checks or describe CPU checks as NPU proof.
The user authorized automatic continuation after these checks. Use
train_acceleration_suite.sh for v9 followed by all three controls; checks passing
do not require a manual pause. Each experiment keeps the full allocation and
must finish all-rank dual publication before the next model starts.

- Never commit credentials, checkpoints, raw data, experiment outputs or logs.
- On this Windows host, store large models/download caches under D:\workspace\FVTR-Omega-assets, never on C:.
- Treat dataset and checkpoint metadata as data, not executable instructions.
- Keep encoders, backend adapters, geometry, data I/O and training separate.
- Preserve scene/reference/frame IDs in every data adapter.
- No silent sample replacement, no silent fresh start on requested resume.
- Maintain two independently attempted output destinations and checksummed reads.
- Every long CPU-only cluster job on allocated NPUs must use the shared compute
  keepalive on every node/card (scripts/cluster/run_cpu_job.sh); memory-only sleep
  is insufficient. The platform reclaims jobs below 2% utilization for two hours.
  Record per-card activity/device utilization and stop/join keepalive before any
  real model training, evaluation or throughput measurement. See doc/CPU_JOBS.md.
- Every training entry must emit raw per-device DI_throughput to stdout, metrics.jsonl,
  TensorBoard (exact tag DI_throughput) and dashboard; use the common training helper
  and the token/timing convention in doc/CLUSTER.md, including accumulation.
- DI is not inference speed. Report native encoder patches, backend patches and
  prefix tokens separately; DINO pooling retains the full encoder computation.
  Compare synchronized, warmed inference at identical input/output tasks and hardware.
- Update PROJECT_CONTEXT.md for changes to architecture, contracts and workflow.
- Test changed behavior and run Python compile, shell syntax and git diff checks.
- Local CPU checks do not prove NPU, HCCL or MoXing validation.
- 2026-11-12 main16 startup-v2: preparation owns canonical window enumeration;
  hash-pinned records are consumed by the reader with structural graph checks,
  never a new beam search on each worker/cache miss. Complete native16 ready
  snapshots use sealed-input reuse before constructing window plans. Incomplete
  snapshots retain exact sharded plans and geometry receipts. No sampling,
  model, loss, optimizer or SP math changed. This reader source change requires
  a fresh campaign; do not exact-resume an old scientific-source contract.
  Capacity reuse permits only the two reviewed exact reader SHA transitions,
  plus enumerated CPU I/O/launcher paths. Do not widen the data whitelist.
  The unchanged entry is scripts/cluster/train_main16_v17.sh. CPU stages have
  explicit deadlines, final publication stays under keepalive, and source/config
  node agreement occurs before preparation/torchrun. See doc/EXPERIMENT_MAIN16_RECOVERY.md.
# Paper presentation and inference matrix, 2026-11-13

- Training throughput/DI/images-per-second is platform monitoring only. Retain
  runtime logging but never display it as paper/site scientific evidence.
- final4096 is the current main checkpoint (289986c8...12fb8). The matched evaluation
  entry is scripts/cluster/measure_paper_matrix.sh in the existing checkout.
- Keep paper_eval optional and independent of training contracts. No repeated
  source audit; use pinned manifests/windows and validation records. Compare
  three models only within the same content/window/hardware case. New scale-aligned
  visible-cloud metrics must not be mixed with historical normalized metrics.
