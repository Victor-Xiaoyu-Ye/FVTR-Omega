## DTU scoring recovery and optional public baselines (2026-11-16)

`dtu_eval/surface.py` batches the unchanged greedy radius queries in original
index order and bounds nearest-neighbor search at the existing20mm cutoff.
The shuffle,0.2mm density,ObsMask,Plane and F-score thresholds stay unchanged.
`dtu_eval/scoring.py` separates sealed predictions, pose/geometry computation,
preview construction and current-destination publication. Scene results can
resume under the exact source/model/protocol identity. Non-evaluable surfaces
keep pose evidence; incomplete22-scan coverage cannot produce a surface mean.
The original DTU launcher accepts explicit model/case selection and reviewed
audit-root reuse; old-source predictions are not silently imported.

Optional public-model adapters live in `paper_eval/`, with pinned upstream
sources, strict pretrained tensors and RGB-only inputs. The independent runner
supports explicit content resolution and quality-only aggregation. It does not
change production model/training contracts or create cross-environment timings.
`run_cpu_job.py --no-keepalive` and an exact-directory policy are explicit
allocation overrides for the two SSH machines requested by the user. Default
ModelArts CPU keepalive remains enabled.

## Module retraining and external evaluation (2026-11-14)

The disposable SP gate v6 uses the existing sign-aligned atan2 pose diagnostic
for whole-window rotation: `(reference_mean + (views-1)*nonreference_mean)/views`.
Both means cover the same batch and globally gathered camera frames, so this is
the same geometric average without near-identity FP32 acos conditioning. The
trusted SP1 pose tensor supplies the view count; missing/scalar-invalid evidence
is rejected. Both components are still individually checked at0.001degrees.
The original acos value/difference remains in `legacy_acos`, explicitly diagnostic
and required finite. Other angles, raw poses, loss, gradients, Adam state and both
comparison arms retain their checks. Only scripts and diagnostic receipts change;
production training/metric formulas and historical paper numbers are untouched.

`models/module_ablation.py` defines explicit forward/trainability interventions.
All modules are constructed with the same tensor inventory and RNG order; the
legacy policy remains unchanged. Only the declared weights-only initialization
bridge may introduce an intervention. Trained inference and optimizer resume
retain strict policy equality. HR-only local decoding removes scene keys entirely,
rather than inserting zero keys into softmax. Disabled spatial recovery keeps the
coarse auxiliary target defined and leaves the learned upsampler active.

`experiments/ablation_v19.py` pins the shared parent, template and training budget.
`io/ablation_inputs.py` verifies reviewed manifest and record hashes for all16-view
training scenes and validation anchors, without rebuilding geometry or windows.
The v19 launcher sequences fresh device checks,64-step pilot,exact4096 continuation
and matched inference under the established checkout and dual-publication flow.
Create JSON atomically only in the local cache. ModelArts output mounts may
reject rename even when ordinary copying is supported; publish through
`Storage.copy` to both mounted and OBS destinations and verify the bytes.
Visibility readers wait within the existing deadline for unfinished peer copies,
but reject complete receipts with conflicting identities.

`dtu_eval/` is an optional RGB-only external evaluation path. CPU audit verifies
only the consumed fixed views and surface assets. Ground truth is confined to
scoring and evaluation alignment, never passed into model inference. Fixed4/16
views are separate from the official49-view leaderboard. Missing/capacity-limited
cases retain status and cannot become zeros or partial-data headline aggregates.
See [allocation and scientific protocol](EXPERIMENT_PAPER_FOLLOWUP_20261114.md).

## Final checkpoint matched inference matrix (2026-11-13)

`paper_eval/` is an optional inference-only package. It leaves training/model/data
contracts unchanged; native ScanNet++ readers feed an explicit post-read transform.
`staging` downloads SHA-pinned validation metadata only, not initialization tensors
or source geometry. `runner` holds strict final4096 model policy and eight independent
SP1 replicas. A separate SP8 process group measures the same native16 timing windows.
`results` requires exact 48-window/8-replica coverage and rejects unknown state,
missing metrics, nonfinite scores and mismatched scientific identity. Device OOM is
capacity evidence; other errors remain failures. Code/window/model identity gates
cell reuse; fresh attempt IDs isolate allocation completion. Optional DA3 source,
model revision and weights are pinned, offline inference follows verified staging.
See [protocol and launch command](EXPERIMENT_PAPER_MATRIX.md).

Training DI/throughput belongs only in platform logs, never paper or research-site
presentation. Inference timing is an independent resident-input protocol; training
iterations/second cannot substitute for latency or reconstruction speedup.

## Paper hardware-aware collection (2026-11-13)

`scripts/paper_comparison.py` separates scientific quality compatibility from
device model equality. The existing strict comparator is unchanged. Only a
device_name mismatch may produce an explicit quality-only table, with all
cross-hardware timing/memory/speedup null and full original environments retained.
Software, device type, precision, cases and metric geometry still fail on change.
Independent timing_groups require identical complete rank environments; no rank
subselection. Collection success permits subsequent experiments while recording
pending_timing_comparisons separately from phase completion.

Reviewed pool4 evidence uses the same SHA/checkpoint/24rank/3launcher validation
as DINO. PAPER_REUSE_POOL4 is explicit and bound to the actual suite_02; a fresh
allocation archives evidence under report/history, never fabricates current run
receipts. Launcher skips completed controls and continues FastViT onwards through
the existing standard entry. Production model/training/source contracts unchanged.

## Main16 startup-v2 (2026-11-12)

Canonical scene-window enumeration belongs to input production. The immutable
manifest pins each record and its ordered training-window list. `data/materialized_windows.py`
validates frame identity, original ordinals, unique reference order, four-frame
cliques and connected extensions in linear time in the stored list; it never
searches for new windows. `ScanNetPPOnline` keeps its payload/descriptor SHA checks
and original sampling/RNG/SP slicing. Producer validation still compares exact
canonical output, or the exact algorithm-hashed plan bound to its parent record.
This is a reader implementation change with a new scientific-source fingerprint,
not permission to resume an old training contract.

`io/scannet_sealed_inputs.py` reuses published native16 decisions before window
planning. It verifies all payload SHA, parent/policy/coverage/fixed anchors and
audit evidence closure; it does not claim to recompute raw geometry. Missing
ready falls back to partial preparation; conflicting or invalid ready is fatal.
`scripts/check_main16_launch.py` handles source/semantic-config agreement and
reports missing nodes before torchrun. CPU supervision bounds command execution
and final publication while keepalive remains active; only successful release
permits model startup. The launcher entry and training math remain unchanged.

# 架构与修改规范

## v18 单seed补齐与历史测量复用（2026-11-12）

`scripts/paper_plan.py`只管理执行顺序，不改历史科学配置；入口默认单seed，
`controls_followup`固定pool4→FastViT→native joint8/joint4→Ω1/2/4/8，禁止第二seed及重新执行DINO。
`scripts/paper_history.py`从owner读取已审阅DINO测量，核对固定原始SHA、checkpoint及完成回执，
将小JSON证据包写入报告的history子目录；不复制大权重/PLY，不创建假的当前测量run完成状态。
复用保留原时间和硬件；未知旧平台OBS副本不能描述为本次已复核，双写的是本次复用证据。
历史证据检查在GPU工作前执行；各节点沿原准备/汇总同步协议等待，不提前进入训练。
比较器仍核对窗口、设备/软件、精度和输出范围。已有测量使用新measurement ID隔离，训练SUITE_ID不变。
实际16帧权重尚未验收时不能自动填入最终比较；当前修改不改变活动八节点模型和恢复契约。

## Main16 准备阶段缓存（2026-11-12）

恢复入口的`scannet_anchor_reuse`只消费已审阅的历史4/8完整bundle pins，
父源和全部载荷SHA必须吻合，双副本仍由共享发布事务完成；不重新构造历史锚点。
`scannet_window_cache`只缓存现有窗口算法的完整有序输出，按节点和spawn进程分担计算，
身份绑定父bundle/manifest/record/policy/算法源码SHA，跨节点数重启可复用。
每场景完成即双写，节点完成与失败独立发布，池异常只清理自己创建的子进程。
`scannet_prepared_validation`对派生manifest和record精确比对已验证父快照及窗口计划，
绕过重复相机/beam计算；几何、隔离、覆盖率和固定锚点检查保持。
语义memo只在每次完整文件SHA复核后使用，不能用mtime/ready替代校验。
模型/data reader/窗口算法不修改；这些io模块属于capacity复用的显式准备范围。

## 原生16帧输入恢复，2026-11-12

运行时复用须与原采集器同口径：`str(torch.__version__)`，不能混用distribution metadata。
严格比较完整build及三个allocator环境变量；缺字段不等价于未设置，异常输出逐字段新旧值并双写。

main16恢复是新数据版本与新campaign，见EXPERIMENT_MAIN16_RECOVERY.md。
`io/main16_recovery.py`验证旧v4几何证据及negative诊断；v5配方保持原窗口策略、阈值和固定验证锚点，
仅允许有完整失败统计的非固定16帧验证场景显式隔离。IO/解码/hash/形状异常不得质量排除。
源记录、诊断、检查范围和迁移SHA进入新bundle，旧缓存只读；其余未完成场景仍补审。
`dataset_preparation`提供即时失败发布钩子，fatal不再等全部场景结束才对外可见。
脚本层明确核验全部64份设备证据后复用；允许变化清单仅限未参与设备计算的数据准备/编排。
真实数据64步pilot不跳过。用户显式目标更新数封存预算，不能与旧优化器精确resume混用。

## v18 跨作业汇总与节点接续，2026-11-11

`scripts/paper_collection.py`隔离副本检查及汇总同步，不改变训练/模型科学源码。
collector显式接收当前phase；它仍须两份相同测量，前置全rank completion检查保持。
历史phase在新OUTPUT_URL缺副本时仅进入pending/publication_checks，不进任何对比表；
两个已有副本冲突、权限/传输失败、坏JSON与身份错误仍失败。无当前phase的手动collect保留原严格语义。
`collection_status.json`保存每目标路径、缺项类型及可用文档SHA，避免原异常混淆缺副本/内容不一致。
两目的地必须独立。所有节点由CPU保活调用collect，在fresh PAPER_ATTEMPT_ID/phase下准备同步；
仅node0生成并双写报告，成功/失败marker绑定suite/measurement/phase/attempt/topology。
其他节点只有读到两份一致成功marker才接续；单份成功不能放行，失败广播立即终止。
不能把历史pending当作已完成，完整suite状态仍由全部阶段验收决定。

## SP同状态与连续轨迹分开验收，2026-11-11

最新v5覆盖下方历史v4。`check_scene_parallel.py`先保存SP1两步参考与完整初始状态，
再执行SP2实际两步及step1保存/扰动/精确恢复，最后从SHA验证的SP1 step1完整状态重放SP2 step2。
三次SP2比较依次为common step1（共享）、trajectory step2、common step2；两臂各两步均须通过。
common step2必须精确核验model、Adam、scheduler、每rank RNG；旧设备动量先释放再加载。
同状态梯度继续每张量RMS与Linf双预算；不同状态连续轨迹保留每张量RMS硬约束和Linf诊断。
不从轨迹超差推断SP算子有误，也不能只凭同状态通过就忽略轨迹/参数更新失败。

`sp_gate_adam.py`允许历史解释的条件：前一步输出/梯度/state整体已通过、policy匹配、同一坐标
此前也超严格点阈值且获逐坐标复算证明、校正weight decay后的本步更新增量差
<=1e-9+1e-4*abs(reference_increment)，两侧当前Adam更新独立复算吻合，整体参数RMS仍受限。
新坐标/缺历史/错误历史/新误差放大不得借用解释；buffers/moments/scheduler仍原校验。
`sp_gate_metrics.py`只给四个明确命名的旋转角指标absolute0.001°、rtol0；编码pose/loss保留原阈值。
有限前向或指标失败仍收集每个梯度，非有限立即退出。只有JSON发布，巨大临时状态继续排除。
`sp_gate_policy.py`为CPU启动器共享v5政策与两臂完整性验证，全部64rank满足才封存容量预算。
生产src/配置/科学指纹保持，测试仅CPU/Gloo，实际NPU/HCCL结果须集群重跑。

## SP完整模型梯度门禁v4（历史），2026-11-11

`scripts/sp_gate_policy.py`集中定义CPU启动器可读取的v4门禁与固定数值预算。
`sp_gate_backward.py`逐参数检查FP64 CPU分块RMS与Linf：前者1e-8绝对项加1e-3*参考RMS，
后者1e-5绝对项加1e-3*参考Linf，两项同时通过。逐元素统计保留为诊断，不单独否决。
缺失/非有限/形状或dtype不符/超预算拒绝，没有按参数名免检。
`sp_gate_adam.py`只解释原参数逐元素失败：对应梯度先通过、整参数RMS受限、每个超差坐标两侧
校正后Adam RMS<=eps、两侧更新都由SHA固定历史参数/动量及真实已使用LR复算吻合，缺任何条件就拒绝。
state报告保留strict_passed、原差异和复算证明；buffers/moments/scheduler/精确恢复不使用此解释。
原输出/loss及SP4/8 fixture门槛保持。有限超差时仍采全两次临时诊断更新及精确恢复，最后集体判定；
运行时/非有限立即中止，任何一步失败都不能进入容量/正式训练。大状态留在排除发布的临时cache，仅JSON双写。
`prepare_main16_stage.py`核对全部64rank的v4、gradient_policy和adam_policy，旧/缺失/改宽回执拒绝预算封存。
只改变独立诊断脚本，不改变生产forward/loss/collective、BF16和科学恢复指纹。

## 论文补充实验 v18，2026-11-11

`experiments/paper_v18.py`固定矩阵/配置，`io/paper_inputs.py`只读已发布SHA快照，scripts负责编排与比较。
OmegaTokenControl可选pool4特征恢复，与FastViT共享DepthFeatureUpsampler；显式seed用fork_rng隔离构造顺序。
旧选项缺省不变，新的model policy与科学源码进入现有合同，旧run不能跨源码精确resume。
capacity显式允许pretrained_base，不隐式忽略缺失父权重；同真实loss/optimizer执行三步、验证及本地保存恢复。
测量的原版Ω可选单协议设备OOM回执，非OOM仍失败；completion验证两份全rank回执，不把容量不足当完整测量。
wait_launch_ready只用于显式v18入口，准备完成后全节点同步，拒绝stale自己的attempt；不修改旧launcher默认行为。
新三节点任务独立于八节点活动源码，见[协议](EXPERIMENT_PAPER_V18.md)。

## main16：独立Scene Token、High-Res Memory与固定SP，2026-11-10

最新范围以[main16协议](EXPERIMENT_MAIN16_V17.md)为准，覆盖下方旧“SP按需”的安排。
固定原生1168×1752、padding1216×1792，16个真实唯一帧。官方S4 stride64、532patch/帧，
1536→1024 adapter，原17prefix、24组48block顺序、CameraHead完整跨帧交互均保留。
SP2/4/8为固定节点内连续分组，主候选SP8/DP8。编码器与稠密DPT/GT本地帧分片；
reader只下载owner帧。Ω frame block、Query、MLP与输出均本地；可微gather交换K/V，register层仅prefix K/V。
CameraHead只gather最终17prefix后完整计算并切回本地；原24组顺序与预训练权重不变。

`backend.hr_memory`用64×128可学习query读取原生S2(/16,C384)/S3(/32,C768)＋二维Fourier坐标；不先池化。
`backend.scene_tokens`以独立8×128可学习queries读取全场景memory，不占用或改名原17prefix；
它还在Ω层4/11/17（从0计）以少量key条件化camera/register/patch。该残差增强保留的19个global层。
每个DPT局部frame的深度特征读取local64＋scene8 keys，query分块1024；最后256通道残差投影零初始化。
融合在保留Late skip之后、learned upsampler与detail_recovery之前；原confidence/fused context路径不变。
新模块version2，参数354688＋463360=818048；新增两组显式LR/梯度审计，父模型全部旧张量继承。
深度和几何新残差输出均零初始化；数值等价包含这两个真实分支，不能只验未接入的toy模块。

SP reference来自各组首rank（SP4第二场景为local rank4），全场景有效点sum/count决定一个尺度。
每项loss各用原语义的全场景分母；最终可微scene SUM提供global-world DDP所需梯度缩放，不能再乘SP。
样本流按逻辑DP场景编号采样，恢复合同固定SP及DP/累积/评估执行。显式replicated_sp1评估不改训练拓扑。
SP拒绝非零随机dropout率，而非静默改模型。完整源码/逐文件SHA可解释身份差异，但旧run不得跨源码resume。

验收分层：CPU/Gloo真实Ω小block→真实父权重可信4帧中心crop SP1/SP2→SP4/8设备fixture→原生16至少3完整SP8更新、
首次/常驻Adam、SP1全16验证、保存恢复→64rank真实64步→自动续训及质量报告。
当前没有真实910B/HCCL/64rank/质量结果；新实现不是设备验收声明。下方为历史依据。

## 输入发布探测与复核进度，2026-11-09

shared dataset_preparation发布复用以每个snapshot的LIST作为候选存在提示，避免对未上传文件
执行多次失败checksum/GET；存在候选及上传/修复后的载荷仍全量SHA核验。
目录枚举失败不解释为空，不关闭SDK/root错误日志，另一目标独立尝试，ready保持最后发布。
发布及节点stage_snapshot每50对象打印计数/耗时；原有正常副本不重传，双份SHA复核不跳过。
不改变数据bundle/recipe/窗口、模型、训练或科学源码恢复指纹。详见v16 pilot8复盘。

## 效果优先候选与容量推进，2026-11-06

见[新计划](PLAN_QUALITY_SCALE.md)及已实现的[v16协议](EXPERIMENT_QUALITY_V16.md)。
新浅层特征使用官方FastViTHD真实/8·192与/16·384；Ω仍24组，保留v14全部旧权重和Late。
后续实现用独立detail模块保留初始输出，明确200步冻结恢复热身与1800步联合的trainability/优化器契约；
冻结上游包含S4 adapter，no_grad边界不得切断可训练路径。法向、coarse监督复用全scene尺度和严格有效邻域。
新增质量组合允许一起训练，组件归因在有效后补；不能先把组合收益归于其中一个模块。
4→8→16以实际数据窗口和短全生命周期容量验证推进，SP不再统一前置；
触及现有内存预算时再接工程，SP接入自身仍必须通过原有几何/梯度等价要求。
`models/detail_recovery.py`独立实现新分支，`quality_losses.py`隔离GT法向/coarse损失；
`training/quality.py`管理热身/联合策略及schema v12，`quality_diagnostics.py`在六个预览窗口
复用coarse作关闭对照，`quality_report.py`汇总课程阶段。model层不负责数据/发布/训练编排。
8帧reader/准备显式选`covisible8_connected_v1`，复用旧逐帧审计，图内所有边双向检查；
旧4帧快照字节/recipe不变。evaluation.data_override只允许切换封存manifest/window_policy，
用于8帧阶段保留旧锚点；两个manifest及所有窗口SHA进入恢复契约。
完整源初始化仅允许完整新增detail模块，已存在的新分支必须严格继承。
旧实验及标准`/cache/yexiaoyu/FVTR-Omega`源码目录保持；科学源码改变后不得精确resume旧v14/v15。
新配置本地检查不代表910B/OBS实测完成。

## v14 capacity-first启动，2026-11-05

见[V14_STARTUP_RELIABILITY.md](V14_STARTUP_RELIABILITY.md)。fresh目录/输出预检在权重与输入准备之前，
随后独立进程执行全拓扑3步完整训练容量测试及带Adam状态的1/2/4v验证；通过才准备数据和真实64步pilot。
`training/capacity.py`仅合成形状容量证据，不生成正式run/断点，不向主训练转移参数或RNG；
复用真实model/optimizer/loss/evaluation路径。evaluation可注入仅计算设备点云的预览writer，默认真实输出保持。
`training/memory.py`负责显式encoder重计算开关和带rank/阶段/原始字节的显存保护证据。
`train.encoder_activation_checkpointing`进入恢复契约；FastViTHD非重入重计算要求frozen BN，保留RNG，
不新增参数、不改变推理路径。trainer/encoder/helper改变科学源码，必须新run严格整模初始化。
最新容量证据：整encoder重算版第2步反传reserved89.65%，首次Adam状态常驻与峰值增量吻合。
改为stem+每个stage内部block分段重算；`train.depth_head_activation_checkpointing`使训练DPT按帧
非重入重算，含上采样/旁路，每帧切片规则沿用DenseHead，场景attention仍联合全部帧。
两项只改变训练计算/存储调度，无新参数，eval/推理chunk策略不变。policy同时用于capacity和trainer，
进入train契约和科学源码；容量失败保留policy及阶段显存。只有launcher产物的预检失败允许原fresh编号重试。
训练与验证及时释放上一窗口大张量；原85%保护保留，最终验证同样检查。已封存数据的正确字节不重新PUT，
仍全量SHA双读，缺失/损坏才补写。v14全节点测量先结束，再做node0报告。旧v15源码不随之替换。

## v15独立继续训练对照，2026-11-04

见[协议](EXPERIMENT_CONTINUATION_V15.md)。只新增配置/编排/比较，不改变模型、data reader或trainer。
无旁路配置严格继承v12 control全部模型权重；与v13保持名义训练设置，使用已存在的v10恢复契约。
比较脚本汇总各rank原始窗口，并分别报告预算、初始评估和科学源码是否一致；不能只比较配置就声称严格因果对照。
三模型在当前分配重新计时。`recovery_comparison.attach_measurements`新增可选arms，默认旧两臂行为保留。
CPU报告由node0构建双写，其他节点在全卡保活监督下等待并校验两份完成标记及JSON SHA。
源码入口沿用`/cache/yexiaoyu/FVTR-Omega`，所有子脚本/配置按入口自身位置定位。
2026-11-04为保护活动v14采用独立目录是历史交付，2026-11-06已取消该默认要求。
不更新正在运行的源码；路径修正不改变科学源码或恢复契约，旧版本断点仍需匹配原契约。

## v14 原生高分辨率四帧，2026-11-04

见[实验协议](EXPERIMENT_MULTIFRAME_V14.md)。模型参数结构不变，从v13 Late整模严格初始化。
`data/scannet_windows.py`只定义确定性四帧clique策略；`io/scannet_multiframe.py`复用已封存逐帧审计，
负责多节点准备、固定窗口12个方向几何检查、coverage排除报告与独立双写快照。
`ScanNetPPOnline.window_policy=covisible4_v1`显式启用4帧训练/1、2、4帧嵌套验证；
旧配置仍保持双帧限制，manifest与reader策略必须一致。所有源ID、ordinal、reference_index=0保持。
不重定义像素变换/GT规则，不做全源RGB重复审计；online继续核对每个载荷SHA。
生成后的配置固定新manifest及各窗口SHA，进入现有training-v11契约和科学源码指纹。
父权重初始化与本run精确resume分开；不能用新科学源码resume旧v13。
64步实际训练检验容量，超过85% reserved或非有限/发布失败停止；通过后自动1000步、报告与独立计时。
本轮不实现/启用SP或8、16帧，后续根据容量和质量证据单独推进。

首轮准备失败后的审计修复：`io/visibility_geometry.py`独立实现visibility v2，
只接入multiframe recipe v2。保留raw统计，后方点遮挡筛选、可见支持和前方自由空间矛盾分别统计；
固定四窗口×12方向全部保留，包括失败证据。失败场景不封存成功cache/ready，不静默换窗口。
验证快照时核对协议、计数/比例、source/target原ID与ordinal及每方向通过状态。
输入默认根升级为`scannetpp_multiframe_v14_visibility_v2`，避免覆写旧immutable发布；
window SHA变更要求新run。旧v11/MVS审计、训练GT mask、模型/损失与科学源码保持不变。
详见实验协议，不能凭代码修复声称两个真实失败场景已经通过。

后续集群日志已进入合并后的`publish_snapshot`，说明v2几何回执通过，但输入尚未完整发布。
新增`io/scannet_records.py`在四帧writer写场景记录前执行8 MiB字节约束：小记录保留原字节格式，
超限时移除JSON排版空白，仍超限则带大小/场景/帧数明确失败。内容、reader上限和SHA检查不变。
配方、输入根和成功几何回执沿用visibility v2；用新attempt，避免读取旧失败广播。
保活控制台精简为一行，原始JSON/设备表继续落盘双写，计算与释放协议保持。

四帧封存回执显式`immutable=True`复用常规字节读取，并继续核对recipe identity/content SHA；
检查失败fresh复核，缺失/损坏副本才补写，正常副本不重写。默认所有mutable control读取方式保持。
缓存/重算/耗时仅进入node report，不进入封存场景回执或科学契约，不改变快照语义。

## 持续推进与参考经验，2026-11-03

实验推进和整体状态以[项目总路线](PROJECT_ROADMAP.md)为入口；每轮必须保留问题、父权重、
主要变量、预算、结果归因和后续依赖。工程完整性门槛与质量研究筛选分开，不把单次未达收益
阈值变成永久停工条件，也不跳过新帧数/SP的身份与梯度验证。
`tests/test_detail_invariants.py`覆盖逐像素变换、无效GT/预测孔洞与梯度隔离，防止参考loss的
width-norm/Sobel邻域污染被迁入。当前训练实现和v12契约不变。
v13已同步实现模型入口、严格初始化、schema v11恢复契约、输出诊断、比较报告与独立推理测量，详见下方增量说明。

## v12 边缘质量归因，2026-11-02

见[细节实验协议](EXPERIMENT_DETAIL_V12.md)。`model.depth_skip`在原Ω严格加载后注册，
接收B,V,C,H,W的S2/S3特征，经DenseHead按场景/帧切片后融合至depth专用分支，
不改变confidence、全局token数或camera路径。新增模块以零残差保证初始输出一致。
源整模初始化只允许完整新增depth_skip键集合；普通推理仍要求模型策略完全一致。
`loss_weights.detail`为显式v1 GT边缘平衡监督；无效孔洞和padding排除，粗尺度仅全有效块参与。
新字段、数据/窗口固定SHA、优化器组与科学源码进入training-v10恢复契约。
旧配置默认不启用；旧实验不得跨科学代码修改精确resume。多帧和SP在后续独立审计后启用。

## ScanNet++ v2 原生高分辨率，2026-10-30

用户将本轮MVS实验换为ScanNet++，见[实验协议](EXPERIMENT_SCANNETPP_V11.md)。
显式data.dataset=scannetpp，经factory创建独立reader；模型/完整HR2初始化、优化器和门槛保持。
监督只使用rendered_depth EXR与anon_mask，不混用completed_depth或teacher depth。
source相机已是OpenCV c2w，不重复应用元数据中的历史转换；共享K展开至每帧。
原生1168×1752内容不裁剪、不放大，四边padding上/下24、左/右20，K主点同步平移。
匿名mask的0为无效，255为有效；JPEG以>=128解释，和finite-positive深度共同组成GT有效区。
padding不参与监督，10%覆盖阈值按原生内容分母判断。上述规则写入data_transform及恢复指纹。

准备显式记录坏帧/插值帧/低覆盖帧及不满足配对条件的场景排除，IO/解码/相机错误不作质量排除。
原始frame ID、source ordinal保持不变，双帧按审计通过的原ID对采样；不把过滤后邻项当作时间邻帧。
小全局manifest与按场景加载的SHA固定记录分离，避免所有rank复制全库相机与载荷元数据。
训练、1v/2v固定验证和报告使用同一输入快照；双读双写、全卡CPU保活及64/1000检查沿用。
这轮内部场景划分和渲染mesh监督不能宣称官方测试、绝对米制预测或上游未见域泛化。

## MVS-Synth 原生1080P，2026-10-29

用户授权独立MVS效果实验，见[实验协议](EXPERIMENT_MVS_V11.md)。data.factory显式选择
MVS-Synth或旧DL3DV，共用SceneWindowDataset的确定性采样；旧数据默认行为保留。
MVS原生GT为metric z-depth/OpenCV c2w，EXR只读Y通道；RGB、深度、相机与载荷SHA共同验证。
先主点居中裁剪且禁止放大，再上下各pad4到1088×1920；K.cy同步+4，padding在监督中无效。
source GT不套用DL3DV的98%分位裁剪。data_transform及其SHA进入窗口和training-v9契约。
准备与online reader统一finite-positive mask；局部非有限不等于整帧无监督，逐帧至少10%有效。
builder_version=2记录像素分类计数和低有效全部失败帧；仅精确旧配方的成功全finite完整回执可以
带provenance迁移复用，失败/损坏回执不可冒充验收，源文件不修改。

io/mvs_experiment负责120场景分片、场景级缓存/失败广播、固定108/12内部划分、1v/2v
嵌套窗口及双份immutable输入发布。缓存身份包含源元数据与每个载荷SHA；准备可换节点数，
同一训练断点精确恢复仍固定world size。CPU处理继续经全卡计算保活，不能与真实模型重叠。

models/full_initialization严格恢复HR2全部参数和buffers，源pointer/基座/模型策略校验；
优化器、调度、RNG与样本流重新开始。精确resume只从本实验完整断点恢复；原HR2载荷不再必需，
小初始化身份可从本实验已发布run契约恢复。source SHA与数据协议变化必须使用新run。

固定全局preview_sample_indices独立于world size，按step/sample子目录保存，避免同rank多图覆盖。
GT/预测共用色域，误差仅有效区，点云共同归一化参考坐标且不做ICP或独立缩放；report.html
比较step0和最新验证，核对帧、GT色域和GT点云一致。合成GT不得标成DL3DV伪标签或真实泛化。
evaluation.at_steps显式增加64步验证，和常规周期重合时只执行一次。

## 当前授权：v10 可学习深度恢复

两条分辨率线必须共享同一模型：256×448双帧/2–16帧混训，以及512×896单/双帧。
在main实现，SP=1；S2/S3 Memory、Scene Token、FVTR改序和SP仍未启用。
见 [v10配置与运行协议](EXPERIMENT_UPSAMPLING_V10.md)。下面v8/v9描述保留历史语义。

`model.depth_upsampler={type:pixelshuffle,scale:4}`显式启用新增模块，
置于DPT的256通道融合特征之后、原depth projection之前。
`models/depth_upsampler.py`负责可分离卷积与PixelShuffle，
`backend.py`先strict加载Ω再注册新参数，vendor仅增加可选特征变换入口。
新模块学习×4恢复；原深度投影/PixelShuffle再×4，直接得到H×W；
hybrid必须检查输出尺寸，不得以最终depth插值隐藏网格错误。
默认关闭时旧参数和输出不变。完整DPT深度路径与新模块训练，未监督confidence冻结。

`fvtr-input-recipe-v3`由`io/upsampling_experiment.py`处理：
源catalog、v8权重和base hash固定；节点分片审计逐帧尺寸/相机/裁剪，
构造共同合格子集和7份固定窗口，显式保留排除证据。
LR/HR相同比例裁剪，低分辨率源图禁止放大，窗口嵌套并保留source SHA。
IO错误不得当作数据排除，半成品不得发布ready；快照继续双份校验。
真实源审计、910B/HCCL与性能验收只能由集群结果确认。

`evaluation.protocol_version=2`启用`fvtr-training-v8`：
主/额外验证允许1/2/4/8/16帧，单帧禁止相对位姿，额外协议各自记录身份与phase。
`training/evaluation_specs.py`统一训练、测量与验收规则；
`depth_detail.py`计算有效相邻像素梯度和边缘误差，作为评估诊断，不改变loss。
可选新指标及协议helper进入科学源码指纹；旧run不能跨本次改动精确resume。
测量保留完整窗口身份SHA和裁剪元数据，报告不得将不同输入尺寸当同输入速度比。

`train_upsampling_suite.sh`按lr2/lr_multi/hr1/hr2顺序自动64/1000/6000；
每组从同一v8初始化独立开始，完整双写/全rank完成后再换组。
历史加速控制suite保持独立，不能把它的初始化历史混入v10因果比较。

自动训练编排与模型契约分离：`AUTO_CONTINUE=1`仅串联既有pilot/soak/train入口；`train_acceleration_suite.sh`为每组派生独立run/campaign/cache路径，按全分配拓扑顺序训练。`training/completion.py`在两目标验证configured total steps、all-rank complete/发布回执、source/contract及所有节点launcher退出，再经节点交换允许下一组。暂停阶段也会写final.json，因此不能只检查该文件存在。自动化不修改训练数学、采样、恢复契约或64/1000门槛。

## 联合微调与加速基线主线

联合微调、DINO/FastViT归因对照和质量/推理测量属于main。v9固定旧DL3DV 5718训练/648验证、256×448和SP=1；v10从该来源审计共同HR子集，不增加数据集。HR Memory、Scene Token、FVTR改序、SP与cache原型保留独立分支；Spatial4R是灵感来源，不是复现目标，不引入自驾多相机view-attention假设。历史对照执行顺序见[加速基线协议](ACCELERATION_BASELINE.md)。

`model.joint_finetune={encoder_norm:frozen_stats}`与partial互斥，训练完整FastViTHD/adapter/Ω/camera/depth，confidence projection及全部BN运行统计冻结。旧配置不受影响。v8阶段初始化仍按源partial policy准确覆盖已微调参数；v9→后续阶段不能继续使用partial-only导出器丢弃新的encoder/head状态。

`training/longrun.py`负责代码一致性、资源/共享内存与DataLoader约束和节点共享恢复；`training/campaign.py`负责双写后全部rank晋级验收与跨节点交换。`fvtr-training-v7`在v6上增加longrun约束和科学代码SHA。完整代码树另记审计并在启动共识，IO/launcher可测试后修复而不改变模型/采样契约；不在运行期间更新源码。

checkpoint恢复必须全局固定同一pointer，节点只下载一次，再逐rank验证。下载线程不接触设备，主线程持续短collective汇总进度。Publisher可选本地retention，仅管理显式登记且双份SHA/回执通过的checkpoint，保留选模引用；远端不删。全rank检查发布健康，longrun close使用同一个有界时间预算。详细边界和集群门槛见 [v9协议](EXPERIMENT_V9.md)。

Publisher发布异常必须保留source/destination/path/relative_path/operation/error_type及原始错误，写入本地回执并打印到stdout/异常；不可只报告失败数量。关闭时I/O失败最多重试3次，退避0.25/0.5秒，共用周期线程等待和最终发布的同一超时预算。双目的地独立尝试，SHA及回执回读仍必须通过。超时不能中止已进入SDK的阻塞调用，但该调用返回后必须阻止后续目标、回执、重试和retention删除；进程仍应失败退出。只有Publisher/测试/文档改动不改变科学恢复契约。

可变发布元数据使用 `Storage.read_control`：MoXing在独立的一次性CPU子进程中读取，每次启动前设置禁MemArts环境并只读核查安装版本的 `_USE_MEMARTS is False`；不能在训练进程动态切换缓存。该开关属于运行时核查的兼容策略，不是已证实的公开单次绕缓存API；不支持时明确失败。单次子进程120秒超时后kill/wait，不接受崩溃进程留下的成功回复。回执、resume/inference指针、输入ready、晋级/完成检查及指标历史均走此路径；RGB/depth、不可变权重、全量SHA流及本地/原生OBS读取保持原路径。每节点训练前经CPU保活入口，在两目标唯一探针上实际验证缺失→创建、等长覆盖、异长覆盖；失败不能进入torchrun。探针和本地报告保留审计，不能把本地模拟通过当真实OBS证明。Publisher上传固定的本次回执快照，比较同一份bytes；不一致报告两边SHA/长度，不能容忍旧回执或跳过双写。此修复有额外元数据进程开销，不改变模型、样本、优化器和科学恢复契约。

`io/run_diagnostics.py`仅有界读取既有run的元数据与launcher日志；CLI打印实际错误和报告路径，cluster入口继续使用每卡CPU保活。目录LIST成功时仅GET已列出的文件，缺项报告为not_listed；LIST失败保留原错误并回退直接读取，不能冒充缺项。`publication_health.json`只在本地使用，不得作为OBS发布产物探测。诊断不依赖待诊断Publisher、不写远端或训练目录、不加载checkpoint；其单次读取重试设置不改变训练Storage策略。源配置采用白名单字段摘要，不执行日志/元数据内容；reported step不可冒充SHA验证后的恢复点。过大日志保留有界内容并标明截断，不能把前缀末尾描述成整个日志末尾。

沿用源 Spatial4R 的分层原则：encoder 本体、后端、适配器、数据读取、训练和评测分开；统一几何输出；模型工厂按需导入。首版是独立仓库，不复制 ADS 混训、语义或 LLM 任务。

```text
configs/                         实验与机器参数
src/fvtr/data/                   数据格式适配、场景采样
src/fvtr/io/                     OBS/MoXing/local I/O，发布与恢复
src/fvtr/models/encoders/        独立 FastViTHD encoder
src/fvtr/models/backend.py       预训练 Ω 的 token 接口
src/fvtr/models/hybrid.py        组装与标准几何输出
src/fvtr/geometry.py             坐标、反投影、场景尺度
src/fvtr/losses.py               明确的首版监督目标
src/fvtr/training/               DDP、恢复、指标、预览
scripts/                        CLI 与集群入口
third_party/                    固定版本官方代码与许可证
tests/                          接口与故障行为测试
```

## 当前模型契约

2026-11-03 v13增量：`depth_skip.version=2`显式指定`placement=late|pyramid`。
两臂使用同形状S2/S3 adapter、同432128参数；旧v1继续表示末端融合。
pyramid在DPT四级scratch投影之后、refinenet融合之前将S2/S3分别加到level1/2；
相机不经过旁路，置信度保留原融合路径，因此pyramid需计算两次fusion，计时不能假定等成本。
诊断只在no_grad评估的固定预览打开，额外解码同权重关闭旁路的depth，保留同pose/K/GT尺度。
`refinement`输出不进入训练loss或主计时；全48窗口按样本ID聚合至rank0，六预览仍由所属rank保存。
训练schema v11固定两臂位置、诊断策略和数据pin，旧权重strict迁移仅允许完整新skip模块缺失。
v13的最终质量回退记录独立于工程完成，不自动推广模型。另见[实验协议](EXPERIMENT_RECOVERY_V13.md)。

输入 RGB `[B,V,3,H,W]`，范围 `[0,1]`。基线输入 `[256,448]`，H/W 为 64 倍数。FastViTHD 使用官方五级结构，取分类扩展 `conv_exp` 前的 S4：stride 64、1536 通道。前端 checkpoint 中仅显式丢弃分类扩展和分类 head；所有使用到的参数 strict load。

LayerNorm → Linear(1536,1024) → LayerNorm 适配到 Ω。保留完整 24 组 frame/inter-frame blocks、camera/register tokens、原 attention 顺序和四级输出。外部 token 网格用于 RoPE；不在 attention 前上采样。

Ω Dense Head 保持 patch-size-16 的参数形状，通过显式 `grid_hw` 解释外部低密度网格，产生输入 1/4 分辨率的深度；首版用双线性插值对齐输出尺寸。该插值不作为高分辨率创新。Camera Head 保持预训练参数。默认两个预训练模块冻结，梯度穿过 Ω 到达适配器；冻结不等于对后端执行 no_grad。

原始结构和权重来自 Ω 416-Reproduction；不使用文本对齐。后续联合微调时 confidence 投影保持冻结，因为当前损失不训练 confidence。

`omega_reference` 是独立的只评估模型：保留同份 checkpoint 的原始 DINO Aggregator、camera/dense heads，在相同输入下提供原版 Ω 对照。它走原生 stride-16 网格，不使用 hybrid 的 stride-64 适配；CPU FP32 与上游前向已核对一致。统一输出让两者共享几何损失和固定验证协议。

`omega_token_control`是可训练对照：从同一Ω checkpoint严格读取`encoder.`与`backend.`，无adapter；`pool_factor=1`保留原生16×28=448 patch，`pool_factor=4`在完整DINO输出后规则平均池化到4×7=28 patch。池化不减少DINO前端计算，同时改变Ω的RoPE、交互序列和Dense Head输入网格，输出再恢复到同样256×448。DINO两臂从同一基座开始；FastViT控制臂从Apple/Ω基座和seed固定的adapter开始。三臂使用相同样本流与训练调度，不能套用v8热启动来宣称迁移/压缩归因。

训练记录区分`native_encoder_patch_tokens_per_view`与后端`patch_tokens_per_view`。DI分子使用原始encoder输出，DINO池化臂为448而不是28；camera/register prefix另计。所有臂仍保留Ω的17个prefix，28/448只描述patch压缩。

`benchmark.py`只负责驻设备RGB到指定几何输出的同步计时，无数据I/O或分布式collective；`measure_reconstruction.py`编排固定窗口、权重身份、质量与双写。计时仅将RGB驻设备，GT留CPU；默认输出depth/camera/全图共同坐标points，不能使用GT mask减少推理点数。记录首次前向、预热后原始时间/P50/P90、显存与token，指标计算和发布移出计时。SP1副本不包装DDP，不能把多卡图像吞吐解释为单场景加速；比较保持相同occupancy拓扑。当前PyTorch执行图尚未加入FastViT部署融合/export优化。

`io/inference_checkpoint.py`固定用户自有run的pointer/文件SHA，支持同SHA镜像读取，校验模型配置、基座hash、step与contract后strict加载model；推理不恢复优化器、scheduler或RNG。质量评估可选`synchronized_errors=true`：不均匀窗口分片补空轮次，数据/模型/指标错误在每轮汇总并共同退出，不制造重复样本；默认旧评估行为不变。比较工具拒绝不匹配的硬件、窗口、精度或输出任务，未知值不能填零。

独立评估支持 `evaluation.expected_protocol` 固定已完成实验的 manifest/window/Ω SHA256、窗口总数、分辨率、视图数、有效比例门槛、精度及损失配置。所有 rank 先核对实际/预期协议一致，再逐项检查预期值，失败不加载模型。`run.json` 和 `result.json` 记录完整协议；v6 对照固定当前已发布快照，旧评估入口可继续不指定额外预期值。名单重叠审计只生成报告，不改变场景划分或验证窗口。

## 完整数据阶段的状态契约

分配NPU的长CPU阶段必须经 `scripts/run_cpu_job.py` 监督：每卡独立进程做同步GEMM，全部卡完成真实计算后才启动CPU子命令，心跳失败终止命令，模型启动前停止并等待释放。`hold_npu_memory.py`保留旧入口名，但不再只保留显存/sleep；用户平台阈值为利用率低于2%持续两小时。设备状态、stdout、npu-smi参与双写；业务分片/屏障仍由各数据任务负责。保活不进入训练指标，见 [CPU_JOBS.md](CPU_JOBS.md)。

`io/keepalive_release.py`负责协作停止与有界回收：正常路径逐层写本地stop请求，不向整个树同时发TERM；worker共享120秒退出预算，holder外层180秒，超时TERM/KILL仅用于失败清理。每卡必须正常退出0且released回执PID匹配；强杀、缺失/错误回执或非零退出均不得启动模型。全部子进程独立尝试回收，记录逐卡release及外层holder_release报告；额外清理错误不掩盖CPU任务的原始失败。模型完成exchange与CPU-wrapper释放完成是两个状态，前者不能代替后者。该IO/launcher变更不修改科学训练契约。

数据清单和固定验证窗口分别计算 SHA256。v5 的窗口文件逐项记录 scene/frame ID、分辨率及源 manifest 指纹；仅允许引用 val 场景。验证按全局 rank 无重复分片，用总和/总数汇总，不能平均不等长 rank 的均值。评估前后保存恢复 RNG；每 rank 记录实际窗口指标。

`initialization.adapter_metadata` 只用于新实验的适配器权重初始化，严格检查 adapter SHA256、层形状和两份冻结预训练权重 SHA256。它不恢复优化器、RNG 或步数。启用此初始化或固定验证协议时使用 `fvtr-training-v2`；老 baseline 保留原 `v1` 契约以支持原有恢复。`resume` 始终恢复同一契约的完整状态，不得把扩大数据伪装为旧实验续训。

验证完成后再保存模型与指标历史，同 step 的 latest/best/final 共用一个完整 checkpoint，避免重复序列化和上传。独立实验输入包只含新 manifest、验证窗口与 adapter，模型依赖 v1 不变；bundle 本身和每个文件都做 SHA256 校验。

v6 显式启用 `invalid_geometry.policy=resample_same_scene`，恢复契约升级为 `fvtr-training-v3`，固定策略版本、最多尝试次数及有效比例阈值。首次候选与 v5 相同，仅 `InsufficientGeometryError` 可触发同场景的后续确定性候选；不换场景、不缩小 batch、不丢失 frame/reference 身份。验证始终使用原窗口，I/O、相机和解码等其他错误仍报错。默认配置保持旧版遇错退出行为。每个被消费样本的拒绝候选写入所属 rank 的审计日志，次数进入全局训练指标，失败候选的读取字节计入数据吞吐。改变此策略必须使用新 run，不能通过旧断点的精确续训检查。

集群输入准备发生在同一作业的训练前：配方固定逻辑 scene/frame/split 目录和 v4 源 checkpoint；各节点按 index % NNODES 分片审计场景与验证窗口，node 0 核对无重复无遗漏后导出 adapter、双写最终快照，再发布作业 release。分片中间结果经 SHA256 校验，通过作业专属共享 OBS 交换；一处失败不能发布半成品。该机制不提供跨独立作业写锁，同前缀仅允许一个准备/训练作业。准备阶段按用户要求由独立进程保留每卡有限显存，训练前必须停止并等待释放；不得与模型加载同时占用。训练启动前所有 rank 核对契约一致性；可变节点的新实验与固定 world size 的精确续训明确区分。

本地 `/cache` 暂存文件使用原子重命名；输出目的地即使是文件系统路径，也可能是禁止 rename 的对象存储挂载。输入 ready 标记在本地完整生成，所有载荷回读校验后通过 Storage.copy 写入目的地，再回读确认标记内容；不得假设 `$OUTPUT_URL` 支持 POSIX 原子重命名。写入或回读失败必须阻止节点进入训练，另一目标仍独立尝试；读取方继续校验 ready、bundle 和文件 SHA256。

权重等大对象的发布校验使用 `Storage.checksum`，本地/MoXing/OBS SDK 均按8 MiB块读取完整内容并计算SHA256，返回实际字节数；读取失败先关闭流，重新打开后从零计算。`read_bytes` 的128 MiB默认上限保留，供数组/元数据等需要返回完整bytes的调用使用，不能将权重发布重新接回该接口。只比较文件大小或ETag不能替代完整SHA。已有对象哈希正确时复用，损坏时按原发布规则修复；两目标独立尝试，ready最后发布。

## 几何输入输出

WAI载荷补齐是独立I/O流程：`io/wai_repair.py`核对固定索引、元数据身份及声明文件SHA，`io/wai_repair_sync.py`检查节点分片并同步结束，CLI只编排，不修改训练adapter。Storage增加OBS到OBS COPY和区分缺失/错误的大小查询，MoXing沿用平台copy。只写缺失/零字节载荷，非空冲突及元数据差异报错，不自动改坐标、标注来源或划分。全节点双份报告发布完成才退出，job ID不可复用；成功不等于训练manifest。见 [WAI_DATA_REPAIR.md](WAI_DATA_REPAIR.md)。

v7 通过 `model.partial_unfreeze` 显式选择 aggregator 尾部成对 blocks 和 Camera Head trunk 尾部，固定解冻 camera_branch/token_norm/trunk_norm；要求 encoder 冻结、freeze_backend=false。模块选择及 train/eval 模式在 `models/trainability.py`，分组优化器和参数审计在 `training/optimizer.py`，位姿诊断在 `pose_metrics.py`，不得把训练策略混入 encoder 本体。冻结计算仍保留 adapter 所需反向路径。只对训练模式的解冻 aggregator block 启用 activation checkpointing。

v7 恢复契约 `fvtr-training-v4` 固定 sample_offset、分组 LR/参数量、解冻策略、位姿诊断版本、验证分组 SHA 与模型选择规则；完整 checkpoint 还核对实际 trainability SHA。新阶段只初始化 v6 adapter，重置优化器；从全局样本72000接续数据流。`best.json/best_depth.json` 按 AbsRel；`best_pose.json` 在 AbsRel≤.2165 时按相对首帧旋转误差选取。新增别名同样最后发布。旧配置保留 v1–v3 行为与精确恢复。

输入准备配方可指定 `reuse_snapshot`，先按固定 SHA 拉取已验证 manifest/windows，跳过重复审计与窗口解码；其余新 adapter 导出、payload 检查、双份发布和各节点读取步骤保持不变。所有节点只在完整输入双份回读成功后进入训练；默认仍在准备阶段保留每卡有限显存。v7 使用独立输入前缀，不覆盖 v5 输入。

- 数据 camera pose：OpenCV camera-to-world，4×4。
- depth：沿光轴 z-depth；有效 mask 与 RGB 完全对齐；DL3DV 为非 metric。
- mask 在 NumPy/Tensor 边界使用标准 0/1 bool 字节，PIL 缩放不通过 mode `1`；有效点数显式转 INT32 后归约，避免依赖加速器隐式 bool 求和路径。此约束不改变逻辑过滤、采样或几何尺度定义。
- 监督坐标：以本样本第一帧相机为参考，全场景有效点平均距离归一化。对深度与相机平移使用同一个尺度。
- 每帧保留 `scene_id`、原始 frame ID、场景中 frame index，以及 `reference_index=0`。
- 内部模型输出字典；`as_views` 转为 `List[dict]`，包括 pts3d、pts3d_cam、ray_directions、depth_along_ray、depth_z、cam_trans、cam_quats、conf。四元数沿用 Ω 的 xyzw 顺序。

## 后续实验边界

v8 使用独立配置进行普通分辨率多帧训练，见 [实验协议](EXPERIMENT_V8.md)。`data/view_schedule.py` 按optimizer update选择2/4/8/16帧，`IndexedBatches` 将 `(sample_index, views)` 传入数据集；不得依赖worker内可变状态或DDP各rank独立选帧数。`data.views=2` 保留主验证口径，新增8帧验证使用单独文件、路径和phase，不能覆盖旧窗口或选模规则。

`data.view_scene_policy=eligible_by_views` 显式为各帧数构建有足够帧的场景集合，使用全局sample index的私有RNG在该集合内直接选场景；严禁补帧、改变各rank实际帧数或先选短场景再悄悄替换。完整train split必须能参与最小档位，所有档位必须非空；默认`require_all`保留旧严格行为。新恢复契约`fvtr-training-v6`固定策略version=1、每档场景数/有序ID集合SHA和短场景清单；`view_sampling.json`及rank0启动日志公开该分布，所有rank共识校验后才训练。固定双帧/8帧验证去掉这两个训练专用配置项，原窗口身份保持不变。

`models/stage_initialization.py` 导出源partial policy涉及的全部参数与持久缓冲区，按模块布局/名称/形状/dtype检查后与固定base权重strict合并。此初始化独立于adapter初始化和完整resume；新阶段不得仅导出adapter而丢弃已微调Ω。`losses.scene_points` 通过预测depth/K/w2c得到共同参考坐标点，使用GT场景尺度监督，保持几何FP32和到depth/pose/K的梯度。当前是三维点监督，未实现跨视图对应损失。

恢复契约 `fvtr-training-v5` 增加view_counts、view_schedule_version、scene_loss_version及额外验证window SHA/视图数/周期/样本数/分辨率，保留v4的trainability、样本偏移、组选模状态。新输入配方 `fvtr-input-recipe-v2` / builder2复用旧catalog/windows，通过`data/scene_windows.py`分片验证新8帧窗口，`io/scene_experiment.py`负责交换、汇总、阶段导出和双份发布。IO错误不能被当作无效几何重采样；任何场景丢失都拒绝发布。输入成功发布后读取ready可绕过旧准备计划，支持不同节点数复用；训练精确恢复仍固定world size。

场景预览的NPZ保留全部视图，PLY在相同参考坐标输出预测/目标点，明确GT mask与像素抽样步长；PNG可只展示部分视图。新指标和实际帧数写JSONL/TB/dashboard，DI按实际图像数累计patch tokens，不把2帧常数带入多帧更新。旧配置与v1–v4契约保持原行为。

1. 先验证低分辨率、SP=1 的预训练接口与训练。
2. 相同协议下联合微调、增加帧数。
3. 高分辨率与 High-Res Memory 作为独立配置和消融。
4. Scene Parallel 单独接入；当前配置 SP>1 明确报错。

SP 必须核对每个 scene 的 reference owner、group-local/global rank 映射、1 scene×8 卡与2 scenes×4 卡的分组、全局 frame IDs、全场景尺度和损失分母、通信反向梯度、无重复无遗漏的 gather 顺序。用户指定的 reference 放置规则必须先与原实现对照，不可仅按张量均分实现。

每次改变数据坐标、尺度、token 顺序、attention 结构、采样或训练状态，更新契约版本和相关测试。不能以 strict=False 隐藏预训练权重缺失。脚本必须支持从任意工作目录调用；配置改动同步修改 CLI、文档和恢复契约。
