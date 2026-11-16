## 2026-11-16：八节点与三节点新一轮补证据

现有no_spatial_recovery和no_query_context均已完成4096步，不重跑。
八节点只补no_scene_context：共同joint4初始化、原生1752×1168、16帧、SP8/DP8、
累积4、4096步；保留局部High-Res Memory与Ω全局交互，隔离Scene条件化贡献。
三节点先DTU4帧Ours/Ω/DA3，再16帧Ours/Ω，显式跳过已知DA3 native16容量失败。
评分批量KD-tree查询保持原指标数学定义，先封存预测并独立保存pose；表面不全22景不出总体均值。
新campaign显式复用旧审计，不能跨源码身份静默搬旧预测。原路径、原入口和平台CPU保活保持。
启动命令见[本轮安排](doc/EXPERIMENT_CLUSTER_FOLLOWUP_20261116.md)。本地检查不代表集群完成。

## 2026-11-16：24小时追加公开模型推理

用户暂不训练，改为扩充表1的公开预训练模型比较。VGGT-1B→Pi3X→MapAnything
按模型串行下载、完整SHA校验后自动推理；两台独立8卡910B1分工，固定24h截止。
沿用1752×1168和1/2/4/8/16帧的原48窗口，1078帧/3234载荷在新WAI镜像逐一SHA吻合。
新OBS前缀为bucket-2565/y00856278/y50046448/fvtr_omega；旧ADS个人前缀对新机器403。
新增适配位于可选paper_eval路径；不修改现有训练契约。当前机器软件版本不同，先只补质量，
不能把新旧环境时延混算。保持public-pretrained与ours-adapted标签，未完成格子不生成均值。
CPU回归和小输入完整网络NPU算子检查已通过。VGGT真实权重校验通过，原生1/2/4/8帧各48窗口已完成；
其余权重仍按队列下载，未验收的结果不自动进入论文。后续队列追加Pi3、StreamVGGT；Fast3R适配仍在验证。
用户明确这两台SSH机器无需保活，现已关闭，默认ModelArts保活不变；后台每20分钟检查至原24h截止。
见[本轮协议、路径及边界](doc/EXPERIMENT_PUBLIC_BASELINES_20261116.md)。

## 2026-11-14：八节点＋三节点补论文证据（准备中）

用户可用不足三天，默认八节点顺序跑no_spatial_recovery→no_query_context两组4096步，
共同joint4父、原生1752×1168、16帧、固定数据/LR/损失；单独no_scene_context可选，不再加seed。
三节点并行DTU实际所用文件审计，再固定4帧→16帧三模型外域评测。
模块/外域核心结果优先正文，完整分项与细节入补充。没有新数值时不填预测结果。
见[启动与协议](doc/EXPERIMENT_PAPER_FOLLOWUP_20261114.md)。
旧主模型默认路径保持；新模块策略仅改变指定前向/冻结/优化器组，完整state继承，exact resume不放松。
新策略运行自己的SP/容量/64pilot，metadata SHA复用而不再重算几何或枚举窗口。
测量跨节点完成同步使用writer真实双写验收后的共享owner证明；训练晋级沿用两个根的全rank可读要求，先验证可见性。
本次启动在可见性预检尚未进入权重准备/训练：平台output挂载允许复制但拒绝os.replace。
已改为/cache本地原子生成→Storage.copy到两个目的地→SHA回读，未改模型/数据/优化器。
同SUITE_ID、RESUME=0，新ABLATION_ATTEMPT_ID=ablation_20261114_02重启，保留旧launcher记录。

## 2026-11-14：结果已归档，当前状态以统一台账为准

入口：[统一实验台账](doc/EXPERIMENT_LEDGER.md)。main16 final4096已完成；
独立矩阵43/45质量单元及SP8计时完成，DA3原生8帧capacity_limit、16帧failed，不能写45/45成功。
原生16帧同条件单卡相对Ω快19.143倍；876×584全部帧数深度落后于Ω/DA3，且原生16帧单卡显存高于Ω。
三臂DL3DV final2000齐全，FastViT简单替换负结果已保留；硬件不一致，不给三臂加速倍数。
当前架构保留Ω的global交互，Scene Tokens条件化而非稀疏替换。旧训练验证、DL3DV伪GT、
新窗口尺度对齐可见表面点云按不同协议分表；内部cloud指标已有，官方全mesh及跨域泛化仍未完成。
训练吞吐只用于平台监控，不进入论文/研究展示。下方日期记录是历史快照，若状态冲突以本节和台账为准。

## 2026-11-13: main16 final4096 reviewed

Read doc/RESULT_MAIN16_V17_FINAL.md. New export supersedes the earlier step2566
snapshot: continuous4096 updates,95 fixed-window evaluations recomputed,rank0 and
review complete,publication synced,final=best4096 SHA289986c8...01e012fb8.
Actual parent is joint4 final1800,not joint8. Native16 AbsRel .049845->.039829,
relative rotation .778890->.426480deg,edge .150417->.146698. On matched old8v,
main16 improves depth6.233% and rotation8.694% over completedjoint8; not causal
module evidence. Last596 updates still improve depth1.825%; boundary plateau.
Allocated32.281GiB/reserved63.861%; no independent inference timing in this export.
Some local preview files are empty and geometry NPZ truncated; aggregate JSON
and inspected main16 PNG/PLY remain usable. No formal fused-cloud benchmark.
No all-rank final receipts or checkpoint payload locally; parent acceptance still
uses existing cluster checks. Preserve architecture/training/source contracts.

## 2026-11-13: paper follows the implemented architecture

User chooses the current architecture for the manuscript and explicitly asks for
a research paper rather than a technical report. Main story: compact FastViTHD
geometric tokens retain Omega's frame/global interactions; native encoder features
feed local high-resolution recovery through query memory and spatial residuals.
Scene Tokens are scene conditioning, not global-attention replacement or measured
attention acceleration. Replacing most global layers is an optional later study,
not a prerequisite for this paper. SP supports execution and goes mainly in the
implementation supplement. Keep main text on research question/mechanism/controls;
put hyperparameters and extra experiments in supplement, run IDs/receipts/audits
and remaining experiment queue in internal notes. Current main16 step2566 export
is incomplete, so no final16/SOTA/speedup or fused-cloud claim. Manuscript is in
D:/workspace/FVTR-Omega-paper and synchronized to the existing Overleaf project.
No active experiment code, configuration or checkpoint contract is changed.

## 2026-11-13: pool4 finished; heterogeneous timing stopped collection

Actual suite paper_20261111_02 completed DINO pool4 final2000 and independent
2v/8v measurement, with all24 completed/synced and3 successful launchers.
2v AbsRel native/pool4=0.076143/0.130135; relative rotation=0.178539/2.161831°.
8v AbsRel=0.082665/0.149744. This is a compression baseline, not FastViT results.
Native timing has16 B1+8 B2 ranks; pool4 has24 B2, so pooled speedup is invalid.
Collector now preserves strict default comparison and permits explicit quality-
only reporting on device_name mismatch; all other scientific protocols remain.
No training rewrite. Use original entry, actual suite_02, PAPER_REUSE_POOL4=1,
fresh attempts and START_PHASE=control_fastvit_s4_s3407. Both old controls are
SHA-verified historical evidence, not rerun. See RESULT_PAPER_V18_POOL4.md.

## 2026-11-12: main16 startup reconstruction

The latest `fvtr_omega.rar` contains eight nodes stalled in input preparation,
not a failed optimizer run. Key source hashes match the pre-db16551 preparation
implementation. Last recorded keepalive workers were active on all 64 NPUs;
npu-smi showed 79–89% AICore usage, so the archive does not prove utilization
caused the platform termination. It does prove approximately 124 minutes of
CPU preparation with no training metrics.

Startup-v2 keeps the original checkout and launcher. Fixed 4/8-view anchors are
staged by their pins; complete native16 publications bypass planning/auditing;
partial native16 work uses exact, sharded cached plans and geometry receipts.
The reader validates hashed materialized windows rather than enumerating them
again per worker. Producer canonical selection and graph/geometry policies stay
unchanged. Fresh source/config agreement, bounded CPU work and publication under
all-card keepalive prevent silent indefinite waiting. The new reader fingerprint
requires a fresh campaign, initialized from the same parent; prior accepted
64-rank SP/capacity evidence is reused with exact reviewed reader SHA deltas.
Actual data pilot64 still precedes automatic continuation to 4096 updates and
final quality/independent SP1/SP8 measurements. 4096 is a budget, not a claim of
convergence. No new architecture or reconstruction result is claimed here.

# Project context

## Single-seed paper followup, 2026-11-12

用户取消seed对照；三节点先pool4、再FastViT，各沿原三臂协议训练2000步，已完成DINO不重训、不重测。
随后顺序测量native joint8/joint4及Ω1/2/4/8，先补当前可比的质量/时延/显存；DL3DV与ScanNet++分表。
标准入口仍为`/cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_paper_v18.sh`，
`PAPER_PLAN=controls_followup PAPER_SEEDS=1`、原SUITE_ID、新launch和measurement attempts，见v18协议。
训练前验证并双写DINO历史小JSON证据包，保留原测量时间、硬件、SHA和24rank完成证据；
未知旧平台OBS路径不被当作已验证，复用证据不冒充本次重测。完整三臂表仍须通过协议兼容检查。
两新训练臂各容量3步→真实64pilot→自动2000→独立测量；不复制checkpoint/PLY，不改八节点活动模型。
单seed不宣称统计稳定性；最重要的最终16帧同条件对比等有效checkpoint及完成证据出来后补齐。

## Main16 preparation CPU reuse, 2026-11-12

恢复作业尚未训练，ps显示准备子进程持续近99分钟、约95%单核CPU。未观察远端调用栈；
静态核查确认原4/8锚点及16窗口存在串行全场景重算、同一快照多次语义校验。
恢复入口改为固定bundle复用4/8锚点；16帧原算法按节点和spawn进程分片，完整窗口列表
双写缓存，绑定父源、记录、policy和算法SHA。派生记录精确比对已验证父记录+窗口计划；
同进程语义结果复用前仍全量SHA。新增进度/失败广播，旧几何chunks及模型/训练契约保持。
用户要求只能重启，标准路径与入口不变；main16_20261112_01改用prep_03/recovery_03 attempts，
旧state_04设备验收复用，真实64pilot后续4096。详见EXPERIMENT_MAIN16_RECOVERY。
集群耗时及正式训练验收仍待重启结果；不得用本地缓存测试宣称质量或速度收益。

## Main16 runtime comparison correction, 2026-11-12

恢复启动未进入训练：旧容量回执torch.__version__=2.7.1+cpu，新复用读取package metadata=2.7.1。
用户打印的3个allocator变量均null，与旧证据一致；其runtime_version打印了模块，尚不是实际版本值。
统一用torch.__version__并精确保留build，真实配置差异继续拒绝；stdout和双份failure载荷带字段级新旧值。
回归fixture改用原runtime_memory_policy生成，覆盖包元数据与runtime不同、真实差异及8进程同步。
沿原campaign/pilot/RESUME=0重试，只换CAPACITY_ATTEMPT_ID=main16_20261112_runtime_02，缓存不变。

## Main16 preparation recovery, 2026-11-12

最新导出确认state_04的全部64rank SP v5及16帧SP8三次完整容量更新通过；
正式训练未开始，输入878/951场景处理完、6个failed但旧审计仍继续。
恢复方案见doc/EXPERIMENT_MAIN16_RECOVERY.md：新campaign明确复用原设备回执、父权重及v4通过chunk，
新v5数据配方只对完整可验证的几何失败隔离非固定16帧验证场景；IO/hash/形状等仍立即失败。
保留旧1/2/4/8及选定16帧验证锚点，隔离证据/覆盖计数随快照保存，不宣称全源通过。
原入口及源码目录保持。用户要求训到收敛，不按24h截断；首轮显式4096步，真实64步pilot必须通过，
收敛看验证曲线，不能仅以步数或容量通过宣称质量已提升。新集群训练仍待执行。

## Spatial residual decoder proposal, 2026-11-11

用户希望下一八节点实验借鉴U-Net式S2/S3深度残差。参考指定入口encoder_skip确实开启；
我们v17也已有Late S2/S3与v16 detail，不能表述为未实现跳连。
见doc/PLAN_SPATIAL_DEPTH_RESIDUAL.md：改进重点是空间条件分支作用微弱的问题，
拟用保持零特征零残差的局部窄通道decoder、DPT context乘法调制、直接预测log-depth残差。
同父同预算继续训练作控制，先原监督，再独立测试高频残差辅助；不改当前活动模型或声称已实现。
已完成DINO native控制的有效数据也补入论文，保持它是未压缩参考臂而非FastViT收益的身份。

## Three-node DINO control completed; report collection fixed, 2026-11-11

本地导出确认paper_20261111_01的DINO native seed3407连续2000步及独立测量完成，
训练/测量各24rank complete+synced、3node退出0；pool4仅node1/2准备，无训练checkpoint。
双帧val2592窗口AbsRel0.204→0.076、相对旋转0.314°→0.179°；八帧1296窗口0.181→0.083。
独立推理合并7200次/协议的P50双帧188.611ms、八帧197.353ms（256×448/SP1），
不能与原生ScanNet++或尚未完成的压缩臂直接作速度归因。
见doc/RESULT_PAPER_V18_DINO_NATIVE.md。双帧最后500步深度仍改善2.316%，八帧略回退0.547%。

中断发生在collect回查历史native_joint8双份报告；旧代码混用持久owner与当前平台OUTPUT_URL，
缺副本和内容冲突报同一句话，非leader还会越过collect先进入下一组。新代码明确每目标状态/SHA：
缺历史副本只记pending_publication并排除对比，当前阶段必须双份，冲突/访问失败仍拒绝；
所有节点在独立attempt下等待node0报告双写或失败广播。模型/训练/科学指纹保持。
下一轮沿原入口从control_dino_pool4_s3407 fresh pilot开始、新PAPER_ATTEMPT_ID；不重跑DINO。

## Main16 common-state gate v5, 2026-11-11

本地norm_03完整64rank证据：step1全部通过。step2中56rank完成梯度比较，仅DPT
resConfUnit1.conv2.weight超Linf，整体相对L2为0.076955%；另8rank被旋转角差0.000170767°提前阻断。
64rank的Scene Token同一坐标参数差从1.23394948e-5变为1.23407008e-5，本步仅增长约1.206e-9。
这两步起点已不同，不能把差异传播直接当作相同输入状态下的SP计算误差。

v5保留实际两步轨迹，另从SP1第一步完整快照精确恢复model/Adam/scheduler/RNG后执行SP2第二步；
同状态两步继续逐梯度RMS+Linf，实际轨迹第二步逐梯度RMS并保留Linf诊断，两个分支必须都通过。
历史Adam例外须前一步整体检查通过、相同旧超差坐标、本步新增更新差受限、两侧更新均可复算，
整个参数RMS仍受限。四项旋转角单独按绝对0.001°比较，不改变相机编码、loss或训练指标。
有限输出失败也写全梯度。新回执v5与两臂完整性在64rank容量封存时强制检查。
多一次临时SP2更新，无额外永久checkpoint；不改变生产模型/损失/SP数学/BF16/科学续训指纹。
标准入口、原campaign及缓存保持；新CAPACITY_ATTEMPT_ID重试，设备验收/16帧容量/质量仍未完成。

## Main16 three-coordinate gate evidence, 2026-11-11

numeric_02在SP2 step1剩3/1576梯度张量失败：FastViT network.7的三层QKV，每层1769472元素中1个；
相对L2依次0.0047385%/0.0051353%/0.0050549%。三个坐标是(1809,576)/(2040,576)/(1623,576)，
均属V投影；同列本身不证明根因。完整错误只含梯度失败，未报Adam/model/scheduler失败。
v4将全模型梯度验收明确为每张量RMS与Linf双预算，保留1e-3相对项、RMS绝对1e-8/Linf绝对1e-5。
旧逐元素超差保留定位信息，不再单独否决；这是范数意义的工程等价，不是每个弱分量或bitwise相等。
两个有限临时更新及精确恢复现在同次采全，再统一拒绝/通过；任一失败不能启动容量/训练。
仍保留原输出/loss、Adam解释条件和SP4/8小fixture。生产模型和科学合同不变；设备两步及原生16仍待通过。

## Main16 near-zero numerical gate v3, 2026-11-11

用户补齐失败名录：70/1576梯度张量、282/967037369元素超旧门槛，无非有限；其中24项为
inter-frame k_norm.bias。上一版纯relative L2对约1e-10的零方向不适用。v3增加1e-8的绝对RMS下限，
逐元素以reference tensor RMS作相对尺度下限；保留1e-3相对系数和1e-5逐元素绝对系数，所有张量都检查。
Scene Token geometry_output.weight梯度已通过，只有更新后的一个权重超差。按零初始化、首步lr1e-4/
eps1e-8反推，两侧裁剪后梯度约-3.7605e-9/-6.5774e-9，CPU Adam可重现权重2.73285e-5/3.96770e-5。
这只是基于配置的解释，不冒充设备梯度实测。v3必须逐坐标验证eps主导、按各自历史/动量复算Adam，
并限制整张量参数偏差，才允许解释该类旧逐元素超差；原错误与证明仍落盘。不能简单跳过state检查。
生产模型/SP/优化器/精度和原启动入口保持；64rank设备成功仍待重跑。详见main16协议最新v3节。

## Paper suite startup configuration correction, 2026-11-11

三节点v18的普通DL3DV控制配置误启用consolidate_windows，触发旧recovery专用合同，训练前退出。
已移除该多余选项，保留逐rank逐窗口结果与独立测量汇总；不添加recovery_experiment或修改三臂模型。
9项v18测试通过，其中全部三臂×两seed实际调用quality/recovery合同校验。
原suite从失败的control阶段、RESUME=0、新PAPER_ATTEMPT_ID启动，已完成的原生测量保留。

## Main16 backward gate update, 2026-11-11

本轮已通过输出/loss/尺度比较；用户补充确认HF32关闭生效，首个前向超阈值边界是Ω
`frame_blocks.18`。首个encoder梯度18/864元素超旧容差，max_abs=1.769e-4、mean_abs=5.073e-6，
无非有限值。全局平均后各rank报告相同，不是64个独立错误；仍不能证明其他梯度/Adam已通过。
[SP门禁v2](doc/EXPERIMENT_MAIN16_V17.md)把完整模型反向和前向的数值预算分开：
每个梯度张量同时满足rtol=1e-3/atol=1e-5与relative L2<=1e-3，零参考梯度要求精确零。
全梯度与更新后model/Adam/scheduler统计在同一次尝试保存；有限超差先收集状态，再全rank一致拒绝。
输出/loss、Adam与参数容差、SP4/8数学fixture和精确restore不放宽，不改变生产计算/科学契约。
这是纠正诊断口径，不是已确认的910B根因。尚未开始原生16容量/训练，CPU不能替代设备回执。
保留campaign、RESUME=0、标准checkout，换新的CAPACITY_ATTEMPT_ID复用已有数据/权重缓存。

## Additional three-node paper suite, 2026-11-11

用户新增24张910B、3–5天，独立于八节点main16。见[论文补充实验](doc/EXPERIMENT_PAPER_V18.md)。
标准入口train_paper_v18.sh先重测joint8/joint4与原版Ω原生窗口，再DL3DV256×448双帧三臂各2000步/两seed。
两压缩臂均用同seed可学习恢复，全部encoder/Ω/DPT联合；只按固定快照读取，不重审计。全节点准备完成才torchrun。
每臂容量3更新→真实64→自动2000→全rank双写→质量/独立计时；DL3DV与原生ScanNet分表。
可独立重试测量ID，原版Ω明确设备OOM单独记证据；不缩图/伪造结果，其他错误仍失败。
本地完整基座CPU和生命周期测试不是910B验收，未启动集群；新增模型选项改变科学源码，活动八节点不原地更新。
Scene Token/Memory消融、稀疏替换dense global、DA3/外部基准仍待补齐。

## Main16 SP preflight diagnostics, 2026-11-10

八节点作业停在可信4帧SP1/SP2首步的depth比较；尚未进入原生16帧容量/正式训练。
旧assert的msg覆盖了torch的数值详情，因此无法凭原日志判定差异量级或具体根因。
等价检查现显式关闭NPU conv/matmul HF32、设置must_keep_origin_dtype并记录回读；
只影响独立检查进程，不改正式BF16训练。RTOL=1e-4/ATOL=1e-5不变。
scripts/sp_gate_compare.py与sp_gate_trace.py保存逐rank输出/loss/scale误差、首个超阈值边界，
以及梯度是否实际完成比较；hooks在反向前移除，中间层差异只用于定位，不另设准入门槛。
临时模型/Adam/激活文件放launcher已排除的.checkpoint-cache，JSON证据继续双写。
npu_checkpoint仅改用底层UntypedStorage查询device，保留typed重建所需dtype/offset/stride。
完整Apple/Ω基座＋新模块的双进程CPU前向检查：depth最大差5.96e-7，88处记录均通过；
本机无已训父权重/NPU，不能据此声称910B根因已证实或设备门禁已通过。
预检失败且仅launcher产物可保持campaign、RESUME=0，更换CAPACITY_ATTEMPT_ID后重试原入口。

## V16 joint8 final2000 reviewed, 2026-11-10

见[最终八帧复盘](doc/RESULT_QUALITY_V16_FINAL8.md)：连续2000步、rank0完成/双写及review匹配，
final/best SHA77969e4fab7922b814086590f5a79b7438291908e9e885c950c9aec513c71cc9。
8v主验证AbsRel .058317→.052556（−9.88%）、相对旋转−24.34%、点L1−9.62%；
同旧4v深度再改善4.53%，34/48窗口、10/12场景改善。8v边缘仅改善1.51%，旧4v0.48%，1v略退。
新增细化即时关闭差异仅0.02427%，不能将整体收益归因新分支或只归因帧数。
训练35.147GiB/reserved66.187%、中位5.302秒、DI802.72，最后500步趋缓。
joint8测速未完成：node0输入准备未见结束、node2停在checkpoint准备、node1等待master超时。
无需重训2000步，当前无8v推理时延。全部训练worker回执和checkpoint载荷未导出，
集群选joint8父权重仍需完整完成/SHA门禁。下方“本地final只有64”已由本次导出更新。
用户最新纠正：Scene Token应替代大部分dense全局交互。v17保留19global，仅为质量增强/SP基线，
不能称最终稀疏加速完全体；下一结构需减少dense层和通信。本次不修改模型/训练源码或旧run身份。

## Full main-experiment implementation review, 2026-11-10 — supersedes older entries

全部8节点/64张910B只用于一个原生16真实帧、当前已验收可用数据的联合训练实验。
最新要求包含**独立Scene Token＋High-Res Memory＋固定节点内SP**，不是只扩帧。
见[main16执行协议](doc/EXPERIMENT_MAIN16_V17.md)。候选SP8/DP8/accum4，有效32场景/更新。
本地reader/编码器/稠密head、Ω Query与MLP分片，跨卡gather K/V；只有最终17prefix及CameraHead重复。
8个独立scene tokens不替代原17prefix，条件化Ω层4/11/17和DPT；原19个global层仍保留。
每帧64个可学习query读取原生S2/S3＋Fourier坐标，无固定8×8平均池化；新增818048参数。
新模块零残差起点且严格白名单初始化；原父模型所有参数/持久buffer按键/shape/dtype/layout预验证。
本地八帧final.json为step64；除非集群发现完整验收final2000，否则直接使用用户固定joint4 final1800
（SHA d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df）。新优化器/调度/RNG/样本流。
源码仍在/cache/yexiaoyu/FVTR-Omega，main交付；不修改运行中作业源码或旧run身份。
真实父模型4帧中心crop SP1/SP2等价→SP4/8真实Ω block fixture→原生16完整SP8更新/Adam常驻验证/保存恢复容量→16数据准备→
64rank真实64步pilot→全rank验收自动精确续训→旧锚点与16主验证、SP1质量和SP8场景推理测量。
所有真实910B/HCCL/OBS、数据覆盖、64rank完成与质量收益均待集群证据；CPU通过不能代替。
修复草案遗漏的SP loss调用、capacity SP接线、未调用的设备等价门禁、源码inventory身份比较和SP8独立测速。
本地SP1/2/4/8、真实trainer SP2精确恢复、容量/数据/测量回归通过；详见[审查记录](doc/REVIEW_MAIN16_IMPLEMENTATION.md)。
campaign main16_20261110_01，保持原checkout；48小时测量预算在step0封存，64步通过自动接续。
下文是历史记录，拆64卡多实验或SP/Memory未启用的旧建议不再是本轮执行计划。

## Short resource window, 2026-11-09

用户有8节点/64张卡，但仅几天。建议[48–72小时投稿前安排](doc/SUBMISSION_SPRINT_64_NPU.md)：
24卡原拓扑接续8v，三个8卡encoder/token控制，8卡统一强模型/外部评测，8卡关键消融/单一候选。
8v旧断点保持world24；控制用独立新run、同预算/恢复结构。当前仅计划，未新增启动脚本或提交作业。
先补Ω/DA3同设备质量—时延、继续训练归因；有余量才试几何困难query。16v/SP/cache未实现不列已完成。
原生ScanNet++reader不可直接改成低分resize，旧DINO池化控制尚需接可学习恢复；新协议需单独验收。
训练/评测分别保存实际预算与源码/窗口/权重身份，不把64卡DDP吞吐算成单场景加速。

## Latest handoff review, 2026-11-09

见[四帧测速与八帧pilot复盘](doc/RESULT_QUALITY_V16_PILOT8.md)。joint4独立测速24rank/三节点完成，
1/2/4v P50为189.916/207.320/312.789ms；八帧已连续训练64步并完成各48窗口验证，
allocated35.142GiB、reserved63.851%。用户日志确认全rank gate通过并自动进入2000步续训准备，
最后停留在prepare_multiframe_inputs复核；未见终止栈，不能将停止归因于404。
8v AbsRel .058317→.059360，旧4v .065314→.066517，仍是早期pilot而非完整质量结果。
首次发布原先对未上传对象重试checksum，引起大量404；改为按快照LIST后复制缺失对象，
保留双份完整SHA/修复/ready顺序，并补每50对象进度。仅IO准备修改，不改变科学训练契约。
原campaign以START_PHASE=joint8 START_STAGE=train RESUME=1接续，保留成功joint4测量ID，
新准备attempt复用数据快照；标准checkout不变。16v/SP/Memory/Scene Token仍未启用。

## Latest reviewed result, 2026-11-07

v16四帧200热身＋1800联合已完成；同48窗口AbsRel下降8.32%、边缘2.93%、相对旋转5.98%。
法向loss下降35.75%，但新细化关闭的即时AbsRel差异仅0.00633%，不能将组合收益归因新分支。
训练26.52GiB/reserved48.14%，末300步趋缓。见[完整结果](doc/RESULT_QUALITY_V16.md)。
自动流程停在joint4测速：各节点config文件路径被误放入全局一致性检查。测速语义比较已修复，
支持START_STAGE=measure＋新MEASURE_ATTEMPT_ID从已完成报告接续，随后自动8帧；原路径和模型契约不变。
本地没有8帧或有效推理时延。当前8帧仍是下一阶段，16帧/SP/Memory/Scene Token未启用。

## Quality-first expansion, latest direction 2026-11-06

用户明确“不要太保守，我们要的是效果”：容量允许就继续加有效结构和真实帧数，
显存压力出现时接工程优化；E1/SP2不再作为所有后续训练的前置条件。
已排入[效果优先计划](doc/PLAN_QUALITY_SCALE.md)：4v浅层/8、/16恢复＋coarse/边缘/多尺度/法向监督，
短暂冻结热身后联合训练，初始预算200+1800更新；同时准备8v，再推进最多16v。
保留Ω24组/48block和已训练v14完整Late；官方/8为192通道、/16为384，不能照抄图中96/192。
候选先追组合效果，关键消融后补；目标edge相对改善10%+/整体5%+，是目标不是已测收益或停工门槛。
新帧数先短容量预检并复用源审计，内存紧张再插入E1/SP等；SP本身仍需等价验证。
已实现为[v16实验](doc/EXPERIMENT_QUALITY_V16.md)：标准目录的 `train_quality_v16.sh`
一次作业顺序 warm4 200→joint4 1800→joint8 2000，自动容量3步/真实64步检查、整模继承、
双写完成、推理计时与GT/点云报告；训练schema v12。新增928,128参数恢复模块零残差起步，
旧v14全部权重保留；联合阶段FastViT/Ω/完整depth均训练。新8帧连通图复用逐帧审计，
8帧主验证与保留旧锚点的1/2/4帧验证分别固定SHA，不把两种窗口均值当成纯加帧收益。
本地检查与真实集群完成分开；尚未启动v16或获得910B容量/效果结果。16帧和SP仍待下一阶段。
以下早先E1→SP2优先排期已被本条替代，已有结果和各实验契约保持有效。

## No-skip v15 control reviewed, 2026-11-06

见[v15复盘](doc/RESULT_CONTINUATION_V15.md)。标准FVTR-Omega入口的无旁路1000步、三节点完成检查，
以及no_skip/Late/Pyramid各24rank同批重新计时已核查；本地导出不等于实时OBS重验。
双帧AbsRel .067319/.068566/.067585；无旁路相对共同父权重降低8.42%，优于Late，和Pyramid接近。
边缘.165624/.166074/.165557，Pyramid仅比无旁路好.040%且区间跨0，时延高19.31%。
此前主要收益可由继续训练解释，当前旁路没有证明稳定的整体质量—成本优势；历史科学源码差异和单种子仍保留。
v15末250步深度仍降1.105%，不是v14式平台。训练峰值34.41GiB、reserved61.20%、DI639.55；
本v15没有打开v14的encoder/head重计算，不能把两轮显存当纯帧数比较。
保留v14四帧完整权重，继续E1→4v固定SP2；v15作简洁质量—速度对照，新细节机制先证明空间条件性。
本轮仅结果/网站/文档更新，没有新模型实现、启动或自动替换；以下旧的“v15待结果”现已由本节更新。

## Native four-view v14 results reviewed, 2026-11-06

本地`multiframe_20261105_02`导出已复盘，见[结果](doc/RESULT_MULTIFRAME_V14.md)。
1000连续更新、18次48窗口1/2/4v评估与24rank原始推理记录复算通过。
4v深度/相对旋转/点L1改善6.86%/12.26%/7.44%，末段平台；单帧总体保持，两个4v预览深度退步。
训练峰值26.37GiB allocated / 48.11% reserved；加权DI756.25；4v P50 303.15ms、推理峰值7.893GiB。
这是SP1的24独立副本，不是SP或Ω/DA3同协议加速证据。
仅rank0训练/双写回执，缺全worker/launcher/capacity和完整checkpoint字节，不补造完整作业验收。
集群科学指纹30026b82(65文件)与本地4c23c153(64)不同，实际源码身份须保留。
下一步E1→现有4v固定SP2，独立v15补归因；8/16v另做数据及容量验收。
本轮仅更新文档和项目网站，不修改模型/训练代码，不启动新实验。下面旧状态保留历史。

## Reference-driven memory engineering priority, 2026-11-05

用户指出显存工程本属核心目标，不接受反复报错后才补救；已重新沿原PathB guiYang启动链路核查。
见[工程对照与接入顺序](doc/RECONSTRUCTION_MEMORY_ENGINEERING.md)。用户确认ad07a69 v14已启动/排队；
本轮只更新文档，不改代码/配置/续训契约。E1 bucket views＋更新后清grad＋allocator记录待接入；
E2以当前4帧验证固定SP2，含Ω CameraHead跨帧prefix、全scene尺度/各loss归约；E3再SP4/8与8/16帧。
参考确有DDP桶复用、local-frame预算和SP本地稠密计算；所选geometry路径并未启用Encoder checkpoint或DPT chunk。
两端head都保持FP32；参考NPU math SDPA fallback并非省显存招数，不能盲抄。
已有prototype分支早于当前upsampler/skip等接口，不可直接合并当成可用SP。E1–E3没有新设备测量或实现完成声明。

集群工作流（2026-11-05用户明确）：在`/cache/yexiaoyu/FVTR-Omega`正常git pull，运行原入口。
不要求改目录名、上传源码包或换脚本；容量预检由原入口自动完成。新run只更换campaign/attempt编号，
命名派生规则保持。上次回复中的`FVTR-Omega-v14-memory`是额外交付安排，已撤回作为默认操作流程。

## v14 capacity-first repair, 2026-11-05

最新日志定位为合成容量预检第2步after_backward：24rank peak allocated=54,615,442,944 B，
reserved=58,680,410,112 B，占总量89.65%，free约3.4 GiB。第1→2步峰值增量7.158 GiB，
与965,291,193可训练参数的两份Adam moment理论7.192 GiB几乎一致；不是已证明的OOM或泄漏。
整encoder单段重算不足，现改stem+block非重入重算，并显式开启
`train.depth_head_activation_checkpointing`（训练DPT逐帧解码+checkpoint，含learned upsampler/skip）。
模型state keys、数据/窗口、4帧、FP32 head、全部训练参数保持；eval/inference原路径保持。
容量policy启动打印且失败时落盘；85%门槛、三步+常驻Adam验证不放松。当前尚无新910B容量结果。
只留下launcher的容量失败可原campaign以RESUME=0重试，fresh guard继续检查；正式旧run不能跨源码resume。
本地回归覆盖65项及29 subtests（分批执行）：encoder含CPU bf16前向的精确梯度/RNG一致性、
真实DPT分帧梯度/默认Adam更新、双rank Gloo三步、容量先行/阻断、全权重初始化、恢复和四帧配置。
配置不变量测试已显式加入新的训练显存开关；网络/学习率/预算仍与父配置一致。lint、编译、Bash语法通过。

本次已进入真实四帧更新：step1 allocated峰值43.83 GiB、全局reserved比例80.91%；后续超过85%主动停止。
原异常未记录触发步和各卡数值，不能把step1当失败值或当作已证实OOM。
[启动修复](doc/V14_STARTUP_RELIABILITY.md)：fresh身份/双写检查提前；同形状/全拓扑3次完整更新的独立容量测试
先于数据准备，并覆盖带Adam状态的验证；不保存探针训练状态、不改变正式起始权重/数据流。
显式开启FastViT训练激活重计算，BN统计冻结，缩短prediction/target/skip-off张量生命周期；
训练与验证显存失败保存逐卡原始字节。新train策略和科学源码要求新run，不resume旧v14。
封存快照正确载荷不重传，坏副本按SHA修复。所有节点完成测量后再生成报告，避免阶段错位。
v15原196ac9c包保持独立源码；本轮没有真实910B/OBS新验证、没有新质量结果。

## Independent queued continuation control v15, 2026-11-04

- 用户希望在`multiframe_20261104_03`后排队不依赖其产物的新实验。选取已有证据欠账：
  从v13共同父权重v12 control final1000（SHA a559ef07…、contract fa24d3b6…）训练无S2/S3旁路对照。
  [完整方案](doc/EXPERIMENT_CONTINUATION_V15.md)。不等待v14权重、四帧manifest或质量结果。
  8/16帧正式训练仍依赖四帧容量结果，本独立控制不成为后续结构准备的永久门槛。
- 新配置`scannetpp_continuation_v15.yaml`模型与父v12 control一致，data seed3409/train seed3407、
  六组LR、loss、1000步与v13两臂一致；默认3×8、原生2v，新增24000窗口/48000图。
  使用现有v10契约和严格整模初始化，不修改模型/reader/trainer；科学源码应保持4fa81a52…。
- `train_continuation_v15.sh`自动64步检查→精确resume1000→全rank/两目标验收→三模型计时→GT/深度/点云报告。
  数据只复用已发布v11快照，不重审全库，不构造四帧；CPU环节均走全卡保活。
- 训练后`measure_continuation_v15.sh`依次加载no_skip和已完成v13 Late/Pyramid的固定final权重，
  在当前同一分配重新测1v/2v完整depth/camera/points，避免沿用旧硬件时延。
  每种计时后必须全部rank/launcher完成并双写，再进入下一种。
- `compare_continuation_v15.py`严格汇总无旁路各rank的48窗口，与历史两臂配对；双写比较HTML/JSON、
  6案例18张GT/深度预览，附三份可旋转点云报告。node0构建，其他节点全卡保活等待并核验两目标。
  历史科学源码不同、初始分数不一致或改world导致预算不同均显式报告，不据此声称严格源码因果或SOTA。
- 为保护当前v14，交付源码包单独解压至`/cache/yexiaoyu/FVTR-Omega-v15`，训练缓存仍用已有/cache目录。
  此为当时保护活动v14的历史交付。2026-11-06用户确认沿用正常拉代码目录，现统一从
  `/cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_continuation_v15.sh`启动，不要求独立源码包。
  三个入口脚本均按自身位置定位checkout；本次仅更正文档，不改模型、训练或恢复契约。
  当前未收到真实v15训练或提速结果；本地流程/比较/恢复校验不能替代910B运行。
- 本地相关回归34项、22 subtests通过；报告顺序调整后v15定向15项通过，隔离报告目录再复查2项通过。
  覆盖64→1000门槛/失败阻断、续训/测量恢复、3模型实际测量CLI路由、源码/预算差异标示、
  全48窗口汇总、GT色域/帧匹配、三份点云报告、双目标发布与失败广播/等待校验。
  最初3项测量测试缺少本地临时运行目录，补齐MEASURE_RUN_BASE测试参数后通过。
  实际导出的旧v13元数据兼容性也已核对（新对照只构造测试元数据，不产生/声称新模型结果）。
  Python/YAML编译、lint、Bash语法和diff检查通过；科学源码仍为63文件、SHA
  `4fa81a5231e4b16856b93edee6bbfe0fbc10f3b2e9e6d5260c9ec9272869582a`。

## Small four-view preparation reuse optimization, 2026-11-04

- 用户反馈准备约50分钟，授权仅做小范围复用优化。正常缓存回执仍核对两目标的配方身份与内容SHA，
  一致时不重复上传或写后回读；只修复缺失/损坏副本，本地缺失或损坏只恢复本地文件。
- 四帧`window-cache/<recipe_sha256>/<scene>.json`是封存不可变回执：显式使用常规字节读取，
  避开每文件启动MoXing新进程；若缓存字节读取/校验失败，再走fresh读取确认后决定修复。
  两份有效回执冲突仍失败。首次无缓存保留完整准备及双写fresh回读。
  ready/status/训练断点指针继续fresh读取；此次没有全局关闭缓存校验或实时性保护。
- 控制台场景行新增`[cached]`/`[prepared]`/`[failed]`，结束打印每节点cache_hits、computed_scenes、
  failed_scenes和elapsed_seconds；同字段写入node report，耗时仅覆盖场景回执准备循环。
  正常命中回执的该处理环节从2次重复上传/4次fresh控制读取降为0，仍读取并校验两份远端回执。
- 模型、科学源码、几何配方和输入快照身份保持，继续使用visibility v2目录及原有效回执。
  此次不增加训练变量，也不承诺50分钟的实际缩短幅度；真实OBS耗时待集群验证。
- 本地回归覆盖37项、24 subtests通过：首次准备/三节点重试/大记录恢复、正常回执零上传和零fresh读取、
  单坏副本定向修复、旧损坏数据缓存fresh复核、冲突失败和mutable fresh路径，以及旧MVS/v11缓存回归。
  执行记录为首组36项通过，再增加旧损坏缓存用例并定向复跑13项通过；编译/格式/diff检查通过，
  新代码lint通过，共享旧文件按已有风格规则豁免。科学源码SHA保持`4fa81a5231e4b16856b93edee6bbfe0fbc10f3b2e9e6d5260c9ec9272869582a`。

## Four-view record size and quiet keepalive, 2026-11-04

- 用户重试日志已进入合并后`publish_snapshot -> validate_payload`，说明前置几何审计回执通过；
  随后`e3e0617f98`触发`Invalid ScanNet++ record descriptor`，训练仍未开始。
  descriptor其余条件来自已验父记录或重算SHA，新增窗口唯一扩大的字段是record_bytes，
  writer未适配reader的8 MiB上限。本地构造真实多帧元数据复现同一路径报错；
  未直接读取该远端场景文件，不能提供它的确切字节数或逐方向几何统计。
- 新`io/scannet_records.py`保留小记录字节格式，超限记录改用紧凑JSON，内容完整不变；
  写出前仍强制8 MiB上限，原子落盘后descriptor使用实际载荷SHA/大小。大记录事件打印压缩前后字节数；
  紧凑格式仍超限则明确失败。reader、科学源码、训练配置和visibility v2配方不变。
- 重试继续使用`scannetpp_multiframe_v14_visibility_v2`输入根，无需删除缓存或重审已通过窗口。
  新campaign/attempt后缀`20261104_03`避开失败广播和已有run目录；从父权重新初始化，RESUME=0。
- 用户明确要求保活少刷屏。每30秒仅一行活跃卡数/最大心跳年龄/mode；完整worker状态及
  `npu-smi.txt`仍落盘双写，查询失败仍打印详情。全卡GEMM、健康门槛和退出协议完全保持。
- 新4项本地回归已通过：临界大记录复现/无损恢复/三节点双写与cache复用、旧小记录字节一致、
  紧凑后仍超限拒绝、原子替换失败保护。其他reader/四帧流程/保活与释放回归52项、15 subtests通过；
  共56项用例通过。编译、格式和diff检查通过；新增代码lint通过，旧保活文件按原有风格规则豁免检查。
  科学源码仍为63文件、SHA `4fa81a5231e4b16856b93edee6bbfe0fbc10f3b2e9e6d5260c9ec9272869582a`。
  本机OBS不可访问，本次改动未完成真实集群再验证。

## Four-view preparation audit repair, 2026-11-04

- 用户首轮v14日志：node0完成317个场景准备后，两验证场景`02f25e5fee`/`612f70fe00`
  原始相对z误差中位数.16846/.41092，超过.1而失败。尚未训练，不是NPU或optimizer错误。
- 确认旧投影检查未处理目标视角遮挡；旧统计无法判断两个真实场景的具体原因。
  新增`io/visibility_geometry.py`，只接新四帧配方v2。后方超过10%容差的点单独记为可能遮挡；
  可见支持≥5%、可见误差中位数≤10%、前方超过10%容差的矛盾点≤可见点10%。
  容差复用原10%，不把原可接受的+7%噪声全部当遮挡。新增自由空间比例是项目保守策略，不是官方标准。
- 原始统计/有符号分位数/遮挡/可见/自由空间及原frame ID/ordinal均保留，4窗口×12方向收齐再判定。
  失败证据双写独立`window-diagnostics/<recipe_sha256>/<scene>.json`并纳入node report，
  不写成功cache/ready，不删除两场景或重选验证窗口。IO/解码/SHA错误仍失败。
- 输入默认目录为`scannetpp_multiframe_v14_visibility_v2`，训练/计时入口一致；原v1不会冒充v2。
  源v11逐帧审计继续复用，不全量扫描源RGB。新窗口SHA使用新run；推荐campaign/attempt后缀`20261104_02`。
  模型/loss/数据reader/初始化权重及64→1000流程不变；输入门槛通过才进入训练。
- 本地验证覆盖57项：主回归56项通过；启动测试的记录桩覆盖问题修正后，剩余1项单独复跑通过。
  包括真实射线遮挡、前方/相机错配、支持不足、±10%容差、旧协议隔离、失败完整双写、
  失败重读与三节点复用、旧v11/MVS准备及训练/计时入口。lint、Python编译、Bash语法、diff检查通过。
  科学源码仍为63文件，SHA `4fa81a5231e4b16856b93edee6bbfe0fbc10f3b2e9e6d5260c9ec9272869582a`；
  本次只改准备/启动IO协议及文档测试，配置模板未改。
- 本地验证与新命令见[实验文档](doc/EXPERIMENT_MULTIFRAME_V14.md)。本机OBS不可访问，
  两真实场景是否通过和910B四帧容量仍待集群，不将合成遮挡测试当成真实数据已修复。

## Recovery probe results, 2026-11-04

- 用户导出的Pyramid诊断已完成复核，见[结果](doc/RESULT_RECOVERY_PROBE_V13.md)：
  24rank complete/synced、三节点exit0；6个双帧窗口×7前向，0优化器步。
  固定f710dd76…完整final1000，case/汇总及均值一致；repeat深度变化、camera/K/conf变化均为0。
- 关闭旁路：六窗口等权深度误差+.12572%、边缘+.10344%；打乱空间仅+.00668%/+.00806%，
  输入置零反而−.03255%/−.03575%。6/6 shuffle边缘更差但幅度弱，不能说空间完全无用。
- 正常S2/S3旁路空间RMS占总RMS仅3.357%/1.588%，空间能量比例.1141%/.0252%；
  置零输入仍输出近同量级、跨窗口相同统计的残差。bias_only接近skip_off，feature_only接近normal：
  支持上游bias经投影产生近空间常量修正的解释，不是“只有最后bias”；feature_only仍含上游bias。
- 仅6窗口Pyramid机制探针，不能替代无旁路重新训练、全48窗口或Late诊断，也不提供速度结论。
  本地导出回执齐全，未重查远端权重字节/桶。保留较快Late，v14四帧计划不变；
  后续细节候选集中分离图像无关修正/条件空间残差，再考虑辅助监督/Memory，不自动改现有模型。
  本轮结果复算脚本/analysis.json位于D:/workspace/FVTR-Omega-assets/validation/recovery-probe-review-20261104；训练源码未改。

## Native four-view continuation v14, 2026-11-04

- 用户要求后续实验继续推进；main新增[四帧实验协议](doc/EXPERIMENT_MULTIFRAME_V14.md)。
  不等待轻量诊断，保留较快的v13 Late架构，完整final1000权重c5760cd3…初始化新run。
  原生1168×1752→pad1216×1792，固定4帧、SP1；loss/学习率/解冻范围不变，最多新增1000步。
- 新共视窗口复用已发布v11逐帧审计，要求4帧两两都属于原共视pair图；保留ID、ordinal、首帧参考。
  各节点分片准备；固定12×4窗口重读载荷SHA并检查全部12有向几何关系。
  不满足四帧的场景显式排除，各split至少保留父快照80%，不自动降阈值。
  独立snapshot与动态固定SHA配置；同窗口嵌套1/2/4v验证，不能与旧v13均值直接横比。
- train_multiframe_v14.sh自动64步容量/梯度/发布检查→精确resume1000→全rank完成→
  深度/GT/点云报告→独立1/2/4v计时→计时全rank完成。CPU阶段全卡计算保活、online读取、双写、DI沿用。
  若4v OOM或reserved>85%停止，之后定位内存或做SP，不悄悄降档；不自动升8/16帧。
- 3×8默认1000步为24000窗口/96000图，比双帧同step图像数翻倍。没有同预算2v续训对照，
  不把所有收益归因帧数。先判断同协议step0→final的位姿/point收益和1/2v能力保留。
- 数据reader变更使科学源码指纹改变，旧v13不得用此版本精确resume；推理诊断及新run严格初始化不受此限制。
  初版交付后已在集群尝试，准备失败及修复见上；仍未验证真实4v容量、吞吐或质量。
- 本地验证：新窗口/reader/报告最终28 tests、8 subtests通过；初始化/恢复/流程相关定向
  49 tests、30 subtests通过；最后收尾工程门槛失败不启动计时的shell用例再次通过。
  旧准备/轻量诊断回归已覆盖，新增代码lint、全部变更Python编译/YAML/shell/diff检查通过。
  逐项核对本地导出的v13 final pointer和完整model policy与v14一致；未重新读取远端checkpoint载荷。

## Bounded recovery probe handoff, 2026-11-04

- 用户授权先做一次轻量诊断，随后明确本地OBS不可访问，要求交付集群脚本。
  新入口`diagnose_recovery_v13.sh`默认pyramid，固定v13 final1000和6个双帧窗口、7种前向控制，
  无优化器/训练/自动推进；可选late。见[运行说明](doc/DIAGNOSTIC_RECOVERY_V13.md)。
- 只复用已发布ScanNet++快照，缺失即报错，不重新审计数据。复用旧测量权重缓存，
  新run独立双写；CPU准备保持全卡计算保活，模型阶段停止。支持按实际分配改变节点/卡数。
- hook只干预S2/S3旁路；新增repeat噪声、置零、空间打乱、末层bias-only/去bias对照，
  输出参数/幅度统计、深度/边缘/point指标和首帧图。当前训练模型/配置/科学源码指纹保持不变。
- 尚未在真实NPU执行，不把本地CPU/模拟流程检查写成真实诊断结论。4帧窗口/容量阶段仍待准备。
- 本地定向31项/30子测试通过，收尾fresh-run不覆盖修正后CLI双写用例再次通过；
  lint/格式/编译/shell/diff检查通过，科学源码指纹仍为62文件7dff55867ecf5d82bd8524419da166ed926526c5323bb7da08b98d01579c2317。

## Current v13 results and next-stage bounds, 2026-11-04

- 本次用户导出位于D:/中转站/fvtr_omega；recovery_20261103_01两组各连续1000步、
  64步精确恢复、best=final1000，48窗口配对与每组24-rank独立推理完整，重算suite完全一致。
  详见[结果](doc/RESULT_RECOVERY_V13.md)和[总台账](doc/PROJECT_ROADMAP.md)。
- late/pyramid双帧AbsRel=.068566/.067585，边缘=.166074/.165557，相对旋转=.446221/.451333°。
  对共同v12 control起点深度改善6.72%/8.06%；但没有同预算无旁路第三臂，不能全部归因新模块。
  pyramid对late深度改善1.43%、边缘0.31%；32/48窗口、9/12场景深度更好，位姿略差。
- 单卡独立SP1原生双帧P50=203.38/242.09ms（910B1，72 rank-window，中位数），pyramid慢19.04%。
  dense head单独剖析多约38ms，对应当前保留confidence原路径后的额外fusion；不能相加剖析计时作精确占比。
  训练峰值allocated=34.44/34.57GiB；DI=608.3/604.1 tokens/s/NPU，不是推理加速比。
- 六窗口关闭旁路：开启后的双帧AbsRel仅相对改善.266%/.126%，边缘.141%/.103%。
  1000/1000步旁路梯度非零，但细节贡献弱，原生窗帘/杯壶边界仍软。
  late近均匀log depth偏移/跨场景近恒定RMS只提示bias/尺度路径假设，尚未确诊。
- 保留late较快对照、pyramid质量候选，不自动选胜者。下一步建议一次有界权重/偏置/条件特征诊断，
  并行准备真实共视4/8/16窗口与4帧容量测试；该阶段尚未实现/启动，当前快照仍仅帧对。
  SP参考身份/尺度/梯度等价性可独立准备，后续Memory/Scene Token/cache按单变量推进。
- 本地训练证据只有rank0完成和双目的地synced回执，无checkpoint载荷/全workers/launcher；
  未重查远端发布或重算权重字节SHA。两臂源码指纹相同，集群科学63文件/本地62文件差异未定位。
  encoder/token归因、Ω/DA3同协议质量—时延、跨域/表面/多种子仍未闭环。
- 本轮只复盘并更新文档，训练源码未变。D盘报告及可复算脚本：
  D:/workspace/FVTR-Omega-assets/validation/recovery-v13-review-20261104/；保留六案例深度/交互点云。
  以下旧日期段落的“未提交”均是历史状态，不覆盖本段。

## Roadmap and v12 results at implementation time, 2026-11-03

- 当前状态统一见[PROJECT_ROADMAP](doc/PROJECT_ROADMAP.md)。用户要求吸收参考经验并逐步加模块，
  每轮同时维护全项目进度；局部质量问题不能导致无限loss扫描或忘记多帧/SP/速度与论文证据。
- v12 detail_20261102_01四组各1000步已完成，本地重算与suite比较一致。
  control/loss/skip/combined双帧AbsRel=.073509/.072832/.073977/.073568，
  边缘AbsRel=.169798/.169758/.170454/.169620。主要增益来自继续训练，新增方案未通过该轮10%边缘目标。
  详见[结果](doc/RESULT_DETAIL_V12.md)。原生细节仍软；旁路有梯度不等于有效贡献。
- 下一稳定父权重选v12 control final1000，SHA a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc。
  v13现已实现末端/分层融合同预算对照，入口train_recovery_suite.sh；尚未提交集群。
  原生双帧、data seed3409、各64→1000步、432128新增参数；base loss保持，schema升级v11。
  六固定预览记录S2/S3幅度与同权重skip-off深度/边缘/point，单/双帧全48窗口集中保存。
  自动独立同步推理测量和分模块剖析（与主计时分开）；全部rank双写/launcher退出确认后才切下一组。
  finite质量退化记为研究结果，不阻断另一臂；设备/非有限/数据/保存/恢复错误仍阻断。
  不自动选胜者或升多帧。详细状态、命令与结果路径见[协议](doc/EXPERIMENT_RECOVERY_V13.md)。
  本地v13定向19项、测量入口/launcher21项已通过；全仓回归483项/311子测试通过，
  唯一新增报告断言问题修正后已定向复测（详情见协议）。编译/lint/shell/diff检查通过。
- 参考repo自身仍有过平滑记录；这次CPU原函数探针发现边缘loss维度与mask污染问题。
  我们未使用该函数，同例detail loss=0；新增独立不变量回归避免未来迁移引入，未改变训练loss语义。
  [经验清单](doc/REFERENCE_DETAIL_LESSONS.md)区分已证据、条件风险与待测设计。
- 共视4/8/16窗口和SP等价性可独立准备，但原生ScanNet++当前快照仍只有帧对，正式扩帧须新审计。
  全局token预算/完整多帧几何/真实推理时延保持总目标；encoder-token三臂、Ω/DA3同协议及表面/泛化比较仍欠证据。
- 在v13实现之前的一轮仅增加监督不变量测试，未改变当时训练源码/配置；这是历史检查，不是后续v13改动概述。
- 本地5项新不变量用例与8项原v12模型/初始化/分帧用例合计13项通过，基础lint/格式/diff检查通过。
  这是上一轮mask回归验证；不将其作为v13结构或真实910B验证。v13实现/验收记录以上方最新状态为准。

## Detail quality attribution v12, 2026-11-02

- v10四组与ScanNet++适应证明整体几何提升；同分辨率的多帧边缘收益仅约1%。
  ScanNet++1000步AbsRel .084589、相对旋转 .705896°，但后500步边缘AbsRel仅下降1%。
- 用户授权先边缘细化再高分辨率4/8/16帧。main新增control/loss/skip/combined四组，
  各从ScanNet++final1000全权重独立初始化、同输入/验证SHA、各新增1000步，见
  [v12协议](doc/EXPERIMENT_DETAIL_V12.md)。不同帧数不会自动启动；原reader仅支持审计帧对。
- 新监督用GT有效边界平衡深度与四尺度梯度；新局部S2/S3旁路432,128参数，零残差初始化，
  不增加532个全局patch或17个prefix。原参数strict，明确新键白名单；全组新training-v10契约。
- train_detail_suite.sh自动四组64→1000/全rank双写；同帧GT/深度/点云报告与跨组比较自动保存。
  新参数和raw损失监测、共同起点/数据/预算比较及旧行为兼容均纳入测试。
  尚未提交此轮集群训练，不能把CPU检查当作910B容量/速度或边缘增益结果。
- 本地验证：全仓464 tests/333 subtests通过；收尾权重继承/RNG/恢复等变更另通过
  28 tests/14 subtests、报告CLI本地双写7 tests。真实Apple/Ω基座CPU双帧前向逐值验证
  零残差深度/位姿/confidence一致，旁路梯度有限非零。21个变更Python编译、23个shell
  语法、4个配置解析及lint/diff检查通过；证据位于D:/workspace/FVTR-Omega-assets/validation/detail-v12-20261102。

## ScanNet++ v2替代本轮MVS，2026-10-30

- 用户后续日志确认MVS新代码也失败：0012/0097–0099的有效比例约8.973%/6.833%/6.398%，0030/0059–0060约9.640%/9.185%，并非仅旧代码或局部NaN问题。用户不接受这些低覆盖数据，明确换成ScanNet++。不降低MVS/新数据的10%原生覆盖阈值，不继续启动MVS。
- ScanNet++源为个人OBS的dataset/wai_dataset/scannetppv2，固定956索引场景；额外50目录缺rendered GT，不纳入。当前已有3场景12帧抽样证据，不能称完整全库验收。新实验在集群逐场景分片读取候选RGB/匿名mask/rendered_depth和相机，质量排除有记录，IO/解码/坐标错误阻断。
- main新增独立reader/输入协议/启动入口，原生1752×1168补边至1792×1216、双帧、SP1，保持HR2同模型和完整final6000初始化，重置优化器；64步检查后自动精确续至1000。默认CAMPAIGN_ID=scannetpp_20261030_01，入口scripts/cluster/train_scannetpp_v11.sh；详见doc/EXPERIMENT_SCANNETPP_V11.md。
- 共享intrinsics展开，OpenCV c2w不重复翻轴；GT只用mesh渲染深度及匿名有效区，不用completed/teacher depth。原ID与source ordinal保留，原间隔1–8且双向归一化共视>=.25的审计对用于训练，不在失败时换样本。内部固定860/96场景划分，最少保留80%场景；从合格验证中固定12场景×4对，嵌套1v/2v评估。不是官方测试集或上游未见域结论。
- 较大场景记录按需加载并SHA固定，小全局manifest用于采样，避免每个rank复制全库相机/载荷记录。输入快照/失败广播共用dataset_preparation，MVS公开入口保持兼容。准备与等待仍全节点全卡计算保活，正式模型启动前释放。
- 保存step0/64/250/500/750/1000固定GT/预测/误差、NPZ和共同参考点云；ScanNet报告正确标注rendered mesh GT，记录原生/网络尺寸和双帧/单帧指标。完整checkpoint和结果继续双写。本轮尚未提交集群训练，真实可用规模、OBS和910B容量待该作业验收。
- 放弃的MVS临时诊断草稿已移至D:/workspace/FVTR-Omega-assets/validation/paused-mvs-diagnostic-20261030，未放入本次代码。历史MVS协议与日志保留。
- 本地全仓回归441 tests、311 subtests通过（430秒）；新增准备/reader及MVS准备联合43 tests、8 subtests通过，含动态bundle缺项拒绝。18个Python文件编译、基础lint/格式和shell语法、diff检查通过；报告内嵌PNG/JS静态检查通过。以上不替代真实OBS/NPU或浏览器交互验收。

## MVS审计有效性修复，2026-10-30

- 用户集群node0完成38/40场景，0012/0097和0030/0059触发旧`not finite.all() or valid_fraction<0.1`，准备失败、尚未训练，保活正常释放。旧错误缺少像素统计，不能断言两帧的具体失败分支。本机两帧OBS GET返回502，没有真实像素核验结果。
- 修复准备/验收与在线reader不一致：统一finite且positive有效区，局部NaN/±Inf/非正置无效，不要求100%finite；每帧至少10%有效仍强制，缺失/解码/几何/相机错误继续阻断，不排除任何场景。保存total/valid/nan/positive_inf/negative_inf/finite_nonpositive计数；低有效收集同场景全部帧并保存完整节点诊断。
- builder_version=2明确新准备策略。仅精确旧recipe、metadata/载荷SHA及完整成功全finite回执可迁移，统计从旧有效比例与像素总数核对推导，保留迁移来源；失败场景重新读取，旧损坏证据仍报错。新campaign/attempt隔离失败交换状态，保留原输入缓存。训练模型/分辨率/划分与有效比例阈值不变。
- 本地相关回归45项测试、24个子测试通过（75秒），包括源EXR不改、无效点屏蔽后几何归一化、低有效帧完整诊断、缓存迁移/拒绝、两节点准备与启动/报告；3个Python文件编译、基础lint、格式和diff检查通过。真实两帧统计与集群重新审计尚未取得，不承诺本次日志中的两帧必然可用。

## MVS-Synth 原生高分辨率实验，2026-10-29

- 用户暂停旧DL3DV的1080P升级后，确认先做MVS-Synth并看可视化。现有MVS副本抽样RGB/GT均1920×1080，120索引场景；全库真实审计在集群准备期执行，不能把已有3场景12帧抽查或本地CPU测试称全量验收。
- v11从HR2 final6000严格整模初始化（SHA b441de5c…811e6，包含encoder/upsampler/buffers），保持相同模型与6组优化器、BF16/activation checkpointing/SP1；重置优化器与样本流。1080×1920内容上下pad4至1088×1920，两帧，1000步，warmup50，64步验收后自动精确恢复；不同时加入新attention/Scene Token/SP。
- 准备按节点分片全RGB/EXR/camera实读及载荷SHA检查，固定内部108train/12val（不代表官方zero-shot），1v/2v各48个固定窗口。无效监督/I/O失败明确阻断，场景缓存可恢复，双份输入/输出与全卡CPU计算保活沿用。
- 六个预定全局窗口保存RGB、GT、完整预测、AbsRel误差、NPZ和共同坐标PLY，step0/64/250/500/750/1000可比较；自动生成离线review/report.html，含前后指标与同步旋转点云。GT源metric但本模型评价仍按场景归一化，不声称绝对米制预测或SOTA/速度结论。
- 入口scripts/cluster/train_mvs_synth_v11.sh，详细设置见doc/EXPERIMENT_MVS_V11.md。原暂停容量草稿保存在D:/workspace/FVTR-Omega-assets/validation/paused-target1080-20261029，移除未完成入口以免误启动。本机尚未提交集群作业或产出MVS真实预测结果。
- HR2已完成结果保持：双帧AbsRel .133933、δ1 .851152、相对旋转1.91082°、点L1 .065823；峰值allocated20.41GiB/reserved22.38GiB。不能线性外推1080P容量，真实64步门槛会验证显存和保存恢复。
- 本地全量回归405项测试及293个子测试通过（344秒），包含两节点准备模拟、源身份/精确恢复、启动链与报告内容检查；Python编译、基础lint、shell语法、diff检查通过。EXR内存读取在OpenEXR 3.5验证，最低依赖据此固定。HTML嵌入图像解码和JavaScript语法通过；浏览器策略阻止自动打开本地文件，页面渲染和交互仍未实测。上述不替代910B容量、真实OBS完整性与训练验收。

## v10结果与保活释放修复，2026-10-28

- 本地导出审计确认lr2、lr_multi、hr1均6000步完成。后两组24rank/三节点完成验收与权重双写通过，final=best=6000。lr_multi在16帧同窗口AbsRel .234473→.189254、相对旋转18.6968°→10.4202°（相对lr2），但边缘改善很小；训练图像呈现量是lr2的3.77倍。HR1单帧AbsRel .184649→.137650；其双帧评估平均相机旋转1.6955°→2.5749°，不能当全场景能力改善。HR1相对位姿诊断未开启，可独立评估补测。报告在D:/workspace/FVTR-Omega-assets/validation/upsampling-suite-review-20261028/，尚无本轮独立推理速度/同协议Ω或DA3结论。
- 用户补充平台作业已经停止，worker-1在全节点6000步验收之后报NPU worker释放非零；HR2只见node0/2准备日志，无可验证训练断点。已完成模型结果保持有效，但suite未完成。完成exchange在保活释放前，所以其他节点可先进入HR2准备。
- 修复统一CPU任务退出：外层/holder/worker逐层协作stop文件、worker共享120秒与外层180秒预算，正常退出不用进程组TERM；超时才有限TERM/KILL且始终算失败。逐卡退出码、PID、最后状态及强制动作保存release报告；必须进程退出0与released回执PID一致，不能忽略错误后加载模型。保留原CPU失败并继续清理全部进程。旧15/20秒预算和重复TERM是可确认的设计风险，因缺少逐卡日志不能确定本次底层原因；本地测试不代表CANN/NPU退出实测。
- 只改IO/保活编排、测试和文档，科学训练契约不变；所有节点仍须更新同一源码。后续用新SUITE_ID=upsampling_20261028_hr2_01，仅从hr2/pilot/resume0开始，复用共同输入与固定v8初始化，不重跑前三组。见doc/CPU_JOBS.md。
- 本地27项保活生命周期测试及10项启动器/挂载发布回归通过，另有22项subtest；六个变更Python文件基础lint、格式和编译，四个相关shell语法及diff检查通过。当前54个科学源码文件逐字节（统一换行）与本地HEAD一致；不等同于已验证与旧集群源码快照一致。未运行真实NPU/CANN释放验证。

## Learned decoder and resolution experiments, 2026-10-23

- 用户要求低分辨率和高分辨率两条线都使用相同可学习上采样网络，完整训练DPT深度头；多帧最多16。新增main上v10四组：256×448的固定2帧/2、4、8、16混训，以及512×896的1帧/2帧。配置同模型、同基座、同v8 best5750初始化（SHA 70665649…e889355）、同优化器/损失，各自6000步，sample_offset=0，不互相串接训练结果。
- 参考Spatial4R的feature-before-depth PixelShuffle位置，新模块用depthwise/pointwise可分离卷积学习×4恢复，再接Ω原depth projection/PixelShuffle得到全分辨率深度。新增1,123,584参数，初始化为特征复制+零残差；初始输出不等价旧深度后插值。原参数名/形状不变、基座严格加载后才注册新模块；v8阶段初始化准确恢复旧训练模块，新模块保留共同种子初始状态。不是旧run断点resume。全DPT深度路径继续训练，未监督confidence冻结；无S2/S3 Memory、Scene Token、SP或attention改序。
- 输入recipe v3在集群按节点分片逐帧核查源图/深度头部、相机与主点裁剪；生成四组共用HR合格清单、原source证据和7份固定窗口。旧清单5718/648按已有尺寸至少排除37/6，5681/642仅是候选上限；本机未执行实际OBS全量新审计。512×896和256×448同裁剪视场、禁止源图放大。保留每个排除理由，IO故障不假装排除。数据在线读，CPU准备覆盖每卡计算保活；首次数百万小对象请求可能耗时数小时，完成场景缓存及ready可复用。
- evaluation protocol2/new training-v8契约允许1/2/4/8/16帧。单帧不计算相对位姿，额外单帧自动关闭；新梯度/边缘指标排除无效mask边缘，保存有效数量与null语义。固定窗口、共同裁剪身份进入测量协议。64/1000/最终门槛按实际配置检查，旧v7默认协议保留；新科学源码不能与旧v9断点混用。
- 入口：train_upsampling_suite.sh自动lr2→lr_multi→hr1→hr2，每组64/1000/6000并等待全rank双写完成。measure_upsampling_v10.sh独立测对应final；compare_upsampling.py输出质量—时延报告。同分辨率比较严格核对协议，跨分辨率不生成同输入加速倍率。DI与真实推理计时继续区分。完整启动、保存与判断见doc/EXPERIMENT_UPSAMPLING_V10.md。
- 输入准备增加逐场景双份校验回执 `preparation-cache/<recipe SHA>/{metadata,windows}/<identity SHA>.json`，最终ready前也可跨作业/本地缓存/节点数恢复；单份有效缓存修复损坏镜像，两个合法冲突内容拒绝继续。各节点在保活内确认双份完整ready/bundle/payload才放行；失败广播到节点状态，准备失败重试用新的共享INPUT_ATTEMPT_ID隔离旧失败标记。
- 本地真实官方FastViT/Ω严格加载和完整CPU前向通过：LR双帧、HR单帧/双帧尺寸与有限性正确。该检查用合成RGB，未加载本地没有的v8阶段资产；阶段初始化兼容由回归用例覆盖，实际stage SHA仍在集群准备时验证。没有新收敛/910B速度或真实OBS验收结果，尚未提交这轮集群训练。旧发布故障的MoX新鲜读取与启动探测保留。
- 最终本地全回归342项、250项subtest通过（262.47秒）；137个Python编译、19个shell语法、24个配置解析、32个变更Python基础lint及31个非vendor格式检查通过。覆盖新模块前反向/旧权重初始化、低高分辨率与单多帧协议、精确恢复、输入缓存/双写/失败传播、启动器门槛和独立测量。证据在D:/workspace/FVTR-Omega-assets/validation/upsampling-v10-20261023/，不代替真实NPU/HCCL/MoXing验证。

## Mutable publication metadata, 2026-10-22

- 新作业 `dl3dv_joint_v9_accel_20261022_01` 的rank1/3/7明确报个人OBS `publication_status.json` 的 `receipt_readback` 字节不一致。正常路径的Publisher锁、全局rank子目录和launcher隔离未发现多写者；旧MoX读取缓存是最吻合的机制，但尚未拿到真实expected/observed正文，不能声称已排除外部重复作业或存储异常，也不能由末尾堆栈证明checkpoint已双份保存。
- 新增隔离的可变元数据读取：每次MoX控制读取启动不带MemArts的一次性CPU进程，检查实际安装模块开关、限定大小和120秒超时；不改训练数据缓存，不猜公开接口，不把未知版本静默降级为普通缓存读取。回执上传改固定快照并输出SHA/长度差异；最新断点、晋级、完成检查及输入ready共用此读取路径。保留两目标独立尝试、全量checkpoint SHA、关闭总期限和失败禁止晋级/retention。
- `train_baseline.sh` 在每节点的依赖准备后、torchrun前经每卡保活运行真实双目标覆盖探测；报告位于本地run的 `launcher/nodeN/control-preflight/publication_preflight.json`，探针位于输出launcher子目录的唯一 `.publication-preflight/<uuid>/probe.json`。此修复不改科学源码/训练契约，可在确认保存步数后保留原SUITE_ID显式resume，不重置为fresh启动。本机尚未运行真实MoXing/910B复验。
- 验证：128项CPU回归及148项subtest通过；最后修正回执从本次内存直接写私有快照，补充并复跑16项发布/真实Bash路由测试及8项subtest通过。覆盖旧缓存、同长/异长覆盖、实际腐败、权限/404、未知运行时、子进程超时和崩溃、双写独立失败、禁止删除/晋级、断点恢复及suite。125个Python编译、16个shell语法、13个YAML解析、15个变更Python基础lint/格式及diff通过；科学源码SHA仍为 `bababa9d28501b7eef7acd1aed25a5dd6560ab006a007a6fd3f6df4458f24846`。证据在 `D:/workspace/FVTR-Omega-assets/validation/publication-fresh-read-20261022/`，没有集群成功复跑结论。

## Next acceleration experiment, 2026-10-22

- 用户决定先不继续旧发布故障取证，准备下一轮实验。新启动单 `doc/EXPERIMENT_ACCEL_20261022.md` 固定 `SUITE_ID=accel_20261022_01`：v8 best5750热启动joint，然后自动FastViT28/DINO池化28/DINO原密度448三个fresh控制；仍用旧DL3DV、256×448、2/4/8/16帧、原损失、3×8卡，64/1000/6000验收与完整恢复不绕过。没有新增HR/Scene Token/SP/数据或修改科学训练契约。
- 用户补充的旧诊断日志明确 `accel_20261019_01` 使用841f88e，联合训练出现step64指标和rank2 paused64；平台latest仍step0、无final、三节点exit1，三个后续控制目录未列出。旧Publisher先上传synced回执再回读，最终回执错误只留本地，因此远端synced不足以证明最终成功；具体底层原因与step64断点现存性仍未确认。不再以此阻塞新实验，也不宣称旧64步可恢复或联合训练已收敛。
- 未完成的诊断扩展草稿保存在D盘 `validation/acceleration-round2-20261022/deferred-diagnostic.patch`，未加入main。本次复用现有训练入口及已提交的发布错误明细/有界重试；本机尚未启动集群作业。
- 本轮准备验证：65项测试、90项subtest通过，涵盖suite/阶段路由、完整状态与完成检查、发布故障、联合训练策略和token控制；76个src/scripts Python编译、16个shell语法、13个YAML解析及初始化/控制条件检查通过。D盘两份官方基座共约4.83GB重新完整SHA校验通过，未新增下载。报告在 `D:/workspace/FVTR-Omega-assets/validation/acceleration-round2-20261022/`；未代替集群NPU、OBS及磁盘/共享内存实测。

## Read-only publication diagnosis, 2026-10-20

- 用户补充的404来自OBS元数据查询，不是本地训练目录找不到。核对Publisher：`publication_health.json`仅本地写入并明确排除上传；之前诊断误查远端健康文件，现移除。采集先缓存非递归目录清单，仅GET已列出的产物；缺项记录not_listed，LIST失败保留真实错误并回退读取。诊断Storage单次尝试避免缺项重复刷屏，不改训练Storage/Publisher。`rank_status.json`远端缺项仍需结合实际回执/目录判断，不能据此认定checkpoint、数据或训练本身失败。
- 本次修正验证：23项采集/launcher/发布故障回归通过；119个Python编译、16个shell语法、19个配置解析、3个变更Python格式/基础lint及diff检查通过。日志`D:/workspace/FVTR-Omega-assets/validation/diagnostic-404-20261020/`。未从本机读取到实际OBS回执或提交集群作业，原发布失败原因仍未确认。
- 验证：13项只读采集/错误上下文/大小上限/launcher监督测试通过；119个Python编译、16个shell语法、19个配置解析、4个变更Python格式/基础lint及diff检查通过。日志`D:/workspace/FVTR-Omega-assets/validation/publication-review-20261020/tests.log`。未从本机提交集群诊断或读取到实际作业回执。
- 用户补充日志显示实验bundle本地首次缺失后已经staging/SHA与scene-input验证成功；这不是当前退出原因。launcher和多个rank均反复发布失败，优先查共有双写输出链路；仅泛化计数不能区分挂载目录、个人OBS、权限/连接、覆盖写或回执读回。
- 用户提供实际平台输出根：`obs://yw-ads-model-training-gy1/model-dev/pixelgeek/video-gen-ar/2026/10/19/7e607430219341a18faf9d0f969c7f13/output/fvtr_omega`。本机10月20日实际尝试LIST，内网79地址直连502，204直连超时；沿当前Windows系统代理访问内网两地址也504。公开区域地址直连超时，经系统代理可连接但已有内网AK返回InvalidAccessKeyId，不能将内网账户当公开OBS凭据。没有读取到该作业日志；不把本机网络/认证现象当作集群根因。
- 增加只读`diagnose_publication.sh`/`diagnose_publication.py`与`io/run_diagnostics.py`，可由集群从上述旧输出读取四组候选的状态/指针/回执/launcher错误上下文，打印到平台日志并在本地诊断目录写JSON。无需交互式进入节点找文件，无模型或checkpoint载荷读取、无训练或远端发布；allocated NPU仍由统一CPU监督器保持每卡计算。训练、采样、科学恢复契约及旧SUITE_ID保持原样，具体失败member和已保存步数仍待实际回执确认。

## Final-publication failure, 2026-10-19

- 验证：38项发布故障、断点恢复及全节点完成检查通过；115个Python编译、15个shell语法、19个配置解析、2个变更Python格式/基础lint及diff检查通过。日志`D:/workspace/FVTR-Omega-assets/validation/publication-failure-20261019/tests.log`。远端失败回执尚未读到，不能把故障注入通过当实际根因已经查清。
- 用户运行`SUITE_ID=accel_20261019_01 NNODES=3 NPROC_PER_NODE=8`，报告rank2在trainer finally的Publisher.close最终发布失败，异常只有“1 destination operations”。默认首组run为`dl3dv_joint_v9_accel_20261019_01`，实际失败member及步数待回执确认；rank2只发布worker产物，不能由末尾堆栈判定checkpoint损坏、训练正常结束或具体底层根因。已请求node0本地该rank的rank_status/publication_status，尚待读取；本机OBS旧endpoint读回502，备用连接超时，不将本机网络现象当作集群根因。
- Publisher补充具体source/destination/path/operation/error_type到stdout、异常和本地回执；最终I/O发布最多3次退避重试，周期等待与所有重试共享原关闭期限。超时后阻止继续发布/重试/本地断点删除；双目标、SHA及回执回读仍严格验证。仅I/O模块、测试、文档调整，未改trainer/模型/数据科学源码；已有run可在确认真实步数后精确恢复，不改SUITE_ID或覆盖为新训练。本机未重启或提交集群作业。

## Automatic training sequence, 2026-10-19

- 验证：33项CPU/真实Bash路由、阶段恢复、失败阻断、完整发布/节点交换检查通过；随后增加最终质量非有限值阻断，15项完成检查复跑通过。114个Python编译、15个shell语法、19个配置解析、6个变更Python格式/基础lint通过。日志在`D:/workspace/FVTR-Omega-assets/validation/automatic-suite-20261019/`。没有新增910B/HCCL或在线OBS验收结果。
- 用户希望直接启动并自动运行三组对照，不再正常等待人工停步。增加`AUTO_CONTINUE=1`自动依次执行同一模型64/1000/6000，保留原检查/完整恢复和失败退出；默认单组入口仍人工分阶段。
- 新`train_acceleration_suite.sh`以唯一SUITE_ID派生每组run/campaign/local目录，默认v9热启动→FastViT28 fresh→DINO池化28 fresh→DINO448 fresh，每组6000步并使用全部节点。模型切换前完成双输出、全部rank、source/contract及节点launcher退出验证和节点交换；不将pilot的final.json误当完成。中断只通过显式起始模型/阶段恢复，后续模型仍fresh。
- 初始化仍复用本地/OBS的FastViT和Ω官方权重，DINO直接从Ω取encoder；v9另继承已发布v8 best5750。没有新增HF依赖，三组微调后的checkpoint需本轮训练产生。固定旧DL3DV，不加数据或架构。四组保留本地/远端产物会累计占用空间；资源预检与64/1000检查失败均阻止继续。独立推理计时仍使用measure入口，不由训练DI代替。本机未提交集群作业或登录节点确认当前缓存。

## Reconstruction acceleration baseline, 2026-10-19

- 验证：完整CPU回归215项通过；随后针对最终测量写盘、非rank0残留与清理，以及评估setup/report失败传播的36项专项再次通过（包含5项新增故障检查）。110个Python编译、14个shell语法、19个配置解析、20个变更Python格式/基础lint及diff检查通过。日志位于`D:/workspace/FVTR-Omega-assets/validation/acceleration-baseline-20261019/`。完整官方Ω权重的CPU FP32双帧64×128检查中，原生DINO控制与OmegaReference的depth/confidence/pose/K/T逐项最大差为0；不代替910B大分辨率或训练收敛验证。
- 用户确认研究目标是重建加速：尽可能保持或超过Ω/DA3等强模型的重建质量，压缩16倍或更多patch tokens并获得实测推理收益。当前固定旧DL3DV 5718训练/648验证，不增加数据、reader或数据混合；后续模块必须由精度/速度瓶颈决定。
- 联合微调、归因对照、质量/速度测量属于main主线；`feature/longrun-v9`是本轮集成工作树来源，不再作为使用这些能力的长期分支要求。旧HR/Scene Token/FVTR/SP/cache原型继续独立，未整体合入或启用。下方旧分支安排保留为当时记录，以本节为准。
- 先用`train_joint_v9.sh`从v8 best5750热启动，完整几何链路联合适应；64/1000/6000门槛、样本偏移258000和原数据协议不变。随后用`train_token_control.sh`做DINO原生448/DINO池化28/FastViT28三个fresh-base控制，均sample_offset=0、相同seed/数据/损失/2–16帧/6000步与300warmup，不加载v8初始化。DINO共1,143,810,073 trainable参数，FastViT共963,735,481；不是等参数/等训练耗时对照。
- DINO池化发生在完整encoder之后，前端仍计算448 patch；同时改变后端token/RoPE/解码网格，不能称纯attention裁减。DINO28与FastViT28还包含预训练来源、表示及adapter差异，不能当作完整2×2因果分解。新模型/参数组与本地前反向、恢复/错误同步专项已检查，尚无这轮910B验证结果。
- 新增`measure_reconstruction.sh`/`measure_reconstruction.py`：相同固定2帧/8帧窗口、同设备与精度，RGB驻设备，计时包含完整模型及默认全图共同坐标点生成；不含OBS、解码、H2D、指标计算和发布。每次前后设备同步，独立记录首次前向、预热后P50/P90、原始样本和显存。多rank是SP1独立副本，不把DDP吞吐算作单场景时延。`compare_reconstruction.py`核对测量协议后生成JSON/HTML。
- 训练DI仍为原始encoder patch tokens/s/npu；DINO池化臂按448计DI并另记后端28，不能以DI直接比较推理加速。权重从已授权本地/OBS依赖读取，训练checkpoint先固定pointer与SHA并严格加载model，不恢复optimizer用于推理。
- 本轮未从本机提交NPU作业，未增加数据，未启用HR/Scene Token/SP。下一步与准确命令见`doc/ACCELERATION_BASELINE.md`；已有v8结果不冒充联合微调或新测量结果。
- 数据状态补充取代下方10月13日未完成记录：10月19日回读`D:/workspace/FVTR-Omega-assets/validation/wai-audit-review-20261019/remote-status/completion-verified.json`确认WAI DL3DV内容审计已于10月18日完成，10462场景/3572561声明帧中3394999为内容候选，431场景缺监督；像素映射与reader仍未验收，`training_ready=false`。ScanNet++v2/MVS-Synth仅已有少量静态窗口几何实证，不代表全量训练就绪。用户明确先不增加数据，本轮不接入这些数据。

## Research survey and revised plan, 2026-10-13

- 本轮核对项目结果/原型边界并广泛查阅截至10月13日的基础模型、token/attention/蒸馏/量化、HR/query、流式/SP与数据协议，包括本周VASC/BC-attention/Zebra3D。新增 `doc/RESEARCH_SURVEY_20261013.md`，重写 `doc/LONGRUN_RESEARCH_PLAN.md`；文献数字均为带条件的作者报告，本轮没有新模型实测或权重下载。
- 判断：FastViT替换、HR memory、scene tokens、SP/cache的组合尚不足以构成强方法贡献；CARVE/HD-VGGT、Spark3R/RegimeVGGT、Ω/VGG-T³/LoG-VGGT已有直接先例。主线建议离线8–24视图HR重建，先区分pose损失来自表示、token预算还是优化，再以oracle预算诊断决定是否研究跨视图几何证据选择/相机反馈。该机制是候选假设，不是已验证新颖性或SOTA。
- 训练仍按v9原配置及64/1000/6000步分阶段，不自动晋级。本轮未启用HR/SP/cache、未改恢复契约、未提交集群作业。下一项是Ω同窗口8帧评价/profile及v9 64步NPU验收；同数据控制和真实HR reader并行推进。规划约4–6周是人员投入范围，不是训练耗时/论文成功承诺，不恢复已取消的15天空闲窗口。
- 数据新证据取代下方历史状态：WAI补齐于10月1日全10462处理，10031声明载荷完整，431源缺监督；10月12日一个324帧场景有32帧源深度异常，参考过滤后39帧零有效。另55场景275帧分层诊断不能外推全库坏率，像素对齐仍未验证。独立审计分支 `feature/wai-label-audit` / `0e6265c` 已准备33场景pilot，全量内容审计与WAI训练adapter尚未验收。旧DL3DV继续作为可比基线，ScanNet++为待验收HR候选。
- Ω论文来源包含DL3DV/MVS-Synth及早期ScanNet++，不能把这些数据家族称未见；416-Reproduction仍需其具体配方/名单/权重SHA区分，不将论文全部来源当该checkpoint的完整曝光清单。计划增加强Ω压缩与HR融合对照、GT pose/depth诊断、严格pose/边界/跨视图/表面指标和短视图同设备端到端曲线。
- 本次只有文档变更；CPU/NPU测试能力不因新计划而提升。完整检索笔记放 `D:/workspace/FVTR-Omega-assets/validation/research-survey-20261013/`，模型和大文件没有写入C盘。历史实验结果与训练配置保持不变。

## Joint tuning prepared at a normal staged pace, 2026-10-08

- 用户已取消三节点连续十五天空闲期的安排，要求按正常节奏继续检查。工作在独立 `feature/longrun-v9` / `D:/workspace/FVTR-Omega-longrun`，基于main `bcdb1ec`；没有把旧研究分支整体合入main，没有提交集群作业。默认仅64步pilot；后续显式 `START_STAGE=soak` 到1000步再停，复查后才可 `START_STAGE=train` 完成6000步。NNODES从平台读取、缺省1，NPROC可配；同一run精确恢复仍固定world size。旧60000步/15天草案没有运行，此次统一为6000步/300warmup。
- v9从v8 best/5750（SHA `706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355`）完整继承源partial训练参数/缓冲区，其余参数来自同一Apple/Ω基座。sample_offset=258000；数据仍用已跑通旧DL3DV 5718训练/648验证、256×448、2/4/8/16帧、eligible_by_views、SP1、原depth/camera/gradient/point损失。联合训练encoder/adapter/全24对Ω/camera/depth，共963735481参数；冻结4112个confidence参数及BN运行统计，BN affine继续训练。HR/FVTR改序/scene token/cache/SP不启用。
- 科学目的先检验端到端适应是否缩小位姿差距，不把联合微调本身当论文创新。研究分支目前有混合帧数layout、96memory进入全部Ω层、refinement未读取场景交互memory、路由绕开checkpointing等问题；后续单独修复并做受控消融。详见doc/LONGRUN_RESEARCH_PLAN.md、EXPERIMENT_V9.md。新WAI修复状态仅有9月24日129/10462的历史证据，本次未重新查询OBS，不能宣称已补齐。
- 新v7恢复契约记录科学源码SHA、数据/模型/分组/调度；全源码另外跨rank核对。断点全局固定同一SHA，每节点仅下载一次，后台CPU IO期间全部rank短轮询；历史best/best_pose冷恢复同样轮询，并优先复用latest缓存。Publisher在两份完整SHA及回执核对后才做本地历史保留，远端不删；双写健康失败与DataLoader错误在下一次forward前同步传播。关闭发布有总超时，失败不假报保存成功。所有CPU准备/验收继续每卡真实计算保活，训练前停止释放。
- 64步检查覆盖全部帧数、梯度、实际内存、双写和源码；1000步检查完整恢复及固定2帧/8帧验证，默认再次停止。节点间交换同一checkpoint身份，数据等待/精度恶化/显存门槛失败直接阻止继续；时间预算只报告，不再假定9天或15天。没有启用未经HCCL验证的torchrun自动重启，也不承诺永不故障。
- 9月24日真实本地官方权重CPU FP32双帧前反向通过，1484个trainable tensor均有有限梯度、五组norm非零、132个BN buffer不变；48个QKV bias梯度为零来自官方全零bias mask，不是新断梯度。没有分配完整CPU Adam状态；此检查不是v8精度复现或910B证明。产物均在D:/workspace/FVTR-Omega-assets/validation/longrun-v9/，没有往C盘下载大模型。
- 10月8日两进程CPU/Gloo小模型检查通过（含选模恢复）：连续4步与2+2步恢复的模型/optimizer/scheduler/各rank RNG/sample stream完全一致、每节点1份缓存、4份rank双写回执完成；rank1注入DataLoader异常后两个rank共同明确失败。报告 `gloo/check-20261008-02/report.json`，41.53秒；不覆盖真实NPU、BF16、HCCL和OBS。复查同时保留旧协议错误提示，并处理本机反复出现的Windows dashboard原子替换临时占用，仅对winerror5/32短重试，持续或其他错误仍抛出。
- 最终完整CPU回归147项通过（0 failures/0 errors），95个Python编译、12个shell语法、15个配置解析、22个变更Python基础lint/格式及diff检查通过；日志 `tests-20261008.log`，前两次失败记录独立保留。专项覆盖冷恢复轮询/超时/缓存同SHA回退、双写损坏/保留/关闭期限、启动器每次只走一阶段及pilot显式resume、原有训练协议恢复和Windows临时占用。尚未验证910B16帧联合训练峰值显存、实际优化器分配或平台保活判定；默认64步就是下一项集群验收。

## CPU-job activity fix after platform reclamation, 2026-09-24

- 用户询问补齐是否结束；实读wai_dl3dv_repair_v1：三个节点各43/3487或3488完成，合计129/10462（1.23%），12场景仍checking，没有全局完成回执。最后双写12:59，三个抽查中的复制对象最后更新13:00:02。用户确认平台因利用率低于2%持续两小时而停止，要求以后所有纯CPU集群工作占卡。旧脚本只保留256MiB然后sleep，未满足平台条件。
- 已完成129场景全部fully_checksummed，报告计182530个新复制已校验对象和47986个已有已校验对象（含未完成场景的已处理部分）；对12个处理中场景重新LIST仍缺10792文件。独立读取每节点最近成功场景5种模态，共15个对象SHA与源相同。诊断保存在D:/workspace/FVTR-Omega-assets/validation/wai-repair-review/，没有修改远端数据，也没有启动新作业。
- hold_npu_memory.py改为每逻辑NPU一个进程，默认连续4096×4096 FP16 GEMM，256MiB保留缓冲区加96MiB矩阵及框架开销；同步后记录迭代，全部卡完成计算才ready，每30秒打印npu-smi。真实设备利用率须集群实测，不把占空比或CPU测试当作达到2%的证明。
- run_cpu_job.py监督主CPU命令、保活退出和陈旧心跳，异常停止子任务，结束/父进程退出清理子进程组。补齐与所有训练入口的依赖/实验输入准备已接入；新增cluster/run_cpu_job.sh供后续CPU作业统一使用，并写入AGENTS/CLUSTER协议。实际训练前释放，DI与模型恢复契约不变。通用任务不自动分片/跨节点屏障，补齐沿用既有业务协议。
- 旧目标数据保留，以REPAIR_JOB_ID=wai_dl3dv_20260924_02重跑；已有正确文件重新校验后复用，新日志双写在补齐目录launcher/nodeN/attempt中。当前没有NPU复跑证据；启动命令与限制见doc/CPU_JOBS.md。
- 107项完整CPU回归通过；随后补充进程自然退出与TERM之间的竞态处理，12项保活专项通过（包括该新增用例）。覆盖8卡计算/同步后ready、陈旧/异常心跳、真实CPU子进程随模拟保活退出而停止、Linux进程组清理的模拟检查、双份成功/失败日志。82个Python编译、11个shell语法及变更lint/格式/diff通过。日志在D:/workspace/FVTR-Omega-assets/validation/npu-keepalive/；未验证真实910B算子利用率或两小时平台窗口。

## Completed v8 and WAI repair handoff, 2026-09-24

- v8完整结束：24rank complete/6000、3launcher exit0、27回执synced。25次双帧×2592窗口及13次8帧×1296窗口全部核对身份、覆盖和聚合；step0公共指标逐窗复现v7 step2000，新增loss差值由0.5×point L1解释。双帧最终AbsRel=.199340、旋转2.227°、相对旋转4.394°；8帧AbsRel=.275993→.224970、相对旋转17.012°→11.334°。后期收益变小，位姿未达到Ω水平；8帧原版Ω对照仍缺。详见doc/RESULT_V8.md及D:/workspace/FVTR-Omega-assets/validation/cluster-v8-review/。
- 双帧best/best_pose在5750，SHA706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355；latest/final在6000，SHAf8eadaa27f6029f19a9b2471c5d323e9c4d07b73aa2135ce18892704905cefc0。本次确认对象存在/大小，未下载重哈希。16帧最后1000步数据等待占82.12%，DI176.63tokens/s/npu，不能当推理速度。本轮未修改训练配置、启动新训练或合入HR/SP。
- 新增WAI数据全量元数据存在性检查：12413目录、12244索引场景；非DL3DV完整列出15场景引用文件并实读60帧。ScanNet++ v2索引956、MVS-Synth120适合优先做adapter；仅抽样通过。DL3DV跨1K–11K抽查88场景，46缺首尾RGB，84缺监督载荷、4缺字段。PointOdyssey全量146场景273187帧中22场景35876帧有反射/非正交矩阵，暂不加入训练，不自动修正。
- 用户确认迁移结束需要补齐。新增configs/wai_dl3dv_repair.json及scripts/cluster/repair_wai_dl3dv.sh，固定10462场景索引SHA和原WAI来源；按node分片，先核对源/目标元数据相同，只补缺失/空载荷并完整SHA校验，可校验已有文件，非空冲突不覆盖。双写逐对象/场景/节点/全局报告，全节点完成并双写后退出，所有卡默认占用256MiB直到结束；支持改节点数重试，每次须新共享REPAIR_JOB_ID。数据补齐不改scene_meta、split或当前训练数据源，不生成训练ready。
- 实际OBS只读工具检查4K_c158d4251540275fd2b04310e0753d5a064d4e1099a07d66f114e6b6e751f9b0：源/目标metadata一致、1641声明载荷源端齐全非零而目标全缺。未执行远端复制；后续在集群运行，真实MoXing复制待验证。源RGB476×267、深度640×480；现有DL3DVOnline不能直接接WAI，需要后续adapter/几何验收。见doc/WAI_DATA_REPAIR.md。
- 本地98项完整测试通过，含三节点/空分片/全局汇总、错误传播、换节点数重跑、job ID复用拒绝、空文件和校验失败、原训练回归；80个Python compile、10个shell语法及变更lint/格式/diff检查通过。日志在D:/workspace/FVTR-Omega-assets/validation/wai-repair-smoke/。本机CPU测试不替代NPU/MoXing集群验收。

## v8 short-scene sampling fix, 2026-09-23

- 用户集群在数据集初始化报 `Mixed views would exclude scenes from the pinned catalog`，尚未建立训练断点。核对本地与输入配方相同SHA的真实manifest：5718个训练场景全部支持2/4/8帧，仅 `1K/2e00e376bd0e32e6f10003c5a498d4e05ad3923ad7cbfdf601323ada6bcfe9cb` 有12个可用帧，16帧池为5717场景；648个验证场景全部支持16帧。上一版错误要求所有场景都支持最大帧数。
- v8显式启用 `view_scene_policy: eligible_by_views`：先按原全rank一致的update序列确定2/4/8/16，再从该档的可用场景池均匀抽样。短场景继续参与2/4/8，不填充重复帧、不按rank降帧数、不在加载失败后换场景；不足最小帧数或某档无可用场景仍失败。整体并非所有场景等概率，长场景有额外16帧参与机会。旧配置默认严格策略，原采样行为保留。
- `fvtr-training-v6` 在恢复契约中固定采样版本、每档场景数、有序ID集合SHA及短场景说明，并跨rank校验一致性；各rank保存并双写 `view_sampling.json`，rank0打印摘要。固定双帧/8帧验证去掉训练专用策略，验证窗口、loss、模型、DI吞吐口径、输入配方和权重不变。
- 全部节点更新同一main后，以原 `RUN_NAME=dl3dv_scene_v8 RESUME=0 STOP_AFTER=30 NNODES=3 NPROC_PER_NODE=8` 重跑；此次已到训练入口，已发布ready输入直接复用，无需删除缓存或重新导出/上传权重。30步检查后 `RESUME=1 STOP_AFTER=0`。若另有旧采样契约下已训练的断点，不允许冒充精确续训。
- 90项完整CPU测试通过，包括短场景各档覆盖、不重复帧、不同worker/rank/累积/恢复的样本身份、同场景几何重试、IO错误传播及真实训练循环精确恢复/审计双写。真实固定manifest另通过24rank×30步共720个元数据窗口回放，未实读这些窗口的RGB/depth。76个Python compile、9个shell语法、变更lint/格式与diff检查通过。验证产物在 `D:/workspace/FVTR-Omega-assets/validation/v8-short-scenes/`；未执行NPU/HCCL/MoXing集群复跑。

## v8 preparation publication fix, 2026-09-22

- 用户集群日志确认源v7断点已下载，stage导出181 tensors / 154,875,913 elements成功，bundle SHA为 `a1ff1cd6285d9142320ddc6591e11e124cd7128554613fd5126e43b76f8dff26`。失败在双份发布后的完整回读校验，约620MB stage误走默认128MiB上限的`read_bytes`，两目标均报`Object exceeds read limit`，尚未进入训练。
- 新增`Storage.checksum`：本地、MoXing File、OBS SDK流按8MiB块计算完整SHA和实际字节数，异常关闭并从字节0重试；`read_bytes`上限保留。`publish_snapshot`和`package_experiment`统一使用此接口，保留双目标独立尝试、坏副本修复、ready最后发布。数据、权重、bundle和训练契约均未变。
- 重跑保持原`RUN_NAME=dl3dv_scene_v8 RESUME=0 NNODES=3`，保留`.building`目录；缓存存在时复用manifest、逐场景8帧检查和stage导出，已上传文件哈希正确则不重传。所有节点显式使用同一个新的`EXPERIMENT_STATUS_URL`，见`doc/EXPERIMENT_V8.md`的publish-retry-20260922命令，避免相同MASTER_ADDR下旧failed标记导致重跑连锁失败。输入尚未成功发布前不要改节点数，否则prepared_by_nodes改变会触发现有bundle不可变检查；发布成功后正常支持跨节点数复用输入。没有删除缓存或远端对象。
- 86项完整CPU测试通过，新增覆盖超过128MiB后的尾部损坏、MoXing/SDK流关闭与重试归零、旧读取上限、双份失败后复用上传对象、损坏副本修复和独立打包CLI。D盘已有250,309,712字节FastViTHD权重用新接口核对SHA通过，Python tracemalloc峰值约16MiB；未下载新模型。75个Python compile、9个shell语法、变更基础lint/格式和diff检查通过。验证产物在`D:/workspace/FVTR-Omega-assets/validation/v8-publication/`，未执行集群MoXing/NPU复跑。

## v8 scene training handoff, 2026-09-21

- 用户要求先普通分辨率场景训练，再做高分辨率。已准备 `train_scene_v8.sh`、配置及独立输入配方：256×448、全部5718训练场景、2/4/8/16帧窗口，SP=1；冻结范围与v7相同154,845,193参数。前四步依次覆盖四个帧数，之后按update+seed确定性选择；所有rank/累积微批同步，worker数和精确恢复不改变采样。这里不是一次处理整段数百帧，也不是全参数解冻。
- 核对Ω官方：论文1–24随机视图；当前416-Reproduction先2–16再2–32。v8用离散2/4/8/16和固定每卡1场景，便于先验证910B；不能称作完整官方训练配方复现。来源和完整设置见 `doc/EXPERIMENT_V8.md`。
- 从v7 best/step2000、SHA `e89410a189ca7ea0cf310ff10e703130726bc26744b5328f26743d924e4cdde3` 初始化，必须继承所有已微调Ω模块，不能只提adapter。新stage导出包括模块参数与持久attention bias masks，约.62GB；节点0在集群从5.10GB完整源断点导出。其余冻结参数来自同两份v1模型依赖，optimizer/scheduler/RNG重置，sample_offset=120000。新协议 `fvtr-training-v5` 保留旧v1–v4路径和恢复。
- 深度/相机/梯度旧权重1/1/.1，增加.5权重的共同参考坐标3D点L1；预测depth/K/w2c共同反投影，GT首帧坐标、全窗口尺度，梯度到深度/位姿/内参。记录scene_point_l1/l2；单位不是米，未加显式匹配或重投影约束。6000步、300warmup、LR组沿用v7。保留旧2592双帧窗口每250步及原选模规则，新增1296固定8帧窗口每500步，均在step0评估。
- 输入builder2复用固定旧manifest/双帧windows，各节点分片检查新的8帧窗口；仅不足有效几何可在发布前有限同场景修复且保存拒绝记录，不能丢场景或吞IO错误。节点0汇总、双写、ready发布；完整输入可跨节点数复用且绕过旧准备plan。训练自身精确resume仍固定world size。继续所有卡准备期显存占用、训练前释放，无需本地上传或HF新增下载。
- JSONL/TB/dashboard增加val_8v、实际帧数和点误差；DI使用实际patch token计数56/112/224/448每卡每步。每rank双帧/8帧评估分目录，预览NPZ保留全部视图，输出GT-valid/stride8彩色预测/目标PLY；不做ICP或mesh。默认结果 `fvtr_omega/runs/dl3dv_scene_v8/`，输入 `fvtr_omega/dependencies/experiments/dl3dv_scene_v8/`，另有当前OUTPUT_URL副本。
- 本地78项完整测试通过，包括真实训练循环精确恢复、三节点准备/两节点复用、旧plan复用、参数/缓冲区覆盖和点损失梯度；一次Windows dashboard文件替换失败在完整复跑中未复现，未为此更改训练逻辑。真实本地两份预训练权重CPU FP32通过2/4/8/16帧前向和双帧反向/AdamW更新，四组梯度有限非零；合成RGB+随机adapter，只证明接口，未下载v7全checkpoint做数值复现。74个Python文件compile、9个shell语法、17个变更Python基础lint/格式与diff检查通过。日志 `D:/workspace/FVTR-Omega-assets/validation/v8-scene/`。未启动集群实验；所有节点更新同一main后先30步，检查step0复现v7、8帧覆盖、16帧显存与双写，再同一run RESUME=1续至6000步。研究分支未合并。

## v7 completed review, 2026-09-20

- v7 `dl3dv_partial_omega_v7` 已完成真实3×8 910B/BF16、2000步：三个节点源码703331f，24 rank complete、3 launcher exit0、27发布回执synced。2000训练step无重复/遗漏；9次固定验证均覆盖相同2592窗口，step0与v6 step3000所有旧逐窗口指标完全一致。四个可训练组梯度有限且非零，实际trainability数量/指纹跨rank一致。
- 最终/最佳step2000：AbsRel=0.203679（v6 .206217，降1.23%）、δ1=.724902；旋转2.344052°（v6 2.546807°）、归一化平移L1=.019772（v6 .020474）。原版Ω同协议旋转.189074°、平移.006606；深度接近Ω，位姿仍差约12.4倍/3倍，未达到旋转<1°、平移<.012目标。
- 相对首帧旋转4.866192°→4.640885°，仅降4.63%；首帧.242732°→.054809°，非首帧4.851206°→4.641592°，瓶颈仍在跨帧位姿。1500→2000的AbsRel仅降.15%、相对旋转降.36%；最后250步相对旋转改善.016%。判断为当前退火配方下的平台，不能证明模型已充分优化，也没有典型验证持续恶化的过拟合曲线。
- 名单未匹配76场景AbsRel仍为.377349，Ω为.305063；不能当作未见场景/SOTA证明。热身后99.89%step触发norm=1裁剪、末期aggregator LR约5e-7；有5个训练AbsRel>10极值，loss/梯度有限，原因本轮未逐样本重验。不要只看训练AbsRel均值；图明确使用滑动中位数，验证保留完整集合。
- best/best_depth/best_pose/latest/final都指向 `checkpoints/step_00002000_11dbac17b933.pt`，5,098,936,598字节；本次只验证远端对象存在/大小，未下载重新哈希。独立读取个人OBS；双写成功依据集群回执。热身后中位step .443s、加权DI=111.13tokens/s/npu、峰值约7GiB，属于训练吞吐，非推理速度。
- 复盘、原始指标、逐窗口校验与曲线在 `D:/workspace/FVTR-Omega-assets/validation/cluster-v7-review/REVIEW.md`。保留step2000基线；下一轮先诊断位姿损失/组更新量和有限解冻消融，不直接按原低LR延长，也不同时叠加高分辨率/SP。本次没有改训练配置或启动新实验。

## v7 implementation handoff, 2026-09-20

- 用户确认开始有限解冻。新增 `train_partial_omega_v7.sh`、主实验/Camera-only 消融配置和独立输入配方。主实验解冻 aggregator 最后4对（20–23）、Camera Head 最后1个 trunk（3）及 camera_branch/token_norm/trunk_norm，连同 adapter 共154,845,193参数；消融不解冻 aggregator，共54,056,969。FastViTHD、Dense Head、prefix tokens 和其余 Ω 冻结。低分辨率双帧256×448、28tokens/view、SP=1、不启用HR memory，损失公式不变。
- 初始化严格固定 v6 best/step3000，源SHA `0bf3d347651f379a20af244828d5ace5999e59b11ff18415061403a10ab2f5ca`；集群node0下载并导出adapter，原模型依赖v1不变。复用已发布v5 manifest/windows的固定SHA，跳过二次全量审计；新小包双写 `dependencies/experiments/dl3dv_partial_omega_v7/` 与当前作业 inputs。无需本地上传。
- 四组LR为2e-5/5e-6/5e-6/1e-5，2000步、100warmup、每250验证/保存，step0先验证。默认3×8，每卡1场景；训练样本从72000接续v6，优化器/调度器重新开始。`fvtr-training-v4` 固定组参数、采样偏移、位姿诊断版本、验证分组及选模规则；实际trainability指纹与恢复断点逐项检查。旧v1–v3配置与恢复保留。
- 添加camera旋转/平移/FoV分项、首帧/非首帧误差、相对首帧旋转与归一化平移、组LR/裁剪前梯度；固定572/76场景的listed/not_listed分组，不改验证窗口。JSONL/TB/dashboard/逐窗口评估全部记录，预览NPZ保存GT外参/内参。`best_depth`和旧`best`按AbsRel；`best_pose`按相对旋转、需AbsRel≤.2165，所有别名在完整断点之后发布。DI沿用56tokens/update/npu计数。
- 本地72项完整测试通过；覆盖真实参数结构的组数量/模式、pose约定与损失/梯度不变、分组完整状态精确恢复、数据偏移、深度选模门槛、新别名发布失败、三节点复用输入和两节点再读。两份真实预训练权重CPU FP32、双帧256×448完成前向/反向/AdamW更新，四组梯度有限且非零，全部冻结参数SHA逐字节不变；该检查用固定随机adapter/合成图像，仅证明梯度路径，不是v6精度复现。日志均在 D:/workspace/FVTR-Omega-assets/validation/v7-partial-smoke/。Python compile、8个shell语法、变更文件基础lint与diff检查通过。
- 冷启动resume同步恢复断点时选中的best-depth/pose文件及别名，按完整状态固定身份、双读校验后重新双写，避免新任务只拿latest丢失历史best。分组元数据使用显式LF与固定SHA，避免Windows/Linux Git换行变化导致校验失败。
- 本机未提交集群作业。下一步所有节点更新同一main，按 `doc/EXPERIMENT_V7.md` 先 `STOP_AFTER=30 RESUME=0`，核对step0与v6一致、组梯度/保存/双写，再原run用 `STOP_AFTER=0 RESUME=1` 接续2000步。节点数可用于新run，精确恢复不可改world size。Camera-only消融入口已准备，尚未启动。研究分支保持独立未合并。

## Current handoff, 2026-09-20

- 原版 Ω 对照 `dl3dv_omega_reference_v6` 已完成真实 3×8 910B/BF16 评估：24 rank complete、3 launcher exit0、27发布回执synced，三个节点代码均为c97b192。实际协议、窗口身份、mask覆盖率均与v6一致，2592窗口无重复/遗漏。
- Ω vs v6 step3000：AbsRel 0.203984 vs 0.206217（v6高1.095%），δ1 60.82% vs 71.92%；旋转0.189074° vs 2.546807°，归一化平移L1 0.006606 vs 0.020474。Ω在2588/2592窗口旋转更准，位姿差距不是少数异常值造成。不能以更低总loss或更高平均δ1宣称整体重建超过Ω。
- 官方名单匹配572场景：Ω/v6 AbsRel=0.190554/0.183070；未匹配76场景：0.305063/0.380432（v6高24.71%）。未匹配不等于确认未见，难度/标注质量未控制。24个已保存预览（6场景）重新读取GT后，Ω/v6相对旋转0.1997°/4.5141°，FoV L1 0.082788/0.021669；该子集表明更低camera_loss由FoV改善掩盖位姿退化，不能只归因于首帧漂移。全量相对位姿/FoV分项尚未记录。
- Ω评估129.53秒含I/O、首次编译、指标/预览，不能与v6热身后的评估时长相除当推理加速。下一步建议先补位姿分项/相对位姿、再做低分辨率SP=1的有限解冻消融；本次没有改训练代码/数据或启动新实验。复盘与逐窗口/场景统计在 D:/workspace/FVTR-Omega-assets/validation/omega-reference-v6-review/REVIEW.md。

## Current handoff, 2026-09-18

- v6 已实际完成 3 节点 × 8 NPU、3000 步：24 rank complete、3 launcher exit 0、27 份发布回执 synced。7 次验证均覆盖同一 648 场景/2592 窗口，step 0 → 3000 的 AbsRel 0.304493 → 0.206217、δ1 0.549313 → 0.719203；best/latest/final 均为 step3000。这里 step0 是 v4 adapter 在扩大后验证集的起点，不是原版 Ω。仅训练 adapter；高分辨率和 SP 未启用。72,000 训练窗口中23个一次重试成功。6个训练AbsRel尖峰与极端深度动态范围/近零归一化深度窗口吻合，loss/梯度有限；未改掩码或剔除窗口，因果仍需逐样本预测确认。完整复盘在 D:/workspace/FVTR-Omega-assets/validation/cluster-v6-review/REVIEW.md。
- 用户同意先做原版 Ω 同协议对照。新增 `evaluate_omega_reference_v6.sh` 和固定哈希配置，复用同一输入快照及已有 Ω416-Reproduction 权重，加载模型前校验与 v6 相同的数据/窗口/权重/指标协议；结果双写，节点数可改。13项本地测试通过，实际本地权重和输入契约匹配；本机没有集群提交入口，尚未提交或执行这轮 NPU 评估。启动及解释见 `doc/OMEGA_REFERENCE_V6.md`。
- Ω论文和公开训练名单明确包含DL3DV。用上游 b2c61f6 的7928场景名单匹配本项目：train 4993/5718、val 572/648重叠。剩余725/76只是名单未匹配，不能当作已证明的未见场景；公共名单不是416-Reproduction逐样本曝光记录。当前任务属于DL3DV域内压缩回归，不能据此宣称zero-shot。审计脚本为 `scripts/audit_dl3dv_overlap.py`，详细JSON在本机复盘目录，数据划分未改。

以下为之前阶段记录；其中“v6待复跑”等描述以以上完成状态为准。

- v5 挂载发布修复后已完成 step 0 验证并正常训练8步；rank6取sample198时失败。CPU实读相同OBS窗口复现 frame_00374/00377 有效点 `[2521,550]`，后一帧0.48%低于1%门槛，原始过滤后即稀疏；首/中/尾抽查未覆盖该窗口。读取到的v5 latest/best仍为step0，没有保存这8步。数据处理与NPU mask计数不需要放宽。
- 新增独立v6配置/入口，复用同一v5输入快照和v4 adapter，仅训练启用显式有界同场景重采样，最多16次（含首次）。首候选与v5相同；验证及I/O/其他数据错误仍严格失败；默认v5行为不变。恢复契约v3固定采样策略，不能用v5断点续训。新run为dl3dv_full_adapter_v6，入口 `scripts/cluster/train_full_adapter_v6.sh`，首次RESUME=0。每rank拒绝事件JSONL、全局重采样/拒绝次数、TensorBoard/dashboard均随结果双写，重试读取计入吞吐。新协议说明见 `doc/EXPERIMENT_V6.md`。
- 本次59项完整测试通过，含0/2worker、真实trainer精确续训及策略变更拒绝、默认/验证严格路径、双写与采样指标。真实sample198第二次选中同scene的frame_00148/00155，有效点 `[27076,25631]`，CPU几何归一化通过；未提交新的集群作业，v6实际910B/HCCL训练待复跑。

- 最新集群日志确认 mmap 字符串修复生效，adapter 导出和打包成功；随后第二目标 `$OUTPUT_URL` 挂载内 `ready.json.partial → ready.json` 重命名被拒绝（EPERM），训练尚未开始。现只在本地 scratch 原子生成 ready，再对所有输出目标使用 Storage.copy 并回读核对，保持双目标独立尝试、两份成功才放行及 SHA256 读取校验；没有放宽真实写入权限失败。
- 已从个人 OBS 实读并校验本次集群快照：bundle `3f9ba70906dbd7309630b5d836be1929923d553e35f49ae4857fe1e8204b7833`，6366 场景/2,158,650 帧/2592 窗口，四个输入文件完整；adapter SHA 与既有导出一致。现在原 `RESUME=0` 命令可以复用该快照，补齐当前作业第二副本，无需重新审计/验证窗口或下载 v4 完整断点。15 项针对性测试通过，包括模拟拒绝 rename 的输出挂载、三节点复用且不调用准备子进程、ready 回读损坏和写入失败阻止放行，以及既有分片/双读双写测试。真实挂载写入修复仍待集群复跑，本机未提交训练作业。

- v5 已在集群完成多节点场景审计和窗口汇总，随后在 adapter 导出阶段因 `torch_npu` 的 mmap 加载拒绝 `Path` 文件名而失败；此时尚未启动训练，末尾显存释放是失败清理。现将全部四处 mmap 加载入口的文件路径显式转为字符串，保留 mmap、CPU 映射与固定 SHA 校验。两条 adapter 导出分支增加模拟严格字符串限制的回归测试，确认缓存复用和导出张量一致；真实 v4 完整 checkpoint 在 CPU 上重新导出，6 个张量共 1,579,008 参数与既有 adapter 完全相同，文件 SHA 仍为 `57d7f05fcd0aedf9d3cb26012a05bc3238332c3ddca776d9d4e8652515620c9e`。实际 torch_npu/910B 复测仍需集群执行。所有节点更新后保持原命令和 `RESUME=0`；保留 `.building/` 可复用下载和场景缓存，但当前多节点流程仍会重新协调审计与窗口实读验证，不能宣称直接从 adapter 阶段续接。
- 本次检查：新增两条导出测试独立通过，真实 checkpoint 的 CPU 导出和逐张量比对通过，lint/compile/6 个 shell 文件语法/diff 检查通过。50 项全量测试已执行并复查，功能断言未报错，但在线数据测试与一次导出测试在 Windows 临时目录清理时出现 `WinError 32`，所以本次全套测试不记为通过；没有改动数据逻辑来绕过该清理错误。

- v5 集群首次准备诊断：`96e0e8a` 的 OBS 日志只完成 720/6378 个有效场景，另 5 个异常含 3 次运行时/事务故障；没有 MANIFEST/ready/训练指标/exit.json，发布状态停在 17:29–17:30。用户确认空节点两小时后被平台停止，并明确选择保留同一作业、所有节点分片准备及所有卡保留显存。现在场景/固定窗口按 NNODES 分片，经共享 OBS 和 SHA256 汇总；node 0 验证覆盖后双写输入，release 后各节点进入训练。所有节点每卡默认 256 MiB 显存由独立进程保留，训练前退出并等待释放，异常退出清理。另修复 MoXing 逐文件 metadata 查询，准备阶段保护共享 MoXing 状态，审计运行时错误及时失败并打印 traceback。SDK 异常根因、平台空闲判定和 NPU/MoXing 实测仍待集群确认。
- 所有 main 训练现在默认记录 `DI_throughput`：每次优化器更新的原始 encoder patch tokens/s/device，梯度累积全计入、跨 rank 平均计数、同步后最慢 rank 耗时；不乘卡数、不额外缩放。stdout 使用参考仓库的 `DI_throughput: ... tokens/s/npu` 格式，JSONL、TensorBoard 精确 tag 与 dashboard 均输出。保留全局图像吞吐，定义见 `doc/CLUSTER.md`；未来 SP 必须按独占 token 计数。仅增加遥测，不改变恢复契约、模型或优化器。
- main 工作树：`D:\workspace\FVTR-Omega-main`。研究工作树 `D:\workspace\FVTR-Omega` 位于 `feature/spatial4r-research-modules`，尚未合并；高分辨率、SP 和其他研究模块仍关闭。
- v4 完成 6 节点 × 8 NPU、200 步：48 rank complete、6 launcher exit 0、54 份发布状态 synced。best 为 step 200，旧小验证集合 depth_absrel=0.359892、delta1=0.471282；训练末段误差更低，存在泛化差距，但不能只凭这一点断言已过拟合。
- 用户同意先扩大数据，再考虑分阶段解冻。新配置 `dl3dv_full_adapter.yaml` 保持双帧 256×448、SP=1、冻结 FastViTHD/Ω、只训练 adapter，预算 3000 步。本次改为 3 节点 × 8 NPU（24 rank，全局 24 窗口/48 图像，每次更新），共 72,000 个训练窗口。节点数从平台读取并可改，不写死在数据和评估中；精确续训仍要求 world size 不变。
- 从 v4 best 只导出 adapter safetensors，约 6.3 MB；原完整断点在 D 盘下载并核对 SHA256。新 run 重置 optimizer/scheduler/RNG/样本序列，step 0 先验证；后续 resume 仍必须完整匹配 v2 契约。
- 新 manifest 包含 OBS 当前 processed 根目录的 6366 个场景、2,158,650 帧（5718 train / 648 val），排除 12 个不合格场景；原 pilot 的场景划分保持不变。2592 个固定验证窗口全部实读和归一化通过，没有替换；前 48 个训练样本也通过。跨 world size 保持同一集合，并按总和/总数归约。数据细节见 `doc/DATA.md`。
- 原版 Ω 独立评估入口使用相同 checkpoint 的原始 DINO 前端，和 hybrid 共享窗口、几何与损失。真实 CPU FP32 输出已与上游前向完全一致；每图原版 448 patch tokens、hybrid 28，不能把 token 压缩倍数直接当推理加速倍数。
- 保留双读、双写、完整状态和指标历史；同一步 latest/best/final 复用一份完整 checkpoint。模型依赖 `dependencies/v1` 不变；新实验只拉取独立的 manifest/adapter 小包。
- 用户明确要求免本地上传：`train_full_adapter.sh` 同一作业中由各节点并行生成输入，固定逻辑目录指纹和 v4 SHA；最终仅 node 0 双写个人 `.../fvtr_omega/dependencies/experiments/dl3dv_full_adapter_v5/` 与当前任务 `$OUTPUT_URL/fvtr_omega/inputs/dl3dv_full_adapter_v5/`，回读验证后发布 ready/release。后续训练和独立 Ω 对照复用同一快照。未从本机直接提交新的集群作业。
- 48 项本地测试通过，覆盖 CPU/Gloo 固定评估、新阶段初始化、完整恢复、多节点分片准备及单节点最终发布、失败传播/校验和/覆盖检查、变节点复用、显存占用脚本的分配与释放控制（模拟 NPU）、MoXing 调用串行保护（模拟 SDK）、吞吐与双写等。另用三场景 24 帧合成数据跑通真实审计/窗口解码/汇总脚本。真实完整输入包已有本地双份发布和三份节点缓存读取检查。Python compile、shell 语法与 diff 检查通过。新增路径的 NPU/BF16/HCCL/MoXing 和平台空闲回收验证待集群完成。当前配方、入口和结果位置见 `doc/EXPERIMENT_V5.md`。

下面保留较早阶段的实验与修复记录；其中“待集群验证”的历史描述以本节最新状态为准。

## Accepted scope, 2026-09-11

- 目标：使用官方 FastViTHD 与预训练 VGGT-Ω 实现高效重建，面向论文研究。
- 当前先做 DL3DV 单数据集、低分辨率、SP=1 baseline。不要同时引入 High-Res Memory 或 Scene Parallel。
- 下一阶段分别增加多帧、高分辨率、memory、SP；每一步保留可比较的基线。
- SP 未来必须核对 reference 所属卡、每场景分组、scene/frame ID、全局尺度/分母和通信梯度。首帧参考信息不能在数据接口里丢失。
- 训练与推理初期硬件是 Ascend 910B，端侧硬件未定。

## Data evidence

OBS 实读发现 RGB/camera 和 depth/masks 分属两个目录；原始 HF snapshot 不是可直接用统一 WAI 类读取的 processed scene。
初始 manifest 对 32 个场景索引 10,699 个完整帧，28 train / 4 val；实际解码 96 帧。3 对近邻帧重投影深度中位相对误差约 0.08%–0.16%。第一帧相机与原始 transforms 转换后相同。
数据可用于首版几何适配；不是高分辨率扫描真值。深度生成版本元数据未核实，不混用 da3_depth_v1/v2/v3/v4。

## Model interfaces

FastViTHD S4 pre-conv_exp: stride64/C1536；adapter 到 C1024；保留 Ω 全部预训练 Transformer、Camera Head 和 Dense Head 参数。Dense Head 新增网格参数，粗深度插值到输入大小；不以此宣称高分辨率恢复。
官方 FastViTHD 622 个所用参数/缓冲键 strict load，7 个分类相关键明确忽略；真实权重前向输出 `[1,2,28,1536]`（输入 256×448）。
Ω 选择 416-Reproduction；4,576,703,488 字节文件已下载，SHA256 与官方 HF 固定版本记录一致。保留的 1,043 个后端键 strict load；368 个原前端键明确省略。真实权重 FP32 前反向通过，两帧 256×448 → 每帧 28 个图像 token → 64×112 粗深度 → 插值至 256×448。

## Workflow

新仓库 FVTR-Omega；GitHub 使用用户现有个人账号，私有仓库。训练数据在线读取；权重/manifest 打包后由用户上传个人 OBS，再由启动器拉取到 `/cache/yexiaoyu/fvtr_omega/dependencies/v1`。2026-09-16 用户已将上传、下拉目录统一为原版下划线 `fvtr_omega`，默认 OBS 依赖根目录恢复为 `.../y50046448/fvtr_omega/dependencies/v1`；无需设置路径覆盖变量。保留 mask 与有效点计数修复。
结果双写 OUTPUT_URL 与个人持久目录。完整断点、指标、TensorBoard、PNG/NPZ 预览、静态 dashboard、每 rank 状态和节点日志均纳入发布。
AK/SK 和 Hugging Face token 只存在于本机任务外部加密凭据与临时进程环境，不在仓库。

用户要求大文件放 D 盘：本机依赖在 `D:\workspace\FVTR-Omega-assets\dependencies\v1`，下载分片与上游缓存也在同一 assets 根目录下。不要将权重、大型缓存写入 C 盘。代码仓库位于 `D:\workspace\FVTR-Omega`；GitHub 私有仓库为 `Victor-Xiaoyu-Ye/FVTR-Omega`。

## Validation status

2026-09-16 用户提供集群数据诊断通过结果：sample 0/1 的 CPU/device bool、INT32、FP32 点数均为 110,840 / 114,531，场景尺度也一致，标准 mask 字节为 0/1。这证明这两个样本的数据/设备几何路径通过，不等于完整训练成功，也不能倒推出旧版失败的唯一根因。

随后集群报告依赖全量 SHA256 校验成功后准备进程 SIGSEGV，另一些节点出现 `torch.distributed.run` 已预导入的 runpy 警告。当前修复：依赖准备优先完整校验本地包，通过后不初始化 SDK；需要更新远端同名 bundle 时显式 `DEPS_REFRESH=1`，不完整时仍保留双读和校验失败退出。分布式启动改为同一 Python 直接调用官方 torchrun main，避免 runpy 重执行。入口增加源码版本、路径来源与 faulthandler。原生崩溃位置尚无 backtrace 证据；冷启动远端下载、结果发布仍需平台 SDK，不能宣称原生库故障已解决。

此次本地 21 项测试通过：包含 SDK 禁止导入时的完整缓存复用、缺失/损坏文件镜像修复、旧 receipt 不掩盖损坏、显式刷新与失败行为，以及 torchrun 已预导入时的入口检查。真实 4.83 GB 依赖包的 11 个清单文件在禁止导入 moxing/obs/torch/torch_npu 的进程中逐项校验成功。依赖准备/分布式入口修复仍需在目标集群复测。

2026-09-16 集群反馈：训练已进入 reconstruction_loss，但有效点数检查失败。本地读取默认 train sample 0，两帧有效点为 55,215 / 55,625；发现原 PIL bool 缩放输出包含 255 真值字节。修复为标准 0/1 bool，并在几何、loss 和 δ1 中显式 INT32 计数；不放宽阈值、不跳过样本、不改变损失数学定义。新增无需模型的 `scripts/check_data_geometry.py` 对比 CPU/device bool、INT32、FP32 计数与场景尺度。此时尚无集群设备计数证据，不能宣称已确认唯一根因或通过 910B 验证。

此次本地验证：14 项测试通过，涵盖 PIL 非标准 bool 字节、0/2 worker collation、229,376 点计数、失败样本定位和原有精确恢复。CPU 双 worker 在线读取 sample 0/1 后，场景有效点总数为 110,840 / 114,531，均为标准 0/1 字节，显式 INT32/FP32 计数与 CPU 参考一致。Python compile、shell 语法及 diff 检查通过；研究功能分支未合并。

2026-09-16 main 依赖整理：新增 `requirements.txt` 作为唯一运行时 Python 包清单，pyproject 与集群安装脚本读取同一来源；包含 OBS SDK，核心 torch/torch_npu/torchvision/CANN 继续由集群镜像配套提供。当前模型只需已有 FastViTHD 与 Ω 本地 checkpoint，代码不包含额外预训练模型下载入口；安装 Python 包及 OBS 数据/结果访问仍需相应网络。研究功能分支未合并。

本次确认：pip 在禁止访问包索引的 dry-run 中成功解析 editable 元数据与全部依赖；原有 12 项测试通过。空 HF/Torch 缓存且 Python socket/DNS 被拒绝时，完整预训练模型在 CPU FP32、两帧 256×448 下前反向成功，网络尝试数为 0。此检查只证明当前模型路径不依赖在线下载，不替代 910B 算子与集群安装验证。

已验证：14 项单元/故障/数值测试通过；小型真实 trainer 暂停恢复达到逐张量相同；Ω 外部 token/grid 接口与原算子数值一致；两套真实预训练权重 strict load、FP32 前反向；真实在线 DL3DV 两次 optimizer 更新，loss/梯度有限、adapter 参数改变，PNG/NPZ 与指标生成成功；依赖包逐项 SHA256 检验。异步上传不会占用训练写锁。
待完成：910B 单卡 BF16、DDP/HCCL、MoXing 与双 OBS 写入集群实测。没有启动集群训练，也未获得新模型的收敛精度/速度结果。CPU BF16 探针因过慢终止，不能算作 BF16 验证通过。

## Known limits

- 当前学习目标是 adapter 预热，默认后端/encoder 冻结。不是完整最终训练配方。
- 本机格式化/CPU 测试不证明 NPU 可运行。
- 当前每个 DDP rank 独立恢复 checkpoint；可在后续集群 I/O 实测后优化为每节点一次读取。
- 整个场景的深度和相机平移统一归一化；不得改成按 rank 分别归一化后声称 SP 等价。
- 初始 val 是微调回归集合，与预训练语料重叠尚未审计。
# 2026-11-13 paper presentation and matched final-checkpoint evaluation

Training throughput/DI is platform monitoring only: removed from paper/site UI.
Final4096 is the current main result; see doc/RESULT_MAIN16_V17_FINAL.md.
The next independent matrix compares final4096/Omega416/DA3-GIANT at content
876×584, 1314×876, 1752×1168 and 1/2/4/8/16 views, with 48 fixed windows per cell.
Eight independent node lanes, eight device replicas each; same-case models stay on
the same hardware. Native16 SP8 timing is separate. No source geometry re-audit.
New scale-aligned visible-cloud metrics are not old normalized pointL1 and not
official full-mesh evaluation. All new results are pending actual cluster execution.
Entry: scripts/cluster/measure_paper_matrix.sh; protocol: doc/EXPERIMENT_PAPER_MATRIX.md.
DA3 source ships in third_party/da3; only config.json/model.safetensors come from
the confirmed dependencies/v1/DA3 OBS directory. Cluster pip uses its intranet
index for missing runtime packages; healthy installed packages are reused.
Dependency preflight checks DA3 imports, native JPEG/EXR decoding and SciPy
cloud-neighbour computation before large weights. GIANT real-weight NPU smoke
is part of execution; local CPU tests are not cluster acceptance.
