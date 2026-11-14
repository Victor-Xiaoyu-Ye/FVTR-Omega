# FVTR-Omega

## 2026-11-14：结果已归档，当前状态以统一台账为准

入口：[统一实验台账](doc/EXPERIMENT_LEDGER.md)。main16 final4096已完成；
独立矩阵43/45质量单元及SP8计时完成，DA3原生8帧capacity_limit、16帧failed，不能写45/45成功。
原生16帧同条件单卡相对Ω快19.143倍；876×584全部帧数深度落后于Ω/DA3，且原生16帧单卡显存高于Ω。
三臂DL3DV final2000齐全，FastViT简单替换负结果已保留；硬件不一致，不给三臂加速倍数。
当前架构保留Ω的global交互，Scene Tokens条件化而非稀疏替换。旧训练验证、DL3DV伪GT、
新窗口尺度对齐可见表面点云按不同协议分表；内部cloud指标已有，官方全mesh及跨域泛化仍未完成。
训练吞吐只用于平台监控，不进入论文/研究展示。下方日期记录是历史快照，若状态冲突以本节和台账为准。

**2026-11-12：八节点 SP v5／原生16帧容量检查已通过，恢复输入后启动训练。**
最新导出有全部64rank证据，正式训练尚未开始；数据准备处理878/951场景，其中6个失败。
[恢复入口与命令](doc/EXPERIMENT_MAIN16_RECOVERY.md)复用旧设备验收和通过的几何分块，
新快照仅隔离证据完整的非固定验证场景几何失败，其他异常立即报告。
原路径、原入口；真实64步试跑后自动训练到首轮4096步，再评估收敛与独立推理速度。

**2026-11-11：三节点DINO native对照已完成2000步与独立测量。**
双帧AbsRel0.204→0.076；汇总历史测量时中断，pool4尚未训练。
已修复跨作业缺副本的汇总范围和节点接续同步；结果、边界和恢复入口见
[DINO对照复盘](doc/RESULT_PAPER_V18_DINO_NATIVE.md)与[v18协议](doc/EXPERIMENT_PAPER_V18.md)。

**2026-11-11：八节点SP数值门禁v5。** 分开检查同状态SP计算与连续两步差异传播，两个分支均须通过。
第二步额外从SP1完整快照精确恢复后重放SP2；历史Adam差异核验本步增量，旋转指标显式使用度。
有限输出/角度超差也采全梯度，旧或不完整回执不能晋级；设备验收仍待重跑。
重试沿用标准入口、原campaign和新的`CAPACITY_ATTEMPT_ID`，见[main16协议](doc/EXPERIMENT_MAIN16_V17.md)。

**2026-11-11：额外三节点论文补充实验。** 见[v18协议](doc/EXPERIMENT_PAPER_V18.md)：
`scripts/cluster/train_paper_v18.sh`自动重测v16/Ω原生质量与速度，再跑三种encoder/token控制各两seed、2000步。
两压缩臂均可学习恢复，封存输入直接复用；独立于正在跑的八节点main16。

**2026-11-10完整主实验：全部64卡，原生16真实帧＋独立Scene Token＋High-Res Memory＋固定SP。**
执行入口与验收边界见[main16协议](doc/EXPERIMENT_MAIN16_V17.md)，配置为
[scannetpp_main16_v17.yaml](configs/scannetpp_main16_v17.yaml)，启动入口为
[train_main16_v17.sh](scripts/cluster/train_main16_v17.sh)。候选SP8/DP8/accum4，有效32场景/更新；
原Ω24组和CameraHead保留预训练权重；encoder/head/Ω Query和MLP本地计算，跨卡通信K/V与相机prefix。
64个learned query读取原生S2/S3，8个scene token条件化几何主干和DPT。原19个global层仍保留。
严格新模块初始化、先等价/容量再全量准备、真实64步自动续训；不得静默降帧/降分辨率/切拓扑。
本地CPU/Gloo证据不等于910B容量、64rank训练完成或质量有效；暂无本轮集群结果。
接手修复及已通过测试的范围见[实现审查](doc/REVIEW_MAIN16_IMPLEMENTATION.md)。
此决定覆盖下文旧资源拆分与“16/SP/Memory待后续”的执行建议；历史结果及run身份保持不变。

2026-11-09：[四帧测速、八帧pilot与404复盘](doc/RESULT_QUALITY_V16_PILOT8.md)。
joint4四帧P50=312.789ms；八帧已训练64步，训练峰值35.142GiB/reserved63.851%，用户日志确认gate通过。
自动续训进入输入复核，末尾没有退出原因。首次发布去除对未上传对象的反复读取，保留双份完整SHA，
增加每50对象进度；原campaign从joint8/train精确恢复到2000步的命令见复盘。

2026-11-07：[v16 四帧质量复盘](doc/RESULT_QUALITY_V16.md)完成。热身200＋联合1800步，
固定四帧AbsRel改善8.32%、边缘2.93%，训练峰值26.52GiB；新分支直接关闭差异仅0.00633%。
独立测速因节点配置路径参与全局共识失败，8帧尚未接续。已修复并支持
`START_PHASE=joint4 START_STAGE=measure`重试测速后自动8帧，命令见[v16协议](doc/EXPERIMENT_QUALITY_V16.md)。

2026-11-06：已实现 [v16 4帧质量增强→8帧联合训练](doc/EXPERIMENT_QUALITY_V16.md)，
标准 checkout 的 `scripts/cluster/train_quality_v16.sh` 一次作业顺序执行200＋1800＋2000步，
完整权重继承、容量先行、旧4帧锚点对齐及独立推理测量。4帧实测见上方；8帧仍待验证。


最新推进安排（2026-11-06）：[效果优先：细节恢复与4→8→16帧](doc/PLAN_QUALITY_SCALE.md)。
容量允许就继续加结构和真实帧数，工程随资源压力接入；不再以SP完成或所有小消融为前置。
下一候选为/8、/16浅层特征恢复＋配套几何监督，短冻结热身后联合训练；同时准备8v，再16v。
4/8帧已按上述v16协议实现，16帧仍待推进；现有标准checkout不变。下文早先工程优先排期以此为准。

最新复盘（2026-11-06）：[v15无旁路继续训练对照](doc/RESULT_CONTINUATION_V15.md)。
无旁路1000步与三模型重新计时完成；双帧AbsRel .067319，主要改善可由继续训练解释。
Pyramid相对无旁路边缘仅好.040%、双帧时延高19.31%，目前不支持默认升级；源码差异和单种子限制见复盘。
保留v14四帧基线，按最新计划推进质量增强与扩帧，工程按容量需要插入。

同日复盘：[v14原生四帧1000步结果](doc/RESULT_MULTIFRAME_V14.md)。
深度AbsRel降低6.86%、相对旋转降低12.26%；训练峰值26.37GiB，4v独立推理P50约303ms。
后期平台、细节仍软；v15无旁路对照现已补齐，最新质量/扩帧顺序见上。
未导出全训练rank/launcher回执，科学源码指纹与当前本地不同，详见复盘限制。
下面保留历史设置，旧的“待容量验收”不代表当前已复核结果。

当前入口（2026-11-05）：[项目总路线与进度台账](doc/PROJECT_ROADMAP.md)。
集群继续在`/cache/yexiaoyu/FVTR-Omega`拉取main并运行原入口，目录和外部启动方式保持。
[v14启动可靠性修复与新命令](doc/V14_STARTUP_RELIABILITY.md)：四帧已跑第1步，后续触发85%显存保护。
容量验证提前到数据准备之前，显式FastViT训练重计算、完整逐卡显存证据，正确快照载荷不重传。
最新预检第2步89.65% reserved；已改为Encoder按块与DPT按帧重计算，等待910B三步容量复验。
需新run；本地测试不代表910B容量已通过。旧v15冻结源码继续独立使用。
[可独立排队的v15继续训练对照](doc/EXPERIMENT_CONTINUATION_V15.md)：与已完成v13两臂同父权重/预算，
只训练无S2/S3旁路模型1000步，再重测三模型时延并生成GT/深度/点云对比；不依赖v14产物。
[原生高分辨率4帧 v14](doc/EXPERIMENT_MULTIFRAME_V14.md)的几何与元数据准备错误已修；当前是容量验收阶段。
复用已审计帧构造真实共视窗口，v13 Late全权重初始化，64步容量检查→1000步→独立1/2/4v计时。
[v13恢复路径两组已完成](doc/RESULT_RECOVERY_V13.md)，各1000步、48窗口配对及24-rank独立推理记录齐全。
late/pyramid双帧AbsRel=.068566/.067585，910B1推理P50=203.38/242.09ms。
分层融合比末端深度误差低1.43%、边缘低0.31%，延迟高19.04%；六案例旁路即时贡献仍小，原生边界仍软。
保留late速度对照与pyramid质量候选；下一步建议有界旁路诊断，并行准备真实共视4帧窗口与容量验证。
[Pyramid轻量诊断已完成](doc/RESULT_RECOVERY_PROBE_V13.md)：空间打乱边缘误差仅+.008%，输入置零略好；
旁路近空间常量修正占主导，不能归为只有末层bias。v14四帧计划保持。
旧快照仍只有帧对；v14会发布独立四帧快照，不能直接修改旧配置帧数。
后续持续推进原生高分辨率4/8/16帧、HR Memory、Scene Token、SP与真实推理加速，
各自保留独立证据；单次细节消融失败不代表整条路线失败。

以下按日期保留历史设置。数据/架构/完成状态以总路线和最新实验文档为准。

2026-11-02：[ScanNet++边缘细化四组对照](doc/EXPERIMENT_DETAIL_V12.md)。
`train_detail_suite.sh`完成control/loss/skip/combined四组各64→1000步及比较报告。

2026-10-30：本轮改用 [ScanNet++ v2 原生高分辨率双帧实验](doc/EXPERIMENT_SCANNETPP_V11.md)。
沿用 HR2 整模权重，1752×1168 内容补边至1792×1216，集群分片审计、64步检查后自动续至1000步，
保存同帧的GT/预测/误差/交互点云。MVS实验暂停；ScanNet++目前只有抽样证据，完整可用规模以集群审计为准。

2026-10-29：v10四组已完成，HR2 final6000双帧AbsRel .133933、相对旋转1.91082°。
下一版为 [MVS-Synth 原生1080P双帧实验](doc/EXPERIMENT_MVS_V11.md)：整模HR2初始化，
集群分片审计120场景，64步检查后自动续至1000步，输出固定样例的训练前后深度、误差和交互点云报告。
本地CPU验证不等于真实OBS/910B训练结果。旧DL3DV尺寸限制不适用于已抽查为1080P的MVS副本。
下面保留v10最初准备说明及历史协议；本轮新增数据的授权以v11文档为准。

当前准备：**v10 可学习深度恢复实验**。低分辨率 256×448（双帧、2/4/8/16 帧混训）与高分辨率 512×896（单帧、双帧）共享同一网络；加入可学习特征 PixelShuffle 恢复，联合训练完整 DPT 深度路径。数据仍为旧 DL3DV，首次在集群分片审计高分辨率合格场景，四组共用清单。启动、保存、评估与比较见 [v10 实验协议](doc/EXPERIMENT_UPSAMPLING_V10.md)。这轮尚无集群训练结果；下面保留 v8/v9 的历史状态。

目标是在重建精度不输或优于Ω/DA3等强模型的前提下，通过FastViT、16倍或更多的patch token压缩及后续场景切分降低推理时延。当前先固定旧DL3DV **5718 train / 648 val**，不增加数据。main主线包含[v9联合微调](doc/EXPERIMENT_V9.md)、三个fresh-base归因对照，以及同口径精度和真实推理测量；执行顺序、命令与比较边界见[加速基线协议](doc/ACCELERATION_BASELINE.md)。HR、Scene Token、FVTR路由、SP和cache原型继续独立保留，暂不启用。

先从v8 best进行联合适应，按64→1000→6000步分别检查；再比较DINO原生448 token、DINO池化28 token、FastViT 28 token的相同数据预算训练。`train_acceleration_suite.sh`一次启动后自动依次完成这四组，检查通过自动继续，异常才停；每组使用全部节点，不将三个节点各分给一组。已有局部深度提升不代表整体重建达到Ω，16倍patch压缩也不代表16倍推理加速。新结构在精度—速度结果明确后再讨论，[研究计划](doc/LONGRUN_RESEARCH_PLAN.md)保留历史候选但不将它们当作当前必做项。

2026-10-22本轮使用新 `SUITE_ID=accel_20261022_01`，从v8 best重新开始；四组实验安排、三节点启动命令及效果判断见[本轮启动单](doc/EXPERIMENT_ACCEL_20261022.md)。旧作业已出现联合训练64步记录，因收尾发布失败尚未完成验收；本轮不依赖其未确认断点。

DL3DV 上的低分辨率重建 baseline：官方 FastViTHD S4 → 可训练适配器 → 预训练 VGGT-Ω Transformer → 相机与深度。

当前关闭 High-Res Memory 和 Scene Parallel，配置明确限定 `SP=1`。DDP 可以使用多卡，每个 rank 处理完整场景窗口。[v8 多帧场景训练](doc/EXPERIMENT_V8.md) 已完成3×8 NPU、6000步，保持256×448和有限解冻范围。最终双帧/8帧AbsRel分别为.199340/.224970，8帧相对旋转从17.01°降至11.33°；双帧选出的最佳断点在5750步。位姿仍有明显差距，见 [完整复盘](doc/RESULT_V8.md)。

v5 曾遇到未被首/中/尾抽查覆盖的低有效几何窗口。[v6 入口](doc/EXPERIMENT_V6.md) 复用同一输入快照与固定验证集，在训练中显式启用有上限、可追溯的同场景重采样；本次72,000窗口仅23个触发重试。Ω公开训练名单与当前572/648验证场景重叠，因此这是域内压缩回归验证，不能当作zero-shot泛化结果。

训练从两帧开始，让首个 baseline 就覆盖 Ω 的跨帧 attention 和第一帧参考坐标；单帧用于 encoder/输出接口检查。之后增加帧数，保持数据、分辨率与损失协议可比较。

v8显式按帧数选择可用场景：2/4/8帧覆盖5718个，16帧使用5717个；唯一只有12个可用帧的场景保留在较短窗口训练中。启动日志和`view_sampling.json`记录该分布，恢复契约固定它；训练帧数仍在所有rank间一致。

## 已核对的数据

新增个人目录 `dataset/wai_dataset/` 的DL3DV补齐于2026-10-01结束：10462场景全部处理，10031声明载荷完整并校验，431源缺监督字段。10月12日进一步发现源标签NaN/尺度异常及尚未验证的RGB/depth像素对齐，不能直接用于训练。独立 `feature/wai-label-audit` 提供 [内容审计协议](https://github.com/Victor-Xiaoyu-Ye/FVTR-Omega/blob/0e6265c551916c7adaa432f2321737b0fec4b27b/doc/WAI_LABEL_AUDIT.md)。ScanNet++ v2/MVS-Synth只做过抽样，PointOdyssey有位姿问题；当前训练继续使用下面的旧DL3DV格式。

OBS 中的处理后 DL3DV 是两个根目录的组合。RGB/camera 在 `DL3DV_v1/DL3DV-ALL-480P-NEW/processed_dl3dv_ours`，depth/sky/outlier 在 `DL3DV_v1/processed_dl3dv_ours`，按同一个 `group/scene/dense/frame` 对齐。

第一批 manifest 含 32 个场景、10,699 个完整帧，按场景哈希划分 28 train / 4 val。v5 对当前 OBS processed 目录中的可用场景扩大审计，并保留原场景的 train/val 归属；具体规模和检查范围见 [数据协议](doc/DATA.md)。每个验证场景的固定窗口独立于 world size。这是内部微调划分，不是官方泛化测试划分。

图像和数组按 batch 从 OBS 读取到内存；manifest 与预训练权重放集群本地。不会在启动时复制整套数据，也不会把失败样本悄悄替换成其他场景。

## 在集群启动

平台会回收持续两小时利用率低于2%的作业。分配NPU的长CPU处理默认使用 [统一计算保活入口](doc/CPU_JOBS.md)，覆盖补齐和训练前准备，每卡持续GEMM并记录实际利用率；正式模型运行前停止释放。仅占显存已确认不能满足此条件。

最近完成的入口是main上的 `scripts/cluster/train_detail_suite.sh`，结果见[v12复盘](doc/RESULT_DETAIL_V12.md)。
下一轮入口以[v13设计](doc/EXPERIMENT_RECOVERY_V13.md)完成实现后的状态为准，目前没有v13启动命令。
`train_upsampling_suite.sh`和`train_acceleration_suite.sh`保留v10及v9历史协议，不能混用初始化、数据和恢复身份。
以下保留v5/pilot启动说明；已有依赖无需因文档更新重建。

v5 本次使用 3 节点 × 8 NPU，节点数可随平台分配更改。直接运行 `scripts/cluster/train_full_adapter.sh`：三个节点分片审计场景和验证窗口，node 0 校验汇总、导出 adapter 并双写输入，然后一起进入训练。按用户要求，准备阶段所有节点的每张卡默认保留 256 MiB 显存缓冲区，训练前退出占用进程并确认释放。所有处理都在集群完成，无需本地上传输入压缩包。完整命令和 Ω 对照见 [v5 实验](doc/EXPERIMENT_V5.md)；以下旧 pilot 的模型依赖 v1 已有副本可直接复用。

`requirements.txt` 是运行时 Python 包的统一清单，`pyproject.toml` 和集群安装脚本均读取它。Ascend 上使用下面的 `install.sh`，它会约束已安装的 torch / torch_npu / torchvision 版本，避免 timm 的间接依赖替换平台配套版本。CANN 与这三个框架包由集群镜像提供；MoXing 使用平台版本，没有 MoXing 时可用清单中的 OBS SDK 配合显式凭据。

本机准备好的依赖目录为 `D:\workspace\FVTR-Omega-assets\dependencies\v1`（约 4.83 GB）。权重与大型缓存均放 D 盘；代码不包含这些大文件。

先将准备好的 `fvtr-omega-deps-v1` 文件夹内容上传到：

```text
obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/dependencies/v1/
```

使用平台匹配的 torch / torch_npu / torchvision / CANN / MoXing 环境，在任意工作目录运行：

```bash
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/install.sh
RUN_NAME=dl3dv_lowres_adapter_v1 NPROC_PER_NODE=1 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_baseline.sh
```

首次先单卡完成真实 OBS / NPU smoke，再将 `NPROC_PER_NODE=8` 用于 DDP。两者均为 SP=1。ModelArts 必须提供 `OUTPUT_URL`；多节点兼容 `VC_WORKER_NUM`、`VC_TASK_INDEX`、`VC_WORKER_HOSTS`，也可显式设置标准分布式环境变量。

依赖下载至 `/cache/yexiaoyu/fvtr_omega/dependencies/v1`。每次启动先验证本地 bundle 结构与全部文件 SHA256；完整时直接复用，依赖准备进程不初始化 OBS/MoXing。缺失或损坏时从远端修复；需要更新已缓存的 bundle 时显式设置 `DEPS_REFRESH=1`。通过 `DEPS_MIRROR_URL` 增加依赖读取的备用根目录。访问 OBS 使用平台 MoXing 身份，或进程环境变量 `OBS_ENDPOINT` / `OBS_ACCESS_KEY_ID` / `OBS_SECRET_ACCESS_KEY`。凭据从不写入配置、日志或仓库。

模型运行仅需要本地 `checkpoints/fastvithd_apple.safetensors` 和 `checkpoints/vggt_omega_1b_416_reproduce.pt`。Apple/Ω 实现已随仓库提供，不另下载 DINO、LLM、tokenizer、CLIP 或 Hugging Face 权重；文件缺失时直接失败。训练仍需访问 OBS 读取数据和发布结果。Python 包安装通常需要包镜像网络；不能把“不下载额外模型”理解为整个流程离线。现有依赖包中的 `source/FVTR-Omega-23f2855.zip` 是旧代码快照，本次 requirements 更新需使用最新 main 源码，已有两份模型权重可继续复用。

```bash
# 显式续训；缺失/损坏 checkpoint 时失败，不会从零启动。
RESUME=1 RUN_NAME=dl3dv_lowres_adapter_v1 NPROC_PER_NODE=1 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_baseline.sh
```

## 输出与恢复

发布失败时可使用`scripts/cluster/diagnose_publication.sh`从集群只读检查旧作业的状态、回执及launcher错误，并直接打印到平台日志；给定`SOURCE_OUTPUT_ROOT`与原`SUITE_ID`即可。具体命令见[加速基线协议](doc/ACCELERATION_BASELINE.md)，诊断不加载模型或重启训练。

输出同时写入当前任务 `$OUTPUT_URL/fvtr_omega/$RUN_NAME` 和个人持久 OBS `fvtr_omega/runs/$RUN_NAME`。每 60 秒增量同步，结束再次同步；任何目标最终失败会非零退出。恢复从当前输出读取，失败后尝试个人镜像；验证 SHA256、步数和训练契约。

- `metrics.jsonl`、TensorBoard `tb/`、`dashboard.html`：损失、几何指标、有效比例、读取耗时、`DI_throughput`（原始 patch tokens/s/npu）、全局图像吞吐、梯度和显存。
- `samples/step_*/`：固定验证样本的 RGB/目标深度/预测深度及数值 NPZ。
- `checkpoints/step_*_<id>.pt`：不可变的完整训练状态；`latest.json`、`best.json`、`final.json` 指向已保存的对象。
- `publication_status.json`、各 rank 状态和 launcher 日志：传输失败与中断可见。

断点包含模型、optimizer、scheduler、每 rank RNG、已消费的微批次数、配置和数据指纹、指标历史。默认 BF16 不使用 GradScaler，也不使用 EMA。数据按全局样本编号确定性采样，恢复无需重读此前全部数据。`best` 仅按 DL3DV 伪深度 AbsRel 选择。

## 本地检查

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/smoke_model.py --deps /path/to/dependencies/v1 --device cpu --output smoke.json
```

单元测试涵盖双读双写、损坏副本恢复、相机/深度坐标、数据顺序、随机状态和优化器精确续训，以及 Ω 两个接口扩展的数值一致性。真实 NPU/HCCL/MoXing 行为仍需集群验证。

v4 集群训练的 48 rank 全部完成，6 个 launcher 正常退出，读取到的 54 份发布状态均成功；这证明该 pilot 训练和保存路径已跑通。v5 新增真实 Gloo 多进程固定评估、adapter 权重初始化与完整恢复的区分，以及原版 Ω 对照。真实预训练权重 CPU FP32 检查已通过；新增入口仍需 910B/BF16/HCCL 实测，不能据此宣称达到收敛精度或端侧推理速度。

参见 [架构](doc/ARCHITECTURE.md)、[集群 protocol](doc/CLUSTER.md)、[当前状态](PROJECT_CONTEXT.md)、[上游来源与修改](THIRD_PARTY.md)。
