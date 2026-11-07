# v16：四帧质量增强，顺序接八帧

2026-11-06。入口仍在标准 checkout `/cache/yexiaoyu/FVTR-Omega`，主分支交付。
此版为已实现的实验设置；本地 CPU 检查不等于 910B 容量通过，也没有已测精度增益。

## 一次作业的顺序

| 阶段 | 输入 | 更新数 | 可训练部分 | 初始化 |
|---|---|---:|---|---|
| warm4 | 原生 ScanNet++，4 帧 | 200 | DPT 融合/深度输出、已有上采样/Late、新细化路径；11,012,240 参数 | v14 final1000 完整权重；仅新增细化模块零残差 |
| joint4 | 同一 4 帧训练与验证快照 | 1800 | FastViT、adapter、Ω、camera、完整 depth 及恢复路径；966,219,321 参数 | warm4 final200 全部权重 |
| joint8 | 原生 ScanNet++，8 个真实共视帧 | 2000 | 与 joint4 相同 | joint4 final1800 全部权重 |

原生内容 H1168×W1752，网络 padding 至 H1216×W1792。SP=1，单卡一场景；
三节点八卡时是 24 个 DDP 副本，不是一个场景切 24 卡。每帧 532 patch＋17 prefix，
Ω 仍为 24 组/48 个 block，新分支不增加全局 attention token。

三个阶段各自先 3 次完整更新容量预检、常驻 Adam 的多协议验证，再真实 64 步 pilot，
全节点检查后精确 resume 到本阶段预算。每阶段创建新的 optimizer/scheduler/RNG/sample stream；
200＋1800 是两阶段共 2000 次更新，不称为一条不间断 optimizer schedule。
从冻结热身转到联合训练时重新做完整容量预检。不得用暖机低显存代替联合容量。

所有节点沿用原流程、执行相同命令：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only

CAMPAIGN_ID=quality_20261106_01 \
START_PHASE=warm4 START_STAGE=pilot RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_quality_v16.sh
```

平台提供 `OUTPUT_URL`、`VC_TASK_INDEX`/`NODE_RANK`、`VC_WORKER_HOSTS`/`MASTER_ADDR`。
不改源码目录，不上传源码包，不手工制作数据输入包。不要另设 `RUN_NAME`，由 phase/campaign 派生。
新作业节点数可修改；同一阶段的精确恢复仍要求原 world size 和科学源码契约。
未设置 `AUTO_MEASURE` 时默认为 1：joint4、joint8 完成后各自动做独立推理测量。

## 网络与监督

官方 FastViTHD 新增导出 network[2] 的 /8·C192；原 /16·C384、/32·C768、/64·C1536 保留。
独立 `DetailRecovery` 模块接 DPT /16 场景特征和 /16 encoder 特征，以 128 通道融合/3×3残差卷积，
learned PixelShuffle×2 到 /8，再融合 /8 encoder 特征，learned PixelShuffle×2 到 /4。
最终 1×1 投影输出 256 通道残差，叠加到已有 /4 深度特征。既有深度投影和 PixelShuffle 输出全分辨率。

新增 928,128 参数；仅最终残差投影零初始化。保留完整 v14 旧参数/持久 buffer，
初始深度、位姿、置信度应与父模型相同。后续阶段严格继承已经训练的新增分支，不再零初始化。
权重形状/类型/模型策略与完整键集合均检查，不使用宽泛 `strict=False`。

热身冻结 FastViT、S4 adapter、Ω、CameraHead、DPT norm/projects/resize/shared projections，
上游 eval；融合、上采样和恢复路径训练。联合阶段全链路训练、BN running statistics 固定。
confidence projection 持续冻结且没有校准监督，不能用预测 confidence 排除困难 GT。

| 监督 | 权重/规则 |
|---|---|
| 原有深度、相机、深度梯度、scene point | 1、1、0.1、0.5 |
| GT 边缘平衡 log-depth | 0.1；GT log-depth 跳变阈值 0.05 |
| GT 多尺度 log-gradient | 0.2；scales 1/2/4/8，完整有效邻域 |
| GT 局部表面法向 | 0.05；GT K；center/right/down 全有效，排除深度跳变及退化三角形 |
| 细化前 coarse log-depth | 0.2；与 refined 使用同一全场景归一化尺度 |

coarse 是新增细化之前、已有 learned upsampler 之后的全分辨率预测。
只在训练/质量评估中额外解码；正常推理计时不计算辅助输出。
联合 LR：新细化 1e-4，adapter/深度/已有恢复 1e-5，encoder 1e-6，Ω 2e-6，camera 5e-6。
warmup 50 updates，gradient clip 1，BF16 前端/FP32 geometry head。
encoder block checkpoint 与 DPT 每帧 checkpoint 在联合阶段开启，85% reserved 保护保留。

## 数据准备和对齐

v14 初始化：`scannetpp_multiframe_v14_multiframe_20261105_02/final.json`，step1000，
SHA256 `4238818e0ae49e100b17836570a3839c23873b513e8b1a58df7fc005727a70ec`。
后两阶段自动读取前阶段 final、检查完成步数并固定 SHA；两个可读副本不一致即报错。
跨平台分配恢复时新的 OUTPUT_URL 可能没有旧父模型，可从持久 owner 根读取；
`PARENT_OUTPUT_URL` 可指定开始阶段父模型的旧平台输出根。

4 帧复用 `scannetpp_multiframe_v14_visibility_v2`。8 帧用独立 `scannetpp_quality_v16_8v` 快照：
从四帧共视 clique 出发，每次加一帧，必须与上一帧及至少另一已选帧具有审计通过的共视边。
每条边原 ordinal gap≤8，整个八帧窗口允许更长跨度；不要求八帧全部 28 对都强重叠。
保留原 ID/ordinal，reference 始终第一帧，不重复或填充帧。固定窗口检查图内所有边的双向遮挡感知几何。
训练/验证 split 各须保留至少 80% 父场景，排除名单明确保存；IO/解码/几何失败不静默跳过。

复用封存逐帧审计，仅新增八帧窗口/固定验证几何；三个节点按场景分工。
8 帧快照包含嵌套 8/4/2/1 窗口，但**正式 joint8 的额外 4/2/1 验证仍使用旧 v14 固定锚点**，
单独固定这些 manifest/window SHA。8 帧主验证 48 窗口与旧 4 帧不是同一集合，不能直接比两者均值来归因加帧。
看 joint8 step0→final 的同一 8 帧协议，以及固定旧 4 帧能力随课程训练的变化。

可提前单独准备八帧输入，不依赖尚未产生的 joint4 checkpoint；不是正常启动的必需操作：

```bash
CAMPAIGN_ID=quality_20261106_01 INPUT_ATTEMPT_SUFFIX=prep01 \
TASK_MODE=prepare START_PHASE=joint8 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_quality_v16.sh
```

这也是全节点执行，CPU 阶段全卡计算保活。正常 suite 会自动准备/复用这些输入，
到 joint8 时先做容量检查；新节点自动恢复旧 4 帧锚点缓存，不依赖上一节点的本地磁盘。

## 保存、比较和恢复

每阶段输出名：`scannetpp_quality_v16_{warm4|joint4|joint8}_${CAMPAIGN_ID}`。
数据在线读，预训练和父 checkpoint 放本地 cache 并核对 SHA。所有训练阶段继承统一 DI_throughput、
分组梯度/LR、data wait、allocated/reserved 显存、TensorBoard 和 dashboard。

- 本地：`/cache/yexiaoyu/fvtr_omega/runs/<RUN_NAME>/`。
- 持久 OBS：`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/<RUN_NAME>/`。
- 平台副本：`${OUTPUT_URL}/fvtr_omega/<RUN_NAME>/`。
- `metrics.jsonl`、`evaluations/all_step_*.json` 和各 1v/2v/4v 子目录：深度、边缘、相机、点误差、法向、coarse。
- `samples/`：六个固定预览窗口的 RGB/GT/深度/误差、数值 NPZ、预测/GT PLY；8 帧图像预览最多显示前 4 帧，场景计算保留全部帧。
- `samples/pre_detail/`及额外协议对应目录：同一模型关闭新增细化的预测；窗口JSON记录逐帧残差均值/RMS/空间RMS及coarse边缘误差。复用辅助输出，不重跑完整模型；这不等于重训消融或feature-shuffle证明。
- `checkpoints/`、`latest.json`、`best.json`、`final.json`；warm4 保存200，joint阶段每250及64/final，局部保留最近3份。
- `review/report.html`：每阶段 step0/final 深度及交互点云；完整 JSON 附带模型/训练/数据设置。
- `measure_quality_v16_{joint4|joint8}_${MEASURE_ID}/measurement.json`：全部 rank 的 resident RGB、固定三窗口、20 warmup/100 iterations 独立计时，输出 depth+camera+points。
- 最后一阶段 `review/campaign/{summary.json,report.html}`：自动整理 warm4/joint4/joint8 的相同4帧能力及8帧前后对比。

质量/预览在每阶段 step0、64、每 eval interval 和 final 输出；warm4 interval200，joint interval250。
有限质量退步记录下来，不设置“必须改善10%才允许八帧”的硬门槛。非有限、显存、数据身份、双写/全节点完成失败会停止。
本轮是组合方案和课程训练，不是独立模块消融；目标边缘误差下降10%/整体下降5%，不能承诺实现。

中断后只从对应阶段继续，已有断点不得使用 RESUME=0：

```bash
# joint4 已通过64步、长训途中中断；随后仍自动接 joint8。
CAMPAIGN_ID=quality_20261106_01 \
START_PHASE=joint4 START_STAGE=train RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_quality_v16.sh
```

pilot 期间已有训练断点则 `START_STAGE=pilot RESUME=1`；只有容量/准备留下 launcher 文件时用 `RESUME=0`。
数据准备失败重试可改 `INPUT_ATTEMPT_SUFFIX=02`，复用已通过回执和封存快照。
训练完成后仅重做报告/计时用 `START_STAGE=review`；计时已有输出时给新的 `MEASURE_ATTEMPT_ID`，
或 `AUTO_MEASURE=0` 保留旧计时。重试失败报告可改 `REVIEW_ATTEMPT_SUFFIX`。
报告已经成功、仅独立测速失败时用 `START_STAGE=measure`：校验已有 final 与 review/complete 的身份，
从持久根读取，不重新训练，也不要求新分配的 OUTPUT_URL 已经含旧训练文件。
2026-11-07 的 joint4 测速失败是将节点私有 config 路径加入全局共识，已修正为比较语义与权重 SHA。
修复不改变模型、loss、数据或 trainer；真实源码/权重/精度/计时参数不一致仍失败，并保存各rank setup.json。

```bash
# 从已完成 joint4 的独立测速接续；测速后自动进入 joint8。
CAMPAIGN_ID=quality_20261106_01 \
START_PHASE=joint4 START_STAGE=measure RESUME=0 \
MEASURE_ATTEMPT_ID=quality_20261107_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_quality_v16.sh
```

失败的旧测速目录保留，使用新 MEASURE_ATTEMPT_ID；不更改已完成训练的 CAMPAIGN_ID。
不要在活动作业中 git pull；不能用新科学源码精确恢复 v14/v15，此版是新阶段完整权重初始化。

16帧、SP、High-Res Memory、Scene Token、裁层/蒸馏尚未启用。下一步由质量曲线和8帧真实容量决定，
新增细化的空间贡献、推理成本和同预算旧结构对照仍需实测，不能把配置存在当成论文增益。

## 交付前检查

本地 PyTorch 2.7.1 CPU 检查覆盖：真实 encoder 特征层与原输出一致性、真实 DenseHead 零残差恒等和梯度、
分帧 checkpoint 前后输出/梯度一致性、完整父权重迁移与后续严格继承、热身/联合参数集合、法向有效区域，
以及小模型真实训练与断点恢复。八帧读写用本地存储执行了三节点准备/合并/封存/复用流程，
Bash 入口用命令记录替身检查三个阶段、容量检查先于数据准备、自动续跑、计时和失败停止。
报告完成标记在两个目标的内容发布成功后才写入，失败标记可被等待节点识别。

已检查修改的 Python 语法、选定静态错误规则及三个启动脚本的 Bash 语法。
这些检查不覆盖真实 910B 算子、HCCL、当前 OBS 权限/吞吐或最终显存；未在本机启动集群训练。
