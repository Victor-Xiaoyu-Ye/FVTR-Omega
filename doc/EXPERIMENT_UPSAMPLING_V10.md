# v10：同一可学习恢复网络的分辨率与帧数实验

2026-10-23。用户明确两条线都使用可学习上采样，网络相同，只改变输入。
本轮在 main 实现，SP=1，不增加数据集、Scene Token、S2/S3 Memory 或 attention 改序。
这轮是深度细节与输入规模的验证，尚未得到新训练精度或910B推理成绩。

## 实验问题与四个配置

| ARM | 输入 H×W | 训练帧数 | 固定验证帧数 | S4 patch/view |
|---|---|---|---|---:|
| lr2 | 256×448 | 2 | 1/2/4/8/16 | 28 |
| lr_multi | 256×448 | 2/4/8/16，按更新统一调度 | 1/2/4/8/16 | 28 |
| hr1 | 512×896 | 1 | 1/2 | 112 |
| hr2 | 512×896 | 2 | 1/2 | 112 |

两条线共享模型配置、基座、初始化、种子、损失、优化器和合格数据清单。
每组独立6000步，300步warmup；每rank一场景，默认3节点×8卡DDP。
LR2与LR多帧回答额外时序上下文的影响；HR1与HR2回答高分辨率下跨帧信息的影响；
LR2与HR2提供同帧数的分辨率—精度—时延曲线。
相同步数不等于相同图像量、像素量或计算量，必须同时报告帧数和耗时。
多帧上限16，不增加32帧以上配置。

本轮不新增固定插值训练组。历史v8/v9有不同训练历史、数据清单和窗口，
只能作背景参照，不能把历史差值直接归因为“可学习上采样收益”。
若后续论文要单独证明该模块收益，再补同清单、同训练协议的消融。

## 网络与预训练兼容

```text
RGB
 → 官方 FastViTHD S4，stride64，1536通道
 → LN / Linear1536→1024 / LN
 → 原Ω的24组frame/inter-frame blocks，17个prefix/view
 → 原DPT多尺度融合特征，256通道、H/16×W/16
 → 新增可学习特征上采样×4，256通道、H/4×W/4
 → 原DPT depth projection + PixelShuffle×4
 → 全分辨率深度 H×W
```

新增模块：depthwise3×3 → pointwise1×1(256→4096) → PixelShuffle4，
再加 depthwise3×3/GELU/pointwise1×1 的残差修正。
参数 **1,123,584**；新模块在LR/HR单帧约0.957/3.828 GMAC，
只计卷积乘加、不计激活与加法。这是算量估计，不能当真实推理时延。
最终深度不再由固定双线性插值放大。
DPT内部原有融合算子保留，不声称整个网络没有插值操作。

位置参考 Spatial4R 的 `heads/hr_refine_dualdpt.py::_PixelShuffleRefiner`：
在特征上学习恢复、再预测深度。本实现用可分离卷积降低附加成本，
没有复制ADS多相机、语义/LLM或S2/S3 memory分支。

原FastViT、adapter、Ω和DPT参数名/形状不变。先严格加载两份预训练基座，
再按v8已解冻模块严格恢复其训练参数；新增上采样独立注册并初始化。
核心初始化为邻近特征复制，残差最后投影初始化为零；初始化时并不冻结。
它与旧“深度预测后插值”不等价，必须保存第0步评估，不能假定初始精度不变。
本轮四组都从已验证的 **v8 best5750** 开始：
`706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355`。
优化器/步数重置，sample_offset=0；四组之间不继承训练结果。

完整深度路径包含norm/projects/resize/scratch/proj，均训练；
v9本来已解冻这些层，本次新增的是恢复模块。只有无置信度监督的
`proj_conf` 继续冻结，confidence保留旧分支用于输出，不参与mask选样。
FastViT BN运行统计冻结、affine训练。六组参数总计 **964,859,065 trainable**，
与旧版相比只多新增上采样模块。

| 参数组 | LR | 参数量 |
|---|---:|---:|
| encoder | 1e-6 | 121,500,576 |
| adapter | 1e-5 | 1,579,008 |
| Ω aggregator | 2e-6 | 604,764,160 |
| camera | 5e-6 | 203,565,065 |
| DPT depth | 5e-6 | 32,326,672 |
| learned upsampler | 1e-5 | 1,123,584 |

单帧仍训练深度、梯度、相机/FOV和共同坐标点监督；
首帧规范坐标下的位姿不是跨帧恢复能力，不输出相对位姿的零值占位。
多帧保留现有深度/相机/梯度/点损失权重1/1/0.1/0.5；
当前点损失是共同坐标三维监督，不是新加入的跨帧对应损失。

## 数据准备：在线读取，共同子集

不改旧DL3DV源根，不添加WAI或新reader。原固定源清单5718 train /648 val。
路径中的480P不是可靠尺寸：本地旧审计记录的真实处理尺寸为335–571高、
604–1244宽；512×896按已有尺寸记录至少排除43场景（37 train/6 val）。
5681 train/642 val只是候选上限，最终数量以新审计为准。

输入recipe v3发布到独立 `dependencies/experiments/dl3dv_upsampling_v10`：

- 所有节点按场景分片检查每个候选帧的RGB/depth头部尺寸和相机，
  核对围绕主点的裁剪范围；不得放大不足尺寸的源图，也不临时换场景。
- 训练几何在固定抽查帧解码检查；随机低有效几何仍使用既有显式、
  有限次数的同场景重采样并留日志。这不宣称每帧像素内容已经全审。
- 任何尺寸排除均记录scene ID、原因和证据；网络/权限/解码错误不冒充排除。
  四组使用同一派生manifest，保留原train/val归属、frame IDs与来源SHA。
- 每个保留验证场景构建固定16帧锚点，LR的1/2/4/8/16帧窗口嵌套；
  HR只用相同锚点的1/2帧前缀。所有实际验证窗口在对应分辨率解码验证。
- 512×896与256×448长宽同比2倍，使用相同主点裁剪视场。
  新窗口SHA与旧v9不同，不能覆盖旧输入快照。
- 保存 `audit/resolution_audit.json`、原清单证据和7份窗口；
  所有文件、bundle及ready双份回读校验，节点会合后才训练。

首次逐帧元数据审计约数百万次小对象读取，可能需要数小时；
每节点默认8个worker，可按CPU/OBS能力设置 `INPUT_WORKERS`。
每个场景的元数据审计与窗口验证完成后，立即把带内容校验的回执双写到
`<input-root>/preparation-cache/<recipe SHA>/{metadata,windows}/<identity SHA>.json`。
即使最终ready尚未产生，换节点数、换本地缓存也能复用已完成场景；
单份有效回执可以修复损坏镜像，两份有效内容冲突则明确失败。
复用已完成输入快照时，各节点仍须确认两份ready、bundle和全部载荷SHA。
默认准备等待上限24小时，长CPU准备和节点等待均由每卡计算保活覆盖。
不需要从本地上传数据压缩包；RGB/depth持续在线读。
两份预训练基座和v8阶段权重仍使用已有OBS资产，本轮不新增外网模型下载。

本地真实FastViT/Ω基座已经通过严格加载与CPU前向：LR双帧、HR单帧/双帧
均输出正确尺寸且有限的深度和相机结果。该检查使用合成RGB，未加载本地不存在的
v8阶段资产；v8阶段键集合/新模块保留由回归测试覆盖，实际阶段SHA将在集群准备时核验。
这不替代910B训练、真实OBS或重建精度验收。
本地全回归342项测试和250项subtest通过；检查覆盖结构/梯度、初始化与精确恢复、
输入恢复/双写、1–16帧评价以及真实Bash启动路由。证据保存在D盘
`FVTR-Omega-assets/validation/upsampling-v10-20261023/`。

## 集群启动与恢复

所有节点在空闲checkout更新相同main提交。平台仍提供OUTPUT_URL和节点发现变量。
新结构改变科学源码SHA，**旧v9作业应留在其兼容提交，不能在新代码上假装精确续训**。
新实验使用唯一SUITE_ID：

```bash
SUITE_ID=upsampling_20261023_01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_upsampling_suite.sh
```

顺序 `lr2 → lr_multi → hr1 → hr2`，每组使用全部分配设备。
每组自动64步pilot → 检查 → 完整恢复至1000步 → 检查 → 恢复至6000步。
全部rank双写完成并通过节点交换后才进入下一组。
门槛检查各实际训练帧数、六组梯度、显存、数据等待、完整状态恢复、
每个配置验证协议的指标和双写。1000步相对第0步明显退化仍会阻止继续，
不自动改帧数、损失、学习率或放宽阈值。
新检查证明运行与恢复可继续，不等于证明达到论文精度。

独立跑一组或仅准备数据：

```bash
EXPERIMENT_ARM=lr2 RUN_NAME=dl3dv_upsampling_v10_lr2_trial01 \
CAMPAIGN_ID=upsampling_trial01 NNODES=3 NPROC_PER_NODE=8 AUTO_CONTINUE=1 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_upsampling_v10.sh

# 使用独立准备run，所有节点执行；不启动模型训练。
EXPERIMENT_ARM=lr2 TASK_MODE=prepare RUN_NAME=dl3dv_upsampling_v10_lr2_prepare01 \
CAMPAIGN_ID=upsampling_prepare01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_upsampling_v10.sh
```

中断后使用原SUITE_ID和实际失败组/阶段，例如：

```bash
SUITE_ID=upsampling_20261023_01 SUITE_START_ARM=lr_multi \
SUITE_START_STAGE=soak SUITE_RESUME=1 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_upsampling_suite.sh
```

pilot中断用 `SUITE_START_STAGE=pilot SUITE_RESUME=1`；
train要求已有1000步验收；verify只重验当前组结束状态。
不得在请求resume但无断点时静默fresh启动。
节点数可为其他实际分配值，但同一run精确恢复固定world size。

如果失败发生在首次输入准备、训练还没有开始，不设置训练RESUME=1；
所有节点改用同一个新的 `INPUT_ATTEMPT_ID=prep_retry02` 后重跑原命令。
此变量仅隔离本次准备的节点状态，避免上次failed标记抢先终止新尝试；
不改变训练campaign、数据配方或已完成审计回执。确实已有训练断点时才按上面的resume方式恢复。

## 保存、评价与对比

每组run名 `dl3dv_upsampling_v10_<ARM>_<SUITE_ID>`。结果仍写：

1. 本地 `/cache/yexiaoyu/fvtr_omega/runs/<RUN_NAME>/`；
2. 平台 `OUTPUT_URL/fvtr_omega/<RUN_NAME>/`；
3. 个人OBS `.../y50046448/fvtr_omega/runs/<RUN_NAME>/`。

保留run/contract、样本与拒绝记录、完整checkpoint、latest/best/final指针、
逐步metrics.jsonl、TensorBoard、dashboard、逐窗口评估和固定RGB/深度/点云预览。
场景预览NPZ保存全视图几何、K/pose，PNG最多展示部分视图，不能将PNG数量当输入帧数。
第0/1000/2000/…/6000步执行固定验证；checkpoint默认每1000步及阶段结束保存。
best按主协议AbsRel选取，跨组统一比较final6000，不混用不同断点的质量和速度。

指标包含AbsRel、δ1、相机/FOV、共同坐标点误差，以及2帧以上的相对位姿。
新增 `depth_log_gradient_mae` 与 `depth_edge_absrel`：
只使用两端均有效的相邻像素，不把无效mask边缘当几何边缘；
GT相邻log-depth差≥0.05定义边缘，记录有效相邻对/边缘像素数量；
无有效边缘时为null，不写成0。指标以有效数正确汇总。
监督仍是DL3DV伪标签，边缘指标的改善需结合固定图像人工检查。

不同帧数的样本有不同场景归一化尺度，所以主要比较同一帧数、同一窗口协议。
跨分辨率也必须核对共同manifest、frame IDs和裁剪视场。
HR/LR原生网格的边缘指标采样密度不同，应分别报告，不能当同尺度单因素分数。
历史v8图可辅助理解，但这轮论文对比使用新固定窗口重新评估。

训练DI保持stdout/JSONL/TensorBoard的 `DI_throughput`，
按实际帧数计算原始encoder patch tokens/s/NPU；它不是推理速度。
推理计时须另运行，包含新增恢复网络和完整几何输出：

```bash
EXPERIMENT_ARM=lr2 SOURCE_RUN_NAME=dl3dv_upsampling_v10_lr2_upsampling_20261023_01 \
RUN_NAME=measure_upsampling_lr2_01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/measure_upsampling_v10.sh
```

其余三组更改ARM、source和测量run名。默认final，20次warmup/100次同步计时，
保留逐rank原始时延、P50/P90、峰值显存、token数、模型身份和固定窗口质量。
计时输入驻设备，不含OBS/解码/传输；后台发布和保活不进入模型计时。
单帧没有相对位姿；测量2帧时所有模型均计算相同位姿指标，包括HR1训练模型。

将四份rank0的measurement.json放到可读位置后：

```bash
python /cache/yexiaoyu/FVTR-Omega/scripts/compare_upsampling.py \
  --input lr2=/path/lr2/measurement.json \
  --input lr_multi=/path/lr_multi/measurement.json \
  --input hr1=/path/hr1/measurement.json \
  --input hr2=/path/hr2/measurement.json \
  --output /cache/yexiaoyu/fvtr_omega/comparisons/upsampling_01
```

输出comparison.json/report.html。同分辨率对照严格核对测量协议；
跨分辨率是带明确输入规模的质量—时延总览，不标为同输入加速倍率。
训练suite自动跑四组，独立推理测量与汇总按上面入口另行执行。

## 下一阶段依据

先检查普通分辨率的边缘恢复与位姿是否一起改善，再判断HR增加像素是否值得成本。
若细节仍受S4压缩制约，再讨论S2/S3高分辨率特征支路；
若多帧收益不足，先诊断几何监督与交互，再考虑Scene Token/FVTR；
SP在单卡精度与模块成本清楚后单独验证。不能预先承诺本轮达到Ω/DA3或SOTA。
