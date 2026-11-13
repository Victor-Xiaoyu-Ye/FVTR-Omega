# 三节点论文补充实验 v18 — 更新于2026-11-13

## 当前分工：三节点补FastViT，八节点做最终模型矩阵

main16 final4096已完成。八节点现安排独立的final4096/Ω/DA3多分辨率、多帧评测，
见[最终评测矩阵](EXPERIMENT_PAPER_MATRIX.md)。三节点再次空闲时，优先补齐当前导出仍缺失的
FastViT同预算控制，不在本作业自动追加旧native/Ω评测。

```bash
SUITE_ID=paper_20261111_02 \
PAPER_PLAN=controls_followup PAPER_SEEDS=1 PAPER_REUSE_POOL4=1 \
PAPER_ATTEMPT_ID=paper_20261113_fastvit_01 \
MEASURE_ATTEMPT_ID=paper_20261113_fastvit_01 \
START_PHASE=control_fastvit_s4_s3407 END_PHASE=control_fastvit_s4_s3407 \
START_STAGE=pilot RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_paper_v18.sh
```

沿用原checkout拉取main。该命令复用已审阅的DINO native/pool4证据，仅新训FastViT：
DL3DV、256×448、双帧、seed3407、2000更新；64步检查通过后自动续训并独立评测2/8帧。
报告会生成完整三臂归因表；设备型号不一致时只比较质量，时延倍率保持待补。
无需DA3权重，也不重审计源数据。`END_PHASE`限制本次请求范围，总suite的其他phase显示pending
是预期行为，不代表本次FastViT训练失败。此fresh命令基于当前导出中FastViT尚未启动的证据；
若同run已实际产生checkpoint，应按下文恢复规则处理，不能覆盖。

后续论文优先级仍为Scene/Memory/局部恢复的同父权重、同训练预算消融。
单纯在final4096推理时关闭分支只证明依赖程度，不能代替重训消融；不新增seed对照。

## 最新复盘与续跑：pool4完成，汇总设备型号不一致

实际作业SUITE_ID为`paper_20261111_02`。pool4已经完成连续2000步、独立2/8帧评测、
24rank完成/发布及3launcher成功退出。见[结果](RESULT_PAPER_V18_POOL4.md)。
最终collector把本次全24张910B2与历史DINO的16张910B1+8张910B2混合测速比较，严格检查拒绝；
这不是训练失败。FastViT及后续阶段没有启动，不能称整个suite完成。

新汇总将设备型号差异与科学协议错误分开：只有device_name差异允许生成质量表，时延/显存/倍率
留空并标记`incompatible_hardware`。设备类型、软件、精度、窗口、任务及质量口径仍必须一致。
同一张表内部全rank环境完全相同的模型另有严格timing_groups，不挑选rank、不生成跨硬件倍率。
当前阶段完整发布/节点同步保持；历史证据严格按SHA和全部完成回执复用。

下列命令仅在三节点新作业更新代码后执行；八节点活动作业源码保持。
两份已完成控制证据复用，模型只训练FastViT，随后测joint8/joint4和Ω1/2/4/8：

```bash
SUITE_ID=paper_20261111_02 \
PAPER_PLAN=controls_followup PAPER_SEEDS=1 PAPER_REUSE_POOL4=1 \
PAPER_ATTEMPT_ID=paper_20261113_remaining_01 \
MEASURE_ATTEMPT_ID=paper_20261113_remaining_01 \
START_PHASE=control_fastvit_s4_s3407 START_STAGE=pilot RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_paper_v18.sh
```

`PAPER_REUSE_POOL4=1`只允许本次已审核suite及pool4之后的阶段，不能覆盖pool4或套用别的suite。
GPU工作前核对pool4测量SHA `2cffb58a087234f8e45befeaf13520ecb1019026f20191e991cf7a1a80b50cfc`
及24rank/3node证据，和DINO一样双写小history证据包；不重训、不重测，不复制checkpoint/PLY。
新输出目录不会天然含有旧pool4，不能通过跳过双写或把一份旧run当新完成来处理。
`suite.status`表示阶段完成范围；`comparison_status`/`pending_timing_comparisons`另外标记待补的同硬件测速。
下方2026-11-12的pool4未训练状态及命令保留为历史，不用于本次重启。

用户新增 **3 节点 / 24 张910B，约3–5天**，独立于八节点main16。
本轮补可归因的质量与速度证据，不重训已经完成的v16，也不占用八节点主实验。

用户最新决定：**只用seed3407，不做seed对照，不重训或重测已完成的DINO native**。
DINO native已完成2000步及独立测量，详见[结果复盘](RESULT_PAPER_V18_DINO_NATIVE.md)。
当前导出的pool4只有launcher产物，没有训练checkpoint；本轮先补pool4和FastViT，再补现阶段可做的同条件原生测量。
`PAPER_PLAN=controls_followup`明确排序，避免从旧序列中段接续时漏掉前面的joint4/joint8和Ω单、双帧。
入口默认`PAPER_SEEDS=1`，本补齐计划拒绝第二seed。旧两seed计划已被本决定取代。

本次恢复命令（仅三节点更新；保持原checkout和入口）：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

SUITE_ID=paper_20261111_01 \
PAPER_PLAN=controls_followup PAPER_SEEDS=1 \
PAPER_ATTEMPT_ID=paper_20261112_controls_01 \
MEASURE_ATTEMPT_ID=paper_20261112_controls_01 \
START_PHASE=control_dino_pool4_s3407 START_STAGE=pilot RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_paper_v18.sh
```

pool4目前只有launcher产物，因此可沿原run fresh启动；已有训练checkpoint时不能再照此RESUME=0。
`SUITE_ID`保持原训练身份；新的`PAPER_ATTEMPT_ID`用于准备/汇总同步，新的`MEASURE_ATTEMPT_ID`
用于本轮独立测量目录，避免覆盖已有测量。后续重启同步attempt必须换新，不能重复使用旧ready。

GPU训练前先复用DINO证据：从owner目录读取原始measurement及24个rank的完成/发布回执、3个launcher退出记录，
核对final2000身份及已审阅的measurement原始SHA：
`c9e2418682a9a99dd8598c69867a67ef7db0ebcdf349b9526f2bd6168722fbce`。
小JSON证据包双写到总报告的`history/control_dino_native_s3407/`；不下载checkpoint/PLY，不创建新的DINO测量完成回执。
原平台OBS URI在导出中不可知，因此这里明确是**原测量证据复用**，保留原时间、硬件和来源，
本次双写的是复用证据包，不能描述为本次作业重新计时或重新验证了旧平台副本。
三臂汇总仍逐项检查窗口、硬件、软件、精度和输出协议；不一致则拒绝生成比较。
本队列固定3节点×8卡及每进程4个测速CPU线程，与历史DINO口径一致；pool4完成后即生成两臂表，FastViT完成后扩为三臂。
当前阶段全rank双写验收及冲突拒绝保持，三个节点等汇总成功/失败广播后才进入下一组。

启动修复：普通DL3DV三臂不能启用`consolidate_windows`，它在现有trainer中属于recovery/quality
专用合同；已移除误加选项，不通过添加`recovery_experiment=1`改变模型。逐rank窗口保存和独立测量汇总保留。
若因此在训练前退出，保持SUITE_ID，从失败的`control_*`阶段以`RESUME=0 START_STAGE=pilot`重启，
更换PAPER_ATTEMPT_ID。本补齐计划首个控制阶段为`control_dino_pool4_s3407`。

| 顺序 | 实验 | 固定条件 | 要回答的问题 |
|---|---|---|---|
| 0 | 复用DINO native final2000证据 | 原seed3407、原始测量SHA及完成回执 | 保留未压缩参考，不重新运行模型 |
| 1 | DINO pool4，seed3407 | DL3DV，256×448，双帧，2000更新 | 与原DINO对照压缩及恢复的影响 |
| 2 | FastViTHD S4，seed3407 | 与pool4同数据、预算、后端token及恢复模块 | 同token预算下encoder迁移的影响 |
| 3 | joint8 final2000 → joint4 final1800，仅测量 | 原生ScanNet++，固定1/2/4/8帧窗口，SP1 | 当前模型的同口径质量、时延和显存 |
| 4 | 原版Ω，依次1 → 2 → 4 → 8帧，仅测量 | 相同窗口、分辨率、硬件、精度和输出 | 当前质量—速度对照；容量不足保留真实OOM证据 |

一个作业自动顺序执行，每阶段使用全部分配。3–5天是资源窗口，不是保证完工时长；
实际耗时受在线IO、验证和权重发布影响。本轮新增两个训练臂，其余阶段只测量已有权重。
DL3DV随机2000步并不等于遍历每个场景；ScanNet++和DL3DV必须分表。
16帧最重要的同条件最终比较等main16训练完成、checkpoint及完成证据验收后再接入，不在本队列中等待或使用未完成权重。

## 三臂协议

| 模型 | Encoder patch/帧 | Ω patch/帧 | 深度恢复 | 初始化 |
|---|---:|---:|---|---|
| DINO native | 448 | 448 | 原生可学习DPT | 官方Ω基座 |
| DINO pool4 | 448 | 28 | 可学习PixelShuffle×4 + 完整DPT | 同一Ω；额外恢复模块 |
| FastViTHD S4 | 28 | 28 | 与pool4相同的恢复模块 + 完整DPT | 官方Apple + 同一Ω；新增adapter |

旧pool4的双线性深度插值不用于本轮。两种压缩模型都在DPT特征上学习恢复，先恢复再深度投影；
`depth_upsampler_seed`固定新模块的全部初始化，避免不同encoder构造消耗RNG造成隐藏差别。
恢复模块均1,123,584参数。旧配置没有此字段时保留其原始初始化和插值语义。
全部encoder、Ω、camera与DPT联合训练；无confidence监督，projection仍冻结。没有v8/v16热启动。

native→pool4估计“网格压缩及配套恢复”的影响，也改变Ω位置网格与解码输入；
pool4→FastViT估计同后端token预算的实用encoder迁移，仍包含adapter及预训练差异，不是完全独立因子。
DINO池化并不减少其encoder计算。patch压缩16倍不等于速度或总token减少16倍：
每帧仍17prefix，低分辨率总token465→45，原生8512→532patch、总token8529→549。

固定2帧、每卡1场景、accum1，24卡即24场景/48图像每更新。每臂2000更新=名义96,000训练图像；
本轮两臂共192,000，连同已完成DINO的三臂总预算为288,000。
warmup100，step0/64及每500步验证，每500步保存。encoder LR1e-6、aggregator2e-6、camera/depth5e-6，
新adapter/upsampler1e-5；相同组的LR一致。以final2000作为主对比，best留档，不能跨模型挑不同步数。
三臂使用同一seed3407和固定验证窗口。本轮不评估seed方差，不据单seed结果宣称统计稳定性。

## 启动

只在新三节点分配中更新正常checkout，使用本文顶部完整命令。八节点活动作业保留其已启动源码；
本次补齐只调整编排和证据复用，不修改模型/优化器/科学配置。旧run精确resume仍须符合原科学契约。

每节点同一命令，沿用平台VC_TASK_INDEX/VC_WORKER_HOSTS/OUTPUT_URL。入口路径和拉代码流程不变。
输入按`fvtr.experiments.paper_v18.INPUTS`固定的bundle/manifest/window SHA读取，**不重审计、重建窗口或导出旧阶段**。
已有字节校验后复用，RGB/深度仍在线读。依赖沿用`fvtr_omega/dependencies/v1`，没有新在线预训练模型下载。
输入缓存`/cache/yexiaoyu/fvtr_omega/paper-inputs/v18`；权重缓存位于runs下`.paper-inference-cache`。
两个新训练run及本地checkpoint仍需预留空间；60GiB剩余空间保护保留，不删除其他实验腾空间。

joint4 SHA：`d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df`，final1800。
joint8 SHA：`77969e4fab7922b814086590f5a79b7438291908e9e885c950c9aec513c71cc9`，final2000。
集群核对步数、完整文件SHA和strict模型策略；不重训这两个源。

每个新训练臂：3次完整合成容量更新（Adam常驻、2/8帧验证、保存恢复）→真实64步→自动精确续训2000
→全rank/节点双写完成→独立质量与计时。64步通过后无人工暂停。
全节点完成各自准备后才进入torchrun，避免下载慢的节点令其他节点rendezvous超时。
所有CPU阶段计算保活，模型运行前停止并等待释放；临时容量大文件不发布，JSON证据仍发布。

## 恢复与补测

训练中断且已有64步门禁，保持SUITE_ID：

```bash
SUITE_ID=paper_20261111_01 \
PAPER_PLAN=controls_followup PAPER_SEEDS=1 \
PAPER_ATTEMPT_ID=paper_20261112_controls_retry01 \
MEASURE_ATTEMPT_ID=paper_20261112_controls_01 \
START_PHASE=control_dino_pool4_s3407 START_STAGE=train RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_paper_v18.sh
```

尚未通过64步时用`START_STAGE=pilot RESUME=1`。无checkpoint不能冒充resume；旧run不能以RESUME=0覆盖。
新平台分配的准备同步ID默认包含新master地址；同分配重试另给新`PAPER_ATTEMPT_ID`，拒用自己的旧ready。
测量已经写过目录时，用独立测量ID补测，训练run身份不变；例如只补pool4：

```bash
SUITE_ID=paper_20261111_01 MEASURE_ATTEMPT_ID=paper_measure_retry01 \
PAPER_PLAN=controls_followup PAPER_SEEDS=1 \
PAPER_ATTEMPT_ID=paper_measure_retry01 \
START_PHASE=control_dino_pool4_s3407 END_PHASE=control_dino_pool4_s3407 \
START_STAGE=measure RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_paper_v18.sh
```

补测仍强制final2000。新的测量ID产生独立部分报告，不假装其他模型已用同一轮硬件重新测量。
不提供自动删输出/静默fresh模式。END_PHASE只控制请求区间，部分区间完成不等于整个suite完成。

## 产物与口径

输出同时写`${OUTPUT_URL}/fvtr_omega/`和`${OWNER_ROOT}/fvtr_omega/runs/`。
训练run：`paper_v18_control_<arm>_s<seed>_<SUITE_ID>`；
测量run：`measure_paper_v18_<phase>_<MEASURE_ATTEMPT_ID>`（测量ID默认等于suite）。
总报告：`paper_suite_v18_<SUITE_ID>/report/<MEASURE_ATTEMPT_ID>/report.html`，每阶段刷新部分报告与suite.json。

- 训练保留contract/settings、各组梯度/LR、DI_throughput、读取耗时/字节、显存、TB与dashboard。
- 质量记录AbsRel/δ1、GT边缘AbsRel、log-gradient误差、相对旋转/平移、场景点误差；单帧不制造相对位姿。
- samples及所属worker目录保留RGB/GT/预测深度、全视图NPZ、预测/GT PLY；evaluations保留完整逐窗口记录。
- 同3个窗口×24个独立副本、20次warmup+100次同步计时；保存原始时延/P50/P90、显存、原始encoder/backend/prefix token。
  包含驻设备RGB到depth/camera/全图FP32 points，排除IO、H2D、评估及发布。是单场景时延，不是24卡SP加速。
- 比较器拒绝窗口、硬件、精度、输出不一致。DI使用encoder原始patch，DINO pool4为448而FastViT为28，不能直接当速度比较。

原版Ω各帧数独立进程，只有明确设备OOM可写capacity_limit.json并在全rank双写后继续；
不缩图、不伪造分数或时延。IO/HCCL/维度/发布错误仍终止，训练与我们的模型不适用该可选规则。
预训练Ω与微调模型的数据暴露不同，不叫同预算因果对照；由DL3DV三臂回答后者。

## 后续缺口与验收边界

主实验Scene Token/High-Res Memory的SP及容量检查已有通过证据，但实际16帧训练、质量收益及同父权重同预算消融仍待完成。
目前两个新分支绑定，Ω19个dense global仍保留；不能称最终稀疏注意力加速，也不能把条件化收益当作通信减少。
DA3、外部官方pose AUC/重建F-score、上游训练场景重叠审计和含输入传输的端到端测速尚未由本suite完成。
本轮期待得到可解释的精度—速度证据，具体增益由实测决定，不承诺SOTA。

本地完整Apple/Ω基座CPU前向与optimizer分组通过：native1,143,810,073、pool4 1,144,933,657、FastViT964,859,065可训练参数。
64×128双帧输出尺寸正确、深度有限；另覆盖恢复梯度/同seed一致性、fresh-base三次Adam与保存恢复、
旧native数值兼容、固定快照、准备同步、发布和OOM分类、实际shell自动接续/失败/补测。
本机无910B/OBS访问，这些不代表原生设备容量、HCCL或集群运行成功。
