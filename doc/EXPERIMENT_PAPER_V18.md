# 三节点论文补充实验 v18 — 2026-11-11

用户新增 **3 节点 / 24 张910B，约3–5天**，独立于八节点main16。
本轮补可归因的质量与速度证据，不重训已经完成的v16，也不占用八节点主实验。

2026-11-11更新：DINO native seed3407已完成2000步及独立测量，详见
[结果复盘](RESULT_PAPER_V18_DINO_NATIVE.md)。本次中断在历史native_joint8报告汇总，pool4尚未训练。
collector不再要求历史结果出现在本次作业的OUTPUT_URL；只有一份的历史结果显式标记待补副本，
不纳入对比表。当前phase双份验收、已有副本冲突拒绝和原全rank completion检查均保留。
三个节点必须等node0汇总双写完成或失败广播，不能提前进入下一组。

本次恢复命令（仅三节点更新；保持原checkout和入口）：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

SUITE_ID=paper_20261111_01 \
PAPER_ATTEMPT_ID=paper_20261111_collectfix_01 \
START_PHASE=control_dino_pool4_s3407 START_STAGE=pilot RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_paper_v18.sh
```

pool4目前只有launcher产物，因此可沿原run fresh启动；已有训练checkpoint时不能再照此RESUME=0。
保持默认MEASURE_ATTEMPT_ID=SUITE_ID。新的PAPER_ATTEMPT_ID用于准备和汇总同步，不重命名已完成run。
本次会先pool4，再FastViT，再第二seed三臂及Ω4/8；无需重训或重测已完成的DINO native。
历史缺副本须在论文总表验收前补齐：用原平台输出和owner两份证据重新汇总，不能复制数值冒充独立测量。
新版`collection_status.json`会区分missing_status/missing_document/incomplete/conflicting_copies，
保留每目标路径与文档SHA。历史内容确实冲突时仍会停止，不能用待补规则忽略。

启动修复：普通DL3DV三臂不能启用`consolidate_windows`，它在现有trainer中属于recovery/quality
专用合同；已移除误加选项，不通过添加`recovery_experiment=1`改变模型。逐rank窗口保存和独立测量汇总保留。
若因此在训练前退出，保持SUITE_ID，从失败的`control_*`阶段以`RESUME=0 START_STAGE=pilot`重启，
更换PAPER_ATTEMPT_ID。默认首个控制阶段为`control_dino_native_s3407`；不重跑已完成的原生测量。

| 顺序 | 实验 | 固定条件 | 要回答的问题 |
|---|---|---|---|
| 1 | joint8 final2000、joint4 final1800 重测 | 原生ScanNet++，固定1/2/4/8帧窗口，SP1 | 补齐八帧推理速度，与四帧阶段同口径比较 |
| 2 | 原版Ω，原生1/2帧 | 相同窗口、硬件、精度和几何输出 | 质量—速度主表 |
| 3 | DINO native / DINO pool4 / FastViTHD S4，seed3407 | 已验收DL3DV全量目录，256×448，双帧，各2000更新 | 区分压缩与encoder迁移代价 |
| 4 | 同三臂，seed3408 | 每个seed内同样本流、预算、后端初始化和LR | 检查结果方向是否稳定 |
| 5 | 原版Ω，原生4/8帧 | 不缩图/降帧 | 高帧数质量、时延、显存，或明确设备OOM证据 |

一个作业自动顺序执行，每阶段使用全部分配。3–5天是资源窗口，不是保证完工时长；
实际耗时受在线IO、验证和权重发布影响。默认两个完整seed组，可显式`PAPER_SEEDS=1`先完成首组。
DL3DV随机2000步并不等于遍历每个场景；ScanNet++和DL3DV必须分表。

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

固定2帧、每卡1场景、accum1，24卡即24场景/48图像每更新。每臂2000更新=名义96,000训练图像，六臂576,000。
warmup100，step0/64及每500步验证，每500步保存。encoder LR1e-6、aggregator2e-6、camera/depth5e-6，
新adapter/upsampler1e-5；相同组的LR一致。以final2000作为主对比，best留档，不能跨模型挑不同步数。
两seed同时改变采样与新参数初始化，固定验证窗口不变；两个seed不足以证明高置信度显著性。

## 启动

只在新三节点分配中更新正常checkout。八节点活动作业保留其已启动源码；本次新增模型选项
改变科学源码指纹，不能拿新代码精确恢复旧训练run。

```bash
cd /cache/yexiaoyu/FVTR-Omega
git pull --ff-only origin main

SUITE_ID=paper_20261111_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_paper_v18.sh
```

每节点同一命令，沿用平台VC_TASK_INDEX/VC_WORKER_HOSTS/OUTPUT_URL。入口路径和拉代码流程不变。
输入按`fvtr.experiments.paper_v18.INPUTS`固定的bundle/manifest/window SHA读取，**不重审计、重建窗口或导出旧阶段**。
已有字节校验后复用，RGB/深度仍在线读。依赖沿用`fvtr_omega/dependencies/v1`，没有新在线预训练模型下载。
输入缓存`/cache/yexiaoyu/fvtr_omega/paper-inputs/v18`；权重缓存位于runs下`.paper-inference-cache`。
六个run及本地checkpoint会用数百GiB；60GiB剩余空间保护保留，不删除其他实验腾空间。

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
START_PHASE=control_dino_pool4_s3407 START_STAGE=train RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_paper_v18.sh
```

尚未通过64步时用`START_STAGE=pilot RESUME=1`。无checkpoint不能冒充resume；旧run不能以RESUME=0覆盖。
新平台分配的准备同步ID默认包含新master地址；同分配重试另给新`PAPER_ATTEMPT_ID`，拒用自己的旧ready。
测量已经写过目录时，用独立测量ID补测，训练run身份不变；例如只补pool4：

```bash
SUITE_ID=paper_20261111_01 MEASURE_ATTEMPT_ID=paper_measure_retry01 \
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

主实验Scene Token/High-Res Memory还需要成功设备门禁、实际训练和同父权重同预算消融。
目前两个新分支绑定，Ω19个dense global仍保留；不能称最终稀疏注意力加速，也不能把条件化收益当作通信减少。
DA3、外部官方pose AUC/重建F-score、上游训练场景重叠审计和含输入传输的端到端测速尚未由本suite完成。
本轮期待得到可解释的精度—速度证据，具体增益由实测决定，不承诺SOTA。

本地完整Apple/Ω基座CPU前向与optimizer分组通过：native1,143,810,073、pool4 1,144,933,657、FastViT964,859,065可训练参数。
64×128双帧输出尺寸正确、深度有限；另覆盖恢复梯度/同seed一致性、fresh-base三次Adam与保存恢复、
旧native数值兼容、固定快照、准备同步、发布和OOM分类、实际shell自动接续/失败/补测。
本机无910B/OBS访问，这些不代表原生设备容量、HCCL或集群运行成功。
