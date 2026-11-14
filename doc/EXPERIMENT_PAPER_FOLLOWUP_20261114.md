# 八节点＋三节点：正文证据优先的补实验

状态：2026-11-14，八节点两次启动先后停在输出挂载写入和SP角度指标检查，正式训练未开始；没有新增消融结果。用户可用时间不足三天。
不重跑已完成的 DINO、pool4、FastViT 控制或 final4096，不新增 seed。

## 资源与优先级

| 资源 | 默认顺序 | 科学问题 | 论文位置 |
|---|---|---|---|
| 八节点 / 64卡 | 去空间残差 → 去 Query 路径，各4096步 | 局部恢复是否弥补紧凑token造成的损失；query/context路径是否必要 | 核心模块表与边缘/点云定性优先正文 |
| 三节点 / 24卡 | DTU 固定4帧三模型 → 固定16帧三模型 | 当前适应后的模型能否迁移到另一场景域 | 4帧三模型表优先正文；16帧与完整扫描分数在补充 |
| 可选后续 | 单独去 Scene Context，各4096步 | 在HR Memory保留时Scene条件化是否贡献 | 完成且有解释力时进入正文模块表 |

完整版已有训练约17.4小时。两组等预算训练估计约35小时，加新策略SP检查、容量检查、评测约两天；
这是基于历史时长的安排，不是保证完成时间。不能通过缩短某个消融的步数与4096步完整版拼成等预算表。
默认只运行前两组；可选第三组不应消耗正文必需两组的时间。

## 八节点模块对照

固定 joint4 final1800 为父权重，SHA
`d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df`。
它与已完成main16的实际父权重相同；不自动选更新的joint8，更不从已经训练完的full4096移除模块继续训。
使用同一个已封存16帧manifest、固定窗口和记录SHA。输入内容1752×1168，网络padding1792×1216。
16帧、SP8、8个场景副本、累积4次，合计32场景/更新；seed3417、数据seed3419、4096步、原损失/LR/日程不变。

| mode | 移除的计算 | 保留 | 允许解释 |
|---|---|---|---|
| full（历史结果） | 无 | 完整网络 | 比较基准；显式full与原路径的前向、梯度和state CPU逐位一致 |
| no_spatial_recovery | S2/S3 late skip及S1/S2 detail residual | 可学习4倍上采样、DPT、HR Memory、Scene Context | 空间恢复路径整体的适应贡献，不能拆称某一单层贡献 |
| no_query_context | HR编码/解码与依赖它的Scene Context | 原Ω全局交互、可学习上采样、空间恢复 | 整条Query路径贡献，不能写成独立HR-only消融 |
| no_scene_context（可选） | Scene聚合及注入 | HR decoder仅读64个本帧memory；其它网络保留 | full对比它衡量Scene条件化；它对比no_query可衡量无Scene时HR贡献 |

完整模块仍按相同构造顺序存在于checkpoint。禁用路径不执行、参数被冻结且从优化器移除；
保留state用于严格继承和同初值，不把未用参数数当作推理计算量。初始化只允许声明的weights-only策略变化；
exact resume不放松，不能用一个变体的optimizer继续另一个变体。
去空间残差后coarse输出与depth一致，损失定义保持原样，避免同时改变监督产生第二因素。
这是共同预训练/适应父模型上的匹配重训，不是从零学习的模块消融；父模型此前已学过skip/detail须在论文说明。

准备只校验、拷贝已验收metadata和所用权重，不重算几何、不枚举窗口。
每个新策略仍执行自己的SP等价检查、3更新实际容量探针、64步真实pilot，再自动exact-resume到4096步。
CPU阶段所有卡由已有keepalive托管，释放完成才进入模型；每阶段日志、失败、模型和指标双写。
这些是运行保障，不是论文贡献。训练DI/吞吐仅保留平台监控。

训练沿用已验收的跨rank双目的地晋级检查；权重下载前先以小文件验证八节点均可读取两个输出根，
限时180秒（外层进程360秒）。若平台输出目录是各节点独立挂载，显式设置
`FVTR_SHARED_OUTPUT_ROOT=obs://<本次平台共享输出路径>`，不把另一份个人桶副本冒充平台副本。
独立测量和DTU汇总使用写入节点验证实际双副本后发布的共享owner完成证明，
不要求其它节点读取写入节点的本地挂载。仅补测量不会执行训练输出可见性预检。

独立推理沿用paper matrix相同48窗口、GT单尺度、首相机坐标和可见表面点云口径。
不能把旧target-normalized验证AbsRel直接并入新主表。不同硬件只比较质量，不能跨硬件声称加速。

## 三节点外域协议边界

已有DTU清单记录不等于完整性验收。先只检查22个测试scan实际选择的RGB、相机、GT表面、ObsMask/Plane与必要mask，
保存明确的缺失/不支持报告；数据通过后才能推理。无需下载完整训练库，不在本机访问内网OBS。
所有模型输入同一个原始RGB窗口，按各模型patch对齐padding后评分；不把GT位姿/深度喂入模型。
GT相机仅用于评测坐标/尺度对齐；表面距离以mm报告。固定4/16帧子集不冒充官方49帧协议。
不具备GT深度时只报告有真实依据的相机与表面指标，不生成假的depth指标。
DTU是本项目ScanNet++适应之外的评测，尚未审计每个基础模型的训练曝光，不能称三模型共同zero-shot。
OOM/缺失按真实状态保存，禁止偷偷缩小输入后仍标原生档。

## 正文与补充材料

正文保留已有原生分辨率主对比、核心分辨率趋势、encoder/token控制；
新结果优先补两个模块重训对照、一个外域三模型表、相同窗口的深度边界与点云定性。
有意义的负结果也进入对应论证，不能只挑最好窗口。
补充放全部分辨率/帧数/scan结果、相机及点云分项、更多定性、优化细节、SP硬件成本与失败容量档。
实验run ID、重试、输入回执与故障历史只留内部台账。
当前没有新的模块或DTU数值，论文不会写成已完成或补入预测数字。

## 原路径启动

两个独立平台作业，每个作业内所有节点使用同一命令。先在原checkout更新main，
不要在正在训练的进程中热更新源码。模型仍从既有dependencies/v1在线拉到集群缓存；
DA3在dependencies/v1/DA3。没有新增模型权重下载，也没有公网模型/源码访问。

八节点默认两组顺序执行，完成一组后测同48窗口，再开始下一组：

```bash
SUITE_ID=ablation_20261114_01 \
ABLATION_ATTEMPT_ID=ablation_20261114_01 \
ABLATION_PLAN=core START_STAGE=pilot RESUME=0 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_ablation_v19.sh
```

三节点先审计所用DTU文件，通过后自动按4帧、16帧分别跑Fovea3R/Ω/DA3：

```bash
CAMPAIGN_ID=dtu_20261114_01 \
DTU_ATTEMPT_ID=dtu_20261114_01 \
DTU_VIEWS="4 16" RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/evaluate_dtu_v20.sh
```

结果在owner的`fvtr_omega/runs/`及本次平台`OUTPUT_URL/fvtr_omega/`双写。
训练run为`scannetpp_ablation_v19_<mode>_<SUITE_ID>`；独立测量run为
`measure_ablation_v19_<mode>_<SUITE_ID>_<ABLATION_ATTEMPT_ID>`，关键结果`native16/cell.json`。
DTU run为`evaluate_dtu_v20_<CAMPAIGN_ID>`，`summary/<model>_<views>v.json`保存汇总，
逐scene保留预测、GT/预测点云、RGB/深度预览及其SHA；不具备GT depth时明确显示foreground mask。

若平台中断，保留SUITE_ID和原mode；新建ABLATION_ATTEMPT_ID，明确START_PHASE。
已通过64门禁后使用START_STAGE=train RESUME=1；pilot未完成则START_STAGE=pilot RESUME=1。
只补测量用START_STAGE=measure，且必须有本arm已完成final4096。
不得用RESUME=0重用已有训练run，不得换模式或更改训练日程后恢复旧optimizer。
DTU重启保留CAMPAIGN_ID、新DTU_ATTEMPT_ID、RESUME=1以校验复用已有审计和完整单元。

### 2026-11-14：首次预检在平台挂载上rename失败

日志发生在`check_ablation_storage`，尚未准备权重或启动训练。平台output挂载拒绝
`os.replace(.partial, final)`，不能据此判断OBS桶不可写。修复为/cache内原子生成JSON，
再走既有`Storage.copy`复制到两个目的地并SHA回读；未完成的同伴写入在原超时内等待。
本次保留SUITE_ID和RESUME=0，只换预检attempt。所有节点更新同一版main后重新提交：

```bash
SUITE_ID=ablation_20261114_01 \
ABLATION_ATTEMPT_ID=ablation_20261114_02 \
ABLATION_PLAN=core START_STAGE=pilot RESUME=0 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_ablation_v19.sh
```

保留旧launcher证据，不清理数据缓存；不修改模型、训练预算和科学恢复合同。

## 本地验证边界

### 2026-11-14：SP common-state step2的角度指标误差

attempt02的失败集中在node2/rank16–23，唯一列出的失败项是`camera_rotation_deg`：
9.522106°与9.526205°，相差0.004099°；原阈值0.001°。日志首部另一组rank的1540个梯度张量、
输出与状态通过，不能把它当作失败rank的完整报告；失败rank报告的比较错误只有这一项。
`frame_blocks.16`是forward trace的首个越界边界，不等于已证实的根因。

原指标用FP32 `2*acos(abs(dot(qp,qt)))`，近零角度的一帧可放大点积舍入误差，
即使整个4帧窗口平均误差约9.5°。CPU回归可复现这种机制；尚无该NPU样本的逐帧四元数，
因此不声称精确复现了这0.004099°。检查改为由同一预测和GT已有的稳定atan2参考帧均值与
其余帧均值加权恢复全窗口角度。保留原0.001°、两个分量检查及全部原始输出/loss/梯度/Adam检查；
旧acos值和差异完整写入诊断，NaN/Inf仍拒绝。生产loss/训练日志公式和历史论文数据不改。
gate升级v6、角度策略v2，旧回执不能充当本次通过证明。

在所有节点更新同一main后重新提交，原路径与两个消融的顺序不变：

```bash
SUITE_ID=ablation_20261114_01 \
ABLATION_ATTEMPT_ID=ablation_20261114_03 \
ABLATION_PLAN=core START_PHASE=no_spatial_recovery \
START_STAGE=pilot RESUME=0 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_ablation_v19.sh
```

旧目录只有launcher准备/检查证据，允许保留suite；若发现真实训练状态，fresh-run guard仍拒绝覆盖。
复用已封存输入/权重缓存，不重做几何审计，不重跑main16；新SP/容量检查通过后自动pilot64→4096→测量，
然后接续no_query_context。不可在运行进程中热更新。

本次本地验证：SP数值/梯度/Adam/真实双进程门禁生命周期106项通过；补充标量与旧回执拒绝
定向回归52项通过（其中包含前述测试的重跑，不累加为独立总数）；八节点启动Bash模拟38项、
15个subtests通过，fresh-run guard针对性测试通过。NPU/HCCL新验收仍待重启。

模型、初始化与推理回归198项通过；默认full与历史路径前向/梯度/state一致。
启动编排覆盖八节点Bash路由、断点接续、共享输出与双写完成证明，DTU协议23项测试通过。
另已检查Python编译、Bash语法和变更格式。实际NPU/HCCL等价、显存及OBS资产完整性，
由新实验启动时的有界检查验证；这些本地测试不等于集群已经跑通。
