# v9：完整几何链路联合微调与分阶段验收

联合微调现属于main训练主线，最初在`feature/longrun-v9`隔离开发；旧HR/Scene Token/SP等研究原型没有整体合并。2026-10-19执行顺序明确为：固定旧DL3DV先联合适应，再做fresh-base encoder/token对照与精度—推理速度比较，结果后再决定新模块。本阶段不增加数据。2026-10-08已取消十五天空闲假设，仍默认只做64步检查。见[加速基线协议](ACCELERATION_BASELINE.md)与[研究计划](LONGRUN_RESEARCH_PLAN.md)；本文件不代表已在910B验收或提交作业。

## 本轮训练什么

从v8 **best/step5750** 初始化，固定SHA `706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355`；保留源阶段已训练的全部adapter/Ω参数与缓冲区，其余参数使用同一份官方Apple/Ω基座。训练数据仍为已跑通的旧DL3DV，5718个训练场景、648个验证场景；不依赖未补齐的新WAI副本。

| 项目 | v9 |
|---|---|
| 模型 | 官方FastViTHD→adapter→完整24对Ω blocks→camera/depth heads |
| 解冻 | encoder、adapter、整个Ω聚合器和camera/depth；共963,735,481参数 |
| 冻结 | BN运行统计、无监督的confidence projection；BN affine仍训练 |
| 训练窗口 | 256×448，2/4/8/16帧，原eligible_by_views采样，SP=1 |
| 损失 | depth/camera/gradient/point=1/1/.1/.5，与v8相同 |
| 学习率 | encoder 1e-6；aggregator 2e-6；camera/depth 5e-6；adapter 1e-5 |
| 调度 | 6,000步上限、300步warmup；整个pilot/soak/长段使用同一调度 |
| 数据流 | sample_offset=258000，接续v8 step5750；24rank时完整跑完时新增144,000个窗口 |
| 精度/加载 | BF16、activation checkpointing、每rank 1场景、4个spawn worker、2次预取 |
| 验证 | 原固定2帧2592窗口、8帧1296窗口，step0和每1000步完整评估 |
| 保存 | 每1000步及暂停时完整断点；两输出独立发布、完整SHA验证 |

这是完整几何链路联合适应，**HR Memory、FVTR attention改序、Scene Token、SP和推理cache仍关闭**。已有原型保留独立，当前不以补齐参考repo或打开所有模块为目标。

普通分辨率v9检查已有压缩模型能否通过端到端适应恢复重建质量，必须同时看深度、相机和共同坐标点。它继承v8训练历史，不能单独区分encoder迁移和token压缩。后续三个fresh-base控制组与独立推理计时见[加速基线协议](ACCELERATION_BASELINE.md)；同样不增加数据。新的结构或数据配置不能直接resume v9。

## 一次只执行一个阶段

分配到的节点运行同一入口，按以下顺序逐次启动；每次返回后先检查结果，不会自动进入下一阶段：

1. 分片准备输入、固定源checkpoint导出、双写回读；所有节点每卡运行真实计算保活。
2. **64步pilot**：完整step0验证，覆盖全部四个帧数、实际反向和Adam状态分配；停止并保存。
3. 检查两个目标、全部rank状态、指标、显存、参数梯度和checkpoint身份。默认入口到此结束。
4. 显式设置 `START_STAGE=soak` 后，新torchrun进程从同一个SHA恢复optimizer/scheduler/RNG/sample stream，运行到 **1000步**，完成2帧/8帧验证并停止。
5. 检查指标与耗时后，再决定是否显式使用 `START_STAGE=train` 完成6000步。1000步检查通过也会停下，不自动长训。

固定工程晋级门槛：所有rank已暂停于相同步数并双写完成、训练历史连续且有限、全部帧数已运行、每个优化器组有非零有限梯度、峰值reserved显存不超过实际设备容量85%。1000步另外要求后期总体数据等待占比≤70%，2帧和8帧的AbsRel/相对旋转/共同坐标点L1均未比step0恶化超过10%，剩余时间仍按加载/验证/发布开销并留25%余量估算，但只供决策参考，不再设置九天时限。

这些门槛只判断是否值得开始长跑，不证明达到论文目标或充分收敛。若未通过，保存报告后失败退出，不减帧、不降精度、不跳坏数据、不自动改LR。64/1000正常退出与重启可检查恢复链路，**不等于异常进程被杀后的HCCL容错验收**；本入口没有开启未验证的torchrun自动重启。框架层支持全rank汇总elastic重启标记后统一恢复，但生产开启前仍需独立故障注入。

## 集群启动

用户已授权自动检查后继续：单组命令增加`AUTO_CONTINUE=1`即可依次执行64→1000→6000，不再等待人工；默认未设置时仍保留下面的分阶段方式。`scripts/cluster/train_acceleration_suite.sh`会先完成v9再自动运行三个fresh-base控制，详见[加速基线协议](ACCELERATION_BASELINE.md)。自动续训仍执行原检查和完整断点恢复，失败才停止，不跳过检查。

所有实际分配节点都使用相同代码commit、RUN_NAME、CAMPAIGN_ID和配置。节点数可以改变，但新拓扑应使用新实验名；同一断点的精确resume仍要求world size不变。CAMPAIGN_ID必须在节点间一致，用于本次准备和晋级交换；不要并发向同一个RUN_NAME启动两个作业。

下面保留默认run名称示例；本轮首次使用main新代码时建议`RUN_NAME=dl3dv_joint_v9_20261019`，避开旧同名目录残留，后续测量SOURCE_RUN_NAME保持一致。完整推荐命令见[加速基线协议](ACCELERATION_BASELINE.md)。新代码新实验不能伪装成旧科学源码契约的精确续训；已有断点继续时需保留其完整契约。

```bash
git -C /cache/yexiaoyu/FVTR-Omega fetch origin
git -C /cache/yexiaoyu/FVTR-Omega switch main
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

CAMPAIGN_ID=dl3dv_joint_v9_20261019_01 \
RUN_NAME=dl3dv_joint_v9 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_joint_v9.sh
```

NNODES默认从平台VC_WORKER_NUM读取，未提供时为1；实际卡数可显式设置NPROC_PER_NODE。平台继续提供OUTPUT_URL、VC_TASK_INDEX/VC_WORKER_HOSTS等；无需本机上传输入包，无额外预训练模型下载。准备阶段从已有v1依赖和v8权重生成独立 `dependencies/experiments/dl3dv_joint_v9`。

显存容量未假定为64GB：实际每卡资源和最坏16帧反向由pilot验证。若32GB卡不能满足门槛，需要另立更小窗口/累积配置与新RUN_NAME；不得在当前断点上悄悄修改。

全状态断点估算约11.6GB（不计小量元数据），6000步每1000保存一次，加初始及两个暂停点，两份远端各预留约105GB预算，最终以实际大小为准。远端历史不删除。本地只清理本run登记且两份SHA/回执均通过的历史断点，保留最近3份、选模别名及其必要引用；不是只剩3个文件。按最大引用/在途/恢复余量估算，rank0节点启动时需约130GiB额外空闲，其他节点至少60GiB；实际资源检查会报告精确要求。所有节点还检查最大帧数×本地卡数×预取对应的 `/dev/shm`。

## 恢复与故障处理

- rank0只选择一次checkpoint pointer，全rank固定同一step/SHA/contract；镜像只能补同一内容，不能让部分rank回退。
- 每节点local_rank0下载一次到 `.checkpoint-cache/<SHA>.pt`；下载时所有rank每5秒进行进度共识，避免健康的大文件下载独占HCCL的10分钟等待。其它rank读取节点本地缓存，仍验证完整SHA；缓存不发布，旧下载副本在安全的新阶段清理。
- 冷恢复历史best/best_pose也由CPU后台下载、全部rank短轮询等待；若选模对象就是latest，优先复用已校验的节点缓存。不会让其它rank提前进入DDP初始化等待大文件传输。
- 全rank每步检查其Publisher健康；上传长期无进展/失败超过1800秒则共同失败。关闭等待也有总期限，超时不能宣称双写成功。
- 每个对象有界同键重试；训练DataLoader 300秒timeout，任何rank读取失败先传播给全部rank再进入下一次forward。几何采样沿用最多16次同场景确定性重采样；解码、缺文件、SE3或其他错误不替换样本。
- 准备与晋级等待由统一CPU作业监督器维持每卡计算；正式训练前释放，保活不计入DI。
- v7科学恢复契约包括模型、数据采样、损失、优化器、trainer/evaluation/runtime源文件身份；完整代码树SHA另外跨rank核对并审计。IO/launcher应急修复不自动改变科学契约，但需测试后全部节点使用同一新版本。不要在正在运行的checkout执行git pull；模型/采样/训练数学变更须新实验或明确迁移方案。

经确认继续6000步或1000步之后中断时，使用原CAMPAIGN_ID验证已通过的全节点soak记录后继续：

```bash
CAMPAIGN_ID=dl3dv_joint_v9_20261019_01 \
RUN_NAME=dl3dv_joint_v9 START_STAGE=train NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_joint_v9.sh
```

检查64步结果后决定继续，或soak未完成时，使用 `START_STAGE=soak`；它仍需通过1000步门槛。已经到1000步但晋级检查遇临时I/O失败时，重复soak只恢复/发布当前状态，不多消耗一个update。64步之前尚未完成pilot的失败需查看真实原因，不使用 `START_STAGE=train` 绕过验收。

pilot期间中断或64步验收遇临时I/O失败，修复原因后用同一RUN_NAME/CAMPAIGN_ID，加 `START_STAGE=pilot RESUME=1` 重试；已到64步时只恢复/发布并重验，不多跑一步。没有有效完整断点时明确报错，不回退为新训练。

用户平台已明确利用率低于2%持续两小时回收；保活使用持续同步GEMM并记录npu-smi，但实际910B利用率仍需查看本次日志。CPU测试无法保证平台一定判定为活跃。

## 结果位置与检查范围

结果双写当前OUTPUT_URL和 `obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/dl3dv_joint_v9/`。保留metrics.jsonl、TB、dashboard.html、固定窗口逐rank指标、场景PNG/NPZ/PLY、trainability/resources/source审计、选模别名与恢复回执。晋级报告位于 `launcher/node*/gate-<campaign>-<step>-<attempt>/gate.json`；全节点共识位于 `launcher/campaign/<campaign>/step64|step1000/node*.json`。

DI仍为真实encoder patch tokens/s/npu，不包含额外倍数；高分辨率实验需另报memory/总attention token数量。发布SHA额外读取和完整验证消耗必须计入预算，DI不代表推理速度。

已完成官方权重2帧256×448 CPU FP32前反向，所有trainable参数有有限梯度，132个BN buffer不变；详见 [模型检查](JOINT_FINETUNE_CHECK.md)。本地回归结果在PROJECT_CONTEXT记录。未声称通过真实24卡BF16/HCCL/MoXing/16帧显存检查，未从本机提交集群任务。旧DL3DV全量目录审计和历史训练成功也不能保证未采样帧永远无解码/网络故障。

v9全链路权重不能用旧的partial-only stage导出器当作下一阶段输入；进入HR前需扩展完整科学状态的阶段导出协议，并覆盖所有已微调encoder/head参数，不能丢回原基座。
