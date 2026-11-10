# V17接手审查与验证记录

2026-11-10。用户确认另一位agent已经停止修改后，在原main工作区接手。
交付入口、架构和启动命令见[实验协议](EXPERIMENT_MAIN16_V17.md)。

## 审查结论

未提交草案已经有16帧图采样、全量覆盖报告、预算编排、SP通信/损失和两个新模块的基础，
但当时不能直接当作可运行完全体交付。以下问题已在本次合并前修正。

| 原问题 | 当前实现及意义 |
|---|---|
| SP汇集全部patch后，每卡重复完整Ω | Ω使用本地Q、全场景K/V；frame blocks、输出、MLP按owner计算，CameraHead只收集17prefix |
| Scene Token只接深度分支 | 独立8个Scene Token同时条件化Ω第4/11/17层及深度恢复；保留原全局attention以继承几何能力 |
| HR Memory在query前平均池化至8×8 | 64个learnable query直接读原生S2/S3所有空间位置，加入Fourier坐标；空间细节不提前被池化抹掉 |
| trainer还调用已移除的旧loss名字；capacity没接SP | 正式训练与容量测试都经过同一SP配置、全场景归一化和SP损失路径 |
| 每卡读取完整16帧再丢弃 | reader在下载RGB/深度前选出owner帧，保留全局ID、reference与原ordinal |
| 预算要求SP门槛但启动没运行门槛 | 启动自动执行真实权重SP1/SP2诊断、SP4/8真实Ω小block检查，再进入原生16帧容量测试 |
| fingerprint带inventory与不带inventory直接比较，导致误拒绝 | 身份比较统一sha/files/version；逐文件inventory仍保存供核查 |
| /dev/shm按每卡16帧估算；首次编译耗时外推全部训练 | 共享内存按本地2帧估算；预算使用常驻Adam后的第2/3更新，同时保留时间及显存余量 |
| 文档提SP推理但只自动跑SP1；SP8只选主协议 | 独立运行SP1的1/2/4/8/16帧、SP8的8/16帧；原始时间、各卡峰值与card-seconds保存 |
| 容量错误被末尾发布/清理异常掩盖 | 首次错误和rank/阶段/显存先落盘，次要清理错误另记 |

## 本地验证范围

全部大文件、pytest临时目录及日志位于D盘。环境为PyTorch2.7.1 CPU/Gloo，
没有910B/HCCL或当前OBS访问；以下结果不能代替设备容量或最终精度结果。

| 检查 | 实际覆盖 |
|---|---|
| SP1/2/4/8实际多进程 | 全局reference/尺度、全部loss、通信反向、DDP梯度、Adam、恢复；SP4双场景分别由rank0/4拥有reference |
| 真实Ω小block | frame/global/register、17prefix、重计算、两步Adam与两次梯度累积，对照未切分计算 |
| Scene/Memory | 原始输出零残差等价、第二步梯度进入所有query及S2/S3、跨帧信息进入几何注入、空间变化不会被旧平均池化抵消 |
| 实际模型参数布局 | meta-device构造完整Apple/Ω/DPT；10个优化器组，共967,037,369可训练参数；新增818,048参数 |
| 真实trainer SP2 | owner-only读、DDP bucket view、梯度累积、SP1验证；连续4步与2步后重新启动续训到4步的model/Adam/scheduler/RNG一致 |
| 容量流程SP1/SP2 | 三次完整更新、常驻Adam验证、实际本地保存/扰动/恢复；小模型真实双进程执行 |
| 设备门槛流程 | 用小模型执行trusted-four完整两步输出/梯度/Adam比较及保存恢复；完整父权重检查留在集群自动运行 |
| 编排/数据/测量 | Git Bash验证capacity先于全量输入、pilot自动续训、失败停止、固定旧锚点、16帧几何chunk、双写、最终两种SP测量 |

回归批次记录：启动/容量/longrun/report **46通过、7 subtests通过**；
旧多帧数据/深度恢复/测量 **62通过、36 subtests通过**；
最终测量协议 **19通过、7 subtests通过**；SP trainer与门槛流程各1通过。
这些批次有重叠，不相加作为独立测试数。另有模块、严格初始化及16帧几何回归。
Ruff F类检查、Bash语法和git diff空白检查通过。

## 集群验收及研究边界

新作业使用相同源码提交；全部64rank完成数值诊断与原生16帧容量测试后，自动封存预算、
分片准备数据、训练64步pilot、通过后续训至封存终点，最后生成review和两类独立测速。
旧world24断点仅作严格整模权重初始化；完整优化器恢复只属于本轮同契约run。

这次实现具备FastViT、可学习恢复、HR Memory、Scene Token和SP的实际训练路径，
仍需设备结果证明能够在预算内跑完及带来质量/时延收益。
Scene Token尚未取代Ω原19个global layers，流式cache和独立困难坐标query-depth头未启用。
后续应比较同输入、同输出任务的Ω/DA3，并做新模块消融与外部泛化；当前不能宣称SOTA。
