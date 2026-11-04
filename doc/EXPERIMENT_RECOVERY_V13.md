# v13 恢复路径实验设计

状态：2026-11-04，**两组各1000步结果及独立推理测量已完成，本地复算与suite一致**。
见[结果复盘](RESULT_RECOVERY_V13.md)：pyramid对late双帧深度误差降低1.43%、边缘降低0.31%，延迟增加19.04%；
旁路即时贡献弱，不自动选唯一胜者。训练导出有rank0回执，未重新在线核验全rank发布或checkpoint字节。
下面保留原实验设计、运行及本地实现验收记录；其中历史的“尚未提交”不覆盖当前结果。
新入口`train_recovery_suite.sh`；不能复用v12命令/配置名称声称运行了本实验。
总体依赖与并行准备事项见[项目总路线](PROJECT_ROADMAP.md)。

## 要回答的问题

在不增加全局token的条件下，把S2/S3在DPT融合前分层注入，是否比末端相加更有效地恢复几何边界？
v12已说明“末端旁路+当前训练设置”的收益不明显，尚未测试融合位置。
本轮不把“必须先修好全部模糊”设为多帧/SP准备的前提，不再重复四组loss网格搜索。

## 共同起点与主对照

父权重选v12 control final1000，源run与SHA见[结果记录](RESULT_DETAIL_V12.md)。选择它是稳定对照，不是声称它在所有指标最优。
新run、fresh optimizer/scheduler/RNG；保留全部已训练encoder/adapter/Ω/DPT/upsampler参数与buffers，新旁路零残差初始化。
各臂使用相同新seed和样本流（data seed3409、train seed3407）、相同ScanNet++输入快照/48个2v与嵌套1v窗口。
原生1168×1752、网络1216×1792、双帧、默认3×8卡、SP1，532 patches/view与17 prefixes保持。

| 臂 | 修改 | 预算 |
|---|---|---|
| late | 当前S2/S3轻量末端残差；从共同父权重重新初始化旁路 | 64步工程检查后精确续至1000 |
| pyramid | S2/S3分别接入Ω DPT的两级256通道scratch特征，再参与refinement融合 | 同late |

为隔离位置，复用同形状S2/S3 adapter，保持相同432,128新增参数；两臂不同时加入gate/dropout/coarse loss/Memory。
S2是384通道、76×112，S3是768通道、38×56；分别经1×1投影→256通道depthwise3×3→GELU→零初始化1×1。
late将两者调整至76×112后加到融合特征；pyramid分别加到scratch level1的76×112与level2的38×56，再refinement融合。
scratch注入是适配Ω的设计，不等同于逐行复制参考DA3 head。置信度保留原fusion路径，pyramid需额外一次fusion；同参数并不意味着同FLOPs/时延。
原深度与相机/point/gradient监督保持；v12新增detail loss暂不作为必须项，避免把0.92%的单种子微弱信号当已验证胜出。

## 必须随实现加入的观测

- 固定预览窗口记录S2/S3 residual RMS、相对主特征幅度、coarse/开启旁路深度差值及有效边缘区域差值。
- 同权重同输入，评估时关闭旁路，给出depth/edge/pose/point变化；这是counterfactual诊断，不是独立训练对照。
- 关闭旁路只关闭该支路，不能删除预训练参数、修改相机路径或改变GT/尺度。诊断不混入主验证分数、DI和推理计时。
- 如需固定1–2场景拟合诊断，最多先做一个有界短试，记录它回答的能力问题；不把训练样本指标当泛化收益。
- 保存全48窗口逐样本统计，以便配对差值；继续保存6固定RGB/GT/depth/error/PLY/NPZ预览及完整checkpoint双写。
- 同硬件输入/精度下同步测完整模型推理P50/P90和head占比；没有测量则明确“未测”，不能用DI替代。

## 结果如何改变后续行动

1. 分层融合有稳定质量收益且成本可接受：保留它，下一独立增量检查coarse监督/主干依赖，启动高分辨率4帧容量与训练。
2. 质量近似但分支有局部作用：保留稳定对照，结合多帧/Memory检验互补收益；不因未达v12的10%目标无限延长本轮。
3. 分支基本没有输出贡献：一次针对性检查初始化后权重更新、支路幅度与融合位置，不连续扫loss。
4. 明显退化或成本过高：归档该路径，回退父权重；共视窗口、SP正确性和基础推理测量继续推进。

科学控制的实现验收：旧路径数值一致、两臂初始输出一致、完整权重严格迁移、新参数白名单、B/V/chunk顺序与梯度正确、mask回归通过、恢复契约拒绝跨臂resume。
64步检查负责非有限/设备/保存/预算错误；1000步质量结论与工程完成分开。真实910B/HCCL/OBS结果只能来自集群，不能由CPU测试替代。

## 本轮之后仍要推进

共视窗口4/8/16准备与SP分组/参考帧等价性可独立开始；实际多帧训练先4再8再16，按容量启用经验证的SP。
HR Memory、Scene Token分别回答信息保留与跨帧交互预算问题；cache在明确推理语义后加入。
最终必须补encoder迁移/token压缩控制、Ω/DA3同协议对照、跨域和表面质量以及真实推理速度；v13局部结果不是论文主结论。

## 启动与自动顺序

所有节点更新到同一main提交后，在平台作业入口执行；默认每组用满全部节点，节点数可更改（新run），精确resume仍须保持原world size。

```bash
SUITE_ID=recovery_20261103_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_recovery_suite.sh
```

顺序：late准备→64步→工程门槛→完整resume到1000→双写/全rank验收→深度/点云报告→单/双帧独立推理测量→测量双写/全rank验收；pyramid同序；最后生成双臂比较。
新run不能撞名。`SUITE_START_ARM=pyramid`可从第二组开始；中断的64步pilot用`SUITE_RESUME=1`。
已通过64步门槛、后续训练中断时用`SUITE_START_STAGE=train SUITE_RESUME=1`；保持原SUITE_ID/节点数和科学源码。
已完成训练但报告失败时用`SUITE_START_STAGE=review`；仅复查已完成训练用`verify`。
review/verify会对本次选中的后续臂同样生效，不重新开始已完成的训练。
测量使用独立新run，不能resume：两臂都重测指定新`MEASURE_ID`；只重测一臂可分别设`LATE_MEASURE_ID`或`PYRAMID_MEASURE_ID`，保持另一臂已有测量ID。
若已测完只补训练比较，可设`SUITE_MEASURE=0`，报告会明确未附测量，已有测量文件不被覆盖。
从第二组进入时，最终比较仍要求第一组的完整结果；缺失时报告报错，不伪造。

训练run：`scannetpp_recovery_v13_{late|pyramid}_${SUITE_ID}`。
源权重固定`scannetpp_detail_v12_control_detail_20261102_01/final.json`，SHA：
`a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc`，step1000，约11.58GB。
源contract SHA：`fa24d3b61ebaf61bb07853119517f5e201b6559ab52abfd8cd755df00680f99a`。
集群从OBS拉入`/cache/yexiaoyu/fvtr_omega/initialization-cache`并校验，复用已有模型依赖与scannetpp_v11输入；不新增HF联网下载。
每次进入训练前校验可变控制文件读写；CPU准备/检查/报告保留全部卡计算保活，进入模型前停止并join。

优化器七组：adapter 1e-5、encoder 1e-6、Ω aggregator 2e-6、camera/depth各5e-6、upsampler/skip各1e-5。
每rank一个双帧场景、accumulation1；24卡时每步24窗口/48图像，两臂各1000步为24000窗口/48000图像呈现（不是独立数据数量）。
BF16主干、FP32几何head，activation checkpointing；冻结encoder BN统计和无监督confidence投影，其他指定模块联合训练。
仍保存0/64/250/500/750/1000的验证与固定预览；save每250步，pilot64额外保存，保留完整optimizer/scheduler/RNG。

## 保存与比较

每个run双写到`$OUTPUT_URL/fvtr_omega/<run>`和个人OBS的`fvtr_omega/runs/<run>`；本地缓存仍在`/cache/yexiaoyu/fvtr_omega/runs/<run>`。

- `metrics.jsonl`/TensorBoard/dashboard：原深度、相机、点、边缘指标、DI、分组梯度和显存；诊断不混入主指标。
- `evaluations/all_step_XXXXXXXX.json`和`evaluations/1v/all_step_XXXXXXXX.json`：rank0聚合全部48窗口，检查唯一ID与完整覆盖。
- 所属rank的`samples[/1v]/step_.../sample_...`：六固定窗口RGB/GT/预测/误差、geometry.npz和predicted/target_scene.ply。
- 所属rank的`samples/skip_off/...`及`samples/1v_skip_off/...`：同权重关闭旁路；窗口统计中的`refinement`记录RMS、相对幅度、有效/边缘depth log差和关闭后的各指标。无有效边缘时值为null，不填零。
- `review/report.html`：每臂训练前后定性定量和交互点云。全局index模world确定所属rank，非0写`workers/rankN`。
- suite比较：两目标`fvtr_omega/suites/recovery_v13_${SUITE_ID}/report.html`及comparison.json，附各臂便携report、逐窗口数据、开启/关闭对照和关闭旁路PLY。

推理run：`measure_recovery_v13_{arm}_${MEASURE_ID:-SUITE_ID}`，文件`measurement.json`/`timing.json`。
每卡独立SP1副本，1v/2v各三个固定窗口0/23/47，FP32驻设备RGB，BF16 autocast，warmup20、100次同步计时，输出depth/camera/全图FP32 point。
报告原始样本、每窗口P50/P90、显存与硬件；suite展示rank-window P50/P90的中位数（不是把全卡吞吐当场景速度）。
encoder/adapter/aggregator/camera/dense head另做10次逐模块同步剖析，包含旁路/upsampler的dense head成本；它扰动并行/同步，不可相加或除以完整推理时间声称精确占比。
测量关闭GT指标、旁路诊断和后台发布计时，读取RGB/权重、解码及H2D不计入。比较要求同权重身份、硬件拓扑、窗口、输入形状、精度与输出任务。

## 本地验收与真实设备边界

新增测试覆盖两臂零输出一致、非零分支贡献、chunk/B/V顺序及梯度、置信度原路径、旧tensor严格迁移与跨臂拒绝、冷续训、1v/2v诊断、全窗口聚合、两组启动顺序、工程失败门槛、测量全rank双写检查、报告生成与配对身份拒绝。
本地验收：全仓扫描483项与311个子测试通过；唯一失败为新增报告测试误把仅本地的publication_health.json纳入远端清单，修正断言后v13定向19项全部通过。测量入口/launcher另21项与15个子测试通过；Python编译、基础lint、shell语法和diff检查通过。此处保留实际检查顺序，不把首轮失败写成一次全绿。
CPU测试不证明910B峰值容量、HCCL、OBS或质量收益；64步真实检查仍不可绕过。大文件均在D盘开发资产或集群/cache。
