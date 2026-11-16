# 八节点与三节点：2026-11-16后续实验

两台SSH机器的24小时公开模型推理队列与本页的平台集群作业独立。
SSH机器按用户要求不保活；平台集群仍沿用已有CPU阶段全卡保活。
源目录保持 `/cache/yexiaoyu/FVTR-Omega`，每个作业内全部节点使用同一命令。

## 八节点：独立Scene Context归因

已完成no_spatial_recovery和no_query_context各4096步，不重跑。
现在只补no_scene_context：保留FastViT、Ω全局交互、可学习上采样、空间恢复、
每帧64个High-Res Memory token，移除Scene聚合及其注入。它与full的差异隔离Scene条件化；
它与no_query_context的差异衡量不含Scene条件化时的局部Memory路径。

这轮回答模块是否贡献，而不是预设新增收益。已有整个Query移除实验未证明稳定正收益，
因此不能把这个待跑的独立消融写成已证明Scene Token有效。

保持共同joint4 final1800初始化、原生1752×1168、16帧、SP8/DP8、累积4次、
32场景/更新、4096更新、相同数据/LR/损失/seed。自动执行设备SP检查、容量检查、
64步pilot、exact resume到4096、独立同48窗口测量。复用已有输入快照，不重做数据审计。
预计训练与已完成单臂同量级（约18小时），实际以集群进度为准。

```bash
SUITE_ID=ablation_scene_20261116_01 \
ABLATION_ATTEMPT_ID=ablation_scene_20261116_01 \
ABLATION_PLAN=full \
START_PHASE=no_scene_context END_PHASE=no_scene_context \
START_STAGE=pilot RESUME=0 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_ablation_v19.sh
```

`ABLATION_PLAN=full`只是让第三个变体可选；START_PHASE和END_PHASE明确只运行它，
不会执行前两组。新SUITE_ID避免覆盖历史训练与测量。

结果训练run为 `scannetpp_ablation_v19_no_scene_context_ablation_scene_20261116_01`，
独立测量run为
`measure_ablation_v19_no_scene_context_ablation_scene_20261116_01_ablation_scene_20261116_01`。
训练和测量仍双写个人 `fvtr_omega/runs/` 与本次平台 `OUTPUT_URL/fvtr_omega/`。

## 三节点：闭环DTU外域评测

上一轮没有完整22景对比，不能当作已完成结果重用均值。首要工作是让逐景评测在某一景
不可评分时保留其他场景及相机诊断，并定位CPU评分时间；不能通过放宽ObsMask/Plane、
20mm距离阈值或者删掉失败场景来提高分数。当前Ours预测中的FOV偏差属于要报告的模型结果。

保持22景、原生1600×1200、固定4/16帧、RGB-only和同一final4096。
优先4帧Ours/Ω/DA3，再16帧Ours/Ω；已有DA3原生16帧全22景capacity_limit保留，
本轮不重复该已知容量失败。新评分实现保持原来的随机顺序、0.2mm下采样、
ObsMask/Plane和20mm阈值，仅批量执行等价KD-tree查询并记录各阶段耗时。
每个节点先封存全部预测；相机指标先单独保存，表面不可评分时记录原因并继续其他场景。
表面不满22景不生成总体均值；不能用相机完整覆盖冒充点云完整覆盖。

```bash
CAMPAIGN_ID=dtu_recovery_20261116_01 \
DTU_ATTEMPT_ID=dtu_recovery_20261116_01 \
DTU_VIEWS='4 16' DTU_MODELS='ours omega da3' \
DTU_SKIP_CASES='da3:16' \
DTU_REUSE_AUDIT_ROOT=obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/evaluate_dtu_v20_dtu_20261114_01 \
RESUME=1 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/evaluate_dtu_v20.sh
```

新campaign复用旧审计证据并核对所用数据SHA。评分源码身份已变，本次重新执行较短的推理，
不静默移植旧源码身份下的预测/分数；本次新身份下的预测与逐景评分可在后续重启复用。
`RESUME=1`在此新campaign上允许复用已完成片段，不会进入训练或加载旧优化器。
不需要新权重，使用原有final4096、Ω及`dependencies/v1/DA3`。

结果双写到 `evaluate_dtu_v20_dtu_recovery_20261116_01`，重点查看
`summary/{ours,omega,da3}_4v.json`与`summary/{ours,omega}_16v.json`。
这里是自定义固定4/16帧、RGB-only外域评测，不冒充官方49帧DTU排行榜。
