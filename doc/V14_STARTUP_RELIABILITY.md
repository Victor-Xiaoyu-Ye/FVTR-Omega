# v14启动顺序与容量修复，2026-11-05

用户反馈多次约一小时准备后才暴露下一个错误。问题不只是一次显存保护：先前没有把输入身份、
完整训练生命周期容量、数据发布与多节点阶段切换作为一个启动流程验收。CPU单元测试不能代替910B验证，
但也不应让第一次真实容量验证依赖全库准备。此修复保留质量目标，先缩短失败反馈路径。

## 已知事实与未证实项

2026-11-05追加容量日志：此前整encoder重计算版本在数据准备前、第二步反传主动停止。
24 rank的peak allocated/reserved均相同，已取得真正的触发数值：

| 阶段 | peak allocated | peak reserved | reserved / total |
|---|---:|---:|---:|
| 第1步更新后 | 46,929,678,848 B（43.707 GiB） | 49,970,937,856 B（46.539 GiB） | 76.35% |
| 第2步反传后 | 54,615,442,944 B（50.865 GiB） | 58,680,410,112 B（54.650 GiB） | 89.65% |

总量65,452,113,920 B；失败时free约3.4 GiB。峰值allocated增量7.158 GiB，
与965,291,193个可训练参数的两份FP32 Adam moment理论7.192 GiB吻合99.53%。
这支持“首次更新后优化器状态常驻，第二步与反传激活叠加”的解释；没有持续图泄漏或坏卡的证据。
reserved包含缓存，但不能因此忽略实际余量，也不能通过reset_peak/empty_cache或抬高85%来过门槛。
以下首轮数值保留为历史，不能与这次合成容量测试混用。

- 本次已有四帧第1步：allocated峰值47063482368字节（43.83 GiB），全局reserved峰值比例80.9068%。
  低于85%保护线。这一行不是实际触发值；后续触发步、设备和数值原错误没有保存。
  抛出的是程序主动保护，不是日志证明的设备OOM，不能直接归因于坏卡或数据。
- Adam状态在首次更新后常驻，后续反向会同时保留这些状态和激活。只看首步不能证明稳态容量。
  此前仅Ω attention做激活重计算，FastViT高分辨率编码器没有重计算。
- 代码中上一microbatch的prediction/target仍被Python变量持有，直到下一次前向/损失覆盖；
  验证的skip-off结果也跨窗口存活。这是已确认的张量生命周期浪费；具体占此次峰值多少尚未实测。
- 原启动顺序在输入准备、全量step0验证和保存之后才进入更新；容量问题暴露过晚。
- 封存快照复用分支还会重新上传全部载荷。现只补传缺失/错误SHA对象，双份完整校验仍保留。

## 新的阶段顺序

1. **身份和输出预检**：拓扑、fresh run目录冲突、两目标可变元数据写后读。发生在模型下载与数据准备之前。
   launcher日志可以存在；已有正式run不得覆盖，resume仍由完整契约检查约束。
2. **本地模型依赖与父权重**：沿用SHA校验缓存，严格加载v13 Late final1000的全部模型参数与buffer。
3. **独立容量进程**：全部3×8 rank，真实模型/DDP/优化器/精度/分辨率/帧数/场景batch/累积与loss。
   先按4/2/1v验证顺序跑一次，再做3个完整更新，再带常驻Adam状态跑4/2/1v验证。
   输入是确定性合成RGB/深度/相机和相同padding，仅用于容量检查；不是质量结果、数据正确性验收或精确上界。
   使用真实detail/skip-off/点云设备路径，不写合成PNG/NPZ/PLY、不产生checkpoint、latest或训练metrics。
   每个训练/验证阶段记录allocated/reserved/peak/free/total和global/local rank；超85%立即失败。
   进程退出后正式训练重新加载父权重、初始化优化器和RNG，不继承探针的3步。
4. **已封存输入准备/复用**：沿用visibility-v2目录、配方、场景和窗口；已有正确字节不重写。
   父快照/本地内容校验、两份完整SHA与控制标记校验依然有成本，不声称准备耗时已降到某个数值。
5. **真实数据pilot64**：完整step0评估、预览、训练、保存、双写及全rank验收。
6. **通过后精确续训1000**，全rank完成，全部节点独立推理测量完成，再由node0生成报告。
   避免node0报告时其他节点已经进入需要共同启动的设备测量。

`[startup] begin/end ... elapsed_seconds=...`分段打印CPU准备时间。
容量探针报告在`launcher/nodeN/capacity-*/rankR/{result,memory_history,resources}.json`，
错误包含`memory_failure.json`。正式训练在根目录/rank子目录写`memory_status.json`及失败证据。
仍保留64步长期稳定性门槛：合成3步通过不保证真实数据、SDK或所有设备内核没有其他问题。
依赖冷下载、首次算子编译仍需时间；承诺的是先测容量再准备全量数据，不承诺固定几分钟。

## 显式显存策略与兼容性

v14使用`train.encoder_activation_checkpointing: true`。此次从整个encoder一个checkpoint改为
stem和每个stage内的block分别non-reentrant checkpoint，避免反传重算同时展开整个编码器。
保留RNG、要求冻结BN运行统计；eval/inference不重计算。参数名、形状、训练范围、4帧原分辨率、
损失和数据保持；以反向重算换激活显存，训练吞吐可能降低，推理速度须仍独立测量。
新增`train.depth_head_activation_checkpointing: true`：训练时DPT每次解码一帧，
对每帧完整深度路径做non-reentrant checkpoint，包括可学习上采样和S2/S3旁路。
仅分帧但保留全部反向激活不足，因此两项一起启用。场景attention仍处理完整四帧，
相机路径、FP32 head、输出顺序及loss不改；验证和独立推理沿用原chunk=8路径。
当前不启用SP、优化器状态分片或DDP梯度bucket view，不引入新的分布式算法变量。
容量开始时打印`encoder_recompute=block`、`depth_recompute=per_frame`，并在各rank
`policy.json`及失败`result.json`保留实际配置和科学源码，避免只凭“已拉代码”判断开关生效。
父模型严格初始化接口不变；策略写入train契约，trainer/encoder/memory helper属于科学源码。
**必须新run，不能用此版本精确resume旧v14。**不提高85%阈值、不自动降分辨率/帧数。
若此次只失败在容量预检、目录里仅有launcher证据，没有正式run/checkpoint，则可沿用该campaign
以`RESUME=0 START_STAGE=pilot`重试；原fresh guard会检查此条件。已经有正式训练产物的旧run仍需新编号。
若仍过线，用新报告定位encoder/DPT/优化器或allocator余量，再选下一项显存措施；SP是后续单独等价性验证。

历史v15交付为`FVTR-Omega-v15-196ac9c.zip`。2026-11-06入口已统一为常规
`/cache/yexiaoyu/FVTR-Omega`，新启动不要求旧独立目录或源码包；若旧版本已有训练状态，
仍须保持其科学源码/恢复契约，不把新代码混入已启动作业。

## 启动

沿用现有集群仓库`/cache/yexiaoyu/FVTR-Omega`，各节点正常拉取main后运行原入口。
不需要重命名源码目录、上传压缩包或换启动脚本；容量检查由原入口自动执行。
保留`/cache/yexiaoyu/fvtr_omega/{dependencies,initialization-cache,experiments}`。

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only

CAMPAIGN_ID=multiframe_20261105_02 \
INPUT_ATTEMPT_ID=multiframe_inputs_20261105_02 \
RESUME=0 START_STAGE=pilot \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_multiframe_v14.sh
```

已有正式训练产物时，实验campaign/attempt换未使用的编号；RUN_NAME与输出目录继续由原脚本按原规则派生。
新编号用于保留已失败run的证据，并区分新的训练执行策略，不代表源码目录或外部操作流程变化。
默认自动先做容量测试，通过才进入数据准备、64步与1000步。只想检查设备容量时改`TASK_MODE=capacity`；
它不准备数据、不产生训练断点，不能把结果当作pilot通过。失败不会自动重跑或改配置。

## 本地验收边界

测试覆盖：无输入梯度时编码器重计算的输出/梯度/RNG/BN buffer与state key一致；eval绕过重计算；
44-block代表结构的连续重算跨度从44变为1（非设备显存节省测量）；实际DPT+非零Late/Pyramid
旁路+learned upsampler的B2/V3输出、全参数/输入梯度和Adam更新一致，置信度保持冻结；
两rank Gloo共享DPT逐帧checkpoint连续3步更新及参数一致。保存激活storage代理降低不等于NPU峰值保证。
真实tiny模型3步Adam+嵌套验证；跨rank超限报告；Bash容量失败阻断数据准备；fresh目录保护；
完整快照重复发布零载荷重传与坏副本修复；原trainer精确resume、四帧准备及v15独立编排回归。
这些测试不能证明真实910B容量通过或OBS耗时改善；本轮没有本机连接集群或远端数据的能力。
