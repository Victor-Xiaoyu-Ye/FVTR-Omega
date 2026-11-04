# ScanNet++ 原生高分辨率四帧，2026-11-04

状态：已实现，CPU/模拟集群流程测试见 PROJECT_CONTEXT；尚未提交真实集群作业。
本机目前不能访问 OBS，本轮不将本地测试当作源对象可达、910B容量或质量证据。

## 本轮回答的问题

在现有 FastViTHD、16倍patch压缩、可学习恢复、完整DPT和Late S2/S3旁路下，
四帧上下文是否改善位姿/场景三维一致性，能否保留单帧和双帧能力，实际增加多少时间和显存。
只推进到4帧、SP=1；不自动启动8/16帧、Memory、Scene Token或SP。
旁路诊断独立执行，不阻塞本轮窗口准备。

选择Late作为速度对照：v13的双帧P50为203.38ms，pyramid为242.09ms；后者深度优势1.43%、
边缘优势0.31%。保留pyramid候选，并非宣称Late精度最高。
沿用全部模型结构和loss；不把新帧数与新增边缘模块、损失混在一轮。

| 设置 | 本轮值 |
|---|---|
| 父权重 | scannetpp_recovery_v13_late_recovery_20261103_01，final1000 |
| 文件SHA256 | c5760cd3fec461e495394136d8fa342045356027f9bd1318c3f945c4172cb916 |
| 父contract SHA256 | 48b49c0c46c0dd1b0538e7bf597f125138dd414038780538aa83a207232cbadb |
| 初始化语义 | 全参数/buffers严格继承；新优化器、调度、RNG、样本流，不是v13精确resume |
| 原生内容 / 网络输入，H×W | 1168×1752 / 1216×1792，只有padding |
| 模型 | 与v13 Late相同；FastViTHD、Ω、camera、DPT、upsampler、skip联合训练 |
| 训练 | 每rank 1场景×4帧，BF16、原有activation checkpointing，SP1 |
| 默认拓扑 | 3节点×8卡；新作业支持改节点数，同run精确resume固定world size |
| 预算 | 64步检查，自动精确续训到总1000步；默认24rank共24000窗口/96000张图 |
| Patch / prefix | 每帧532 patch+17 prefix；DI分子每rank每步2128个encoder patch |
| 验证 | 同一12场景×4窗口；4v主协议，嵌套2v和1v；step0、64、250、500、750、1000 |

1000步不是与v13双帧相同图像预算；也没有新增一个同预算双帧续训臂。
因此先回答四帧适应可行性，不宣称纯粹的帧数因果收益。论文归因仍需要预算匹配控制。

## 新输入快照

不能直接对旧帧对设置views=4。准备流程只读取已经发布的v11快照，固定父manifest SHA
`bf1f6ef8cf74e46532a9661495202a784fcb76224786ed6ae1e71dde5247d668`，
校验bundle、所有record/audit和原始协议；缺失时从发布快照恢复，不重跑全源逐帧审计。

`covisible4_v1`从旧审计的pair图构建四帧：6条边都必须存在，即每对原始ordinal间隔1–8、
双向对角归一化共视度≥.25、位姿不同。每个reference保留一个窗口，优先最大最小相邻间距，
然后最大跨度，再按原始ordinal确定唯一结果。保持原始ID、ordinal、时间顺序和reference_index=0；
不重复帧凑数，不把过滤后相邻帧误当原始相邻。

所有节点按scene index % NNODES分片准备。只对最终固定验证窗口重新读RGB/mask/rendered GT，
验证载荷SHA和全部12个有向相机/深度对应；训练帧沿用上一轮逐帧审计，online读取仍检查载荷SHA。
新窗口并未逐个执行完整NPU几何归一化，真实step0评估会检查非有限值；文档和回执不声称已完成该检查。

无法构成四帧的场景显式记录`no_four_view_clique`，不静默替换；train/val各至少保留父快照的80%，
且必须有12个val场景各4个不同reference窗口，否则保存coverage报告并失败，不自动降低阈值。
IO/解码/坐标错误直接失败。验证场景按原有scene哈希排序选择，split不变，具体窗口重新封存。

独立输入目录为`dependencies/experiments/scannetpp_multiframe_v14`。
生成1/2/4v嵌套窗口及SHA；模板配置不能直接用于train，准备脚本将实际固定SHA写入
`/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_multiframe_v14/scannetpp_multiframe_v14.yaml`。
三协议共用新的manifest和参考帧。不能把新窗口分数直接与v13旧48窗口均值横比。

## 启动与恢复

更新整个仓库到本次main版本，在三个worker执行同一命令（平台环境提供各自节点编号）：

```bash
CAMPAIGN_ID=multiframe_20261104_01 \
INPUT_ATTEMPT_ID=multiframe_inputs_20261104_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_multiframe_v14.sh
```

流程：依赖/新窗口/父整模准备 → step0(1/2/4v) → 64步训练和验证 → 全rank发布与工程检查 →
精确resume至1000 → 全rank完成检查和GT/深度/点云报告 → 自动独立1/2/4v推理计时 → 计时全rank完成检查。
每个CPU阶段保持本节点全部分配卡计算活跃，停止并确认释放后才运行模型。
初始化、输入、输出均沿用校验读取和双写；训练打印/JSONL/TensorBoard继续记录DI。

双帧训练peak allocated约34.4GiB，不能据此保证四帧适配约61GiB设备。
64步真实训练包含前反向和优化器状态，检查peak reserved≤设备85%、梯度/损失有限、各组梯度及发布完整。
OOM或超显存余量则停止，不偷降分辨率/帧数/训练模块。下一步根据峰值定位activation/head/通信需求，
再做单独的内存优化或SP正确性阶段。不能通过删掉容量门槛继续训练。

- `AUTO_CONTINUE=0`：只运行64步pilot。已通过后用同ID `START_STAGE=train`接续。
- pilot中断：同ID `RESUME=1 START_STAGE=pilot`恢复到64；必须有本run合法断点，无断点则新ID。
- 64已通过、后续中断：同ID `START_STAGE=train`精确恢复，不重新初始化父权重。
- 已训完、只补报告：同ID `START_STAGE=review AUTO_MEASURE=0`。补计时见下方独立命令。
- `TASK_MODE=prepare`：只准备输入和初始化，不启动训练；准备仍全卡保活。
- 数据准备失败后重试须使用新的`INPUT_ATTEMPT_ID`，已封存成功的场景回执可复用；不修改旧审计结果。
- `AUTO_MEASURE=0`：关闭自动计时。计时失败不重训，可单独重试，并用新的MEASURE_ID。

```bash
SOURCE_RUN_NAME=scannetpp_multiframe_v14_multiframe_20261104_01 \
MEASURE_ID=multiframe_20261104_retry01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/measure_multiframe_v14.sh
```

新科学源码修改了reader，因此不得用此版本精确resume旧v13训练。
完整v13权重初始化新v14合法；旧训练若确需resume须使用原科学版本。
轻量诊断只做strict推理，可继续使用新main。

## 看什么结果

平台`$OUTPUT_URL/fvtr_omega/`与个人`.../fvtr_omega/runs/`双写同名run：

- 训练：`scannetpp_multiframe_v14_<CAMPAIGN_ID>`。
  `metrics.jsonl`/TensorBoard/dashboard：loss、AbsRel/δ1、边缘误差、相对旋转/平移、point L1/L2、DI、时间/显存。
  `review/report.html`：step0/final定量、嵌套1/2v表、固定GT/预测/误差和可旋转点云。
  `samples/`、`workers/rank*/samples/`：六固定案例的四帧预览、geometry.npz、完整采样PLY；额外协议各有独立路径。
  `evaluations/`：每次完整48窗口记录，保留scene/frame/reference与协议身份。
- 推理：`measure_multiframe_v14_<MEASURE_ID>`。
  各rank `measurement.json`：20次warmup、100次正式计时、每协议3窗口的P50/P90/原始时间、显存和分组件剖析。
  计时只含驻设备RGB到depth/camera/全图points，排除IO、GT、诊断和发布；每卡SP1副本不是单场景多卡加速。

先分别比较各协议step0→final；四帧前后是同窗口，同协议中的GT尺度一致。
跨1/2/4v均值覆盖帧集合不同，场景归一化尺度也可能不同，不能混成一个深度/位姿排行榜。
期望方向是位姿和三维优先改善、已有单/双帧能力保持，边缘质量可能仅小幅变化。
可用“4v相对旋转或point误差降低约5%，1/2v深度回退不超过3%”作为研究筛选参考，
不是保证，也不是永久停工条件；有限质量回退如实记录，与工程完成分开。

本轮之后：若4v容量/质量可行，再审计8帧窗口及成本；最多16帧。
若容量先阻断，推进reference身份、共享尺度、梯度等价的SP，而非继续增加上下文。
原生Ω/DA3同协议质量—速度、encoder/token预算归因、跨域/多种子仍是论文待补证据。
