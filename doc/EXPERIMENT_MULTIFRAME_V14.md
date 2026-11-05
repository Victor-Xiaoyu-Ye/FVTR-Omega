# ScanNet++ 原生高分辨率四帧，2026-11-04

状态更新2026-11-05：已进入4帧第1步，随后触发85% reserved显存保护；64步pilot未完成。
最新启动、显存重计算与新run命令见[V14_STARTUP_RELIABILITY.md](V14_STARTUP_RELIABILITY.md)。
以下11月4日记录与旧命令保留为历史，不用旧run精确resume本次新科学代码。
本机目前不能访问 OBS，本轮不将本地测试当作源对象可达、910B容量或质量证据。

## 2026-11-04 小范围准备复用优化

用户反馈准备约50分钟。现在正常回执命中时仅核对两目标内容/身份，不再重复上传和写后回读；
缺失/损坏副本按需补齐，本地损坏也可从有效副本恢复。四帧封存回执使用常规读取，
字节或SHA检查失败时再fresh读取，以免旧的损坏缓存遮住已修复副本。有效副本相互冲突仍失败。
首次无缓存仍完整构造、检查、双写及fresh回读；ready/status/断点指针的读取方式保持。
可见性v2配方、缓存目录、场景/窗口和训练设置保持原身份，可直接复用之前已通过的回执。

场景进度增加`[cached]`/`[prepared]`/`[failed]`；结束的`four_view_preparation_summary`
和node report记录缓存命中、重新准备数与耗时。此耗时覆盖场景准备循环，不包含父快照加载和最终发布。
仍有两目标读取、元数据处理及最终完整快照校验；本地验证不用于宣称真实OBS提速比例。
更新所有节点代码后沿用下面的启动参数，保留缓存；不要在正在执行的作业中替换源码。

## 2026-11-04 第二次准备：大场景记录超限

新日志在`publish_snapshot -> validate_payload -> ScanNetPPOnline`报
`Invalid ScanNet++ record descriptor: e3e0617f98`。这一步位于全部节点审计成功并合并之后，
说明本次通过了前置几何门槛；尚未导出逐方向数值，不能进一步声称所有训练窗口几何都已检查。

旧reader要求每场景JSON≤8 MiB；父记录满足上限，但添加`training_windows`后的缩进版JSON可能超限。
新writer此前漏了大小检查。其他descriptor字段均继承已验父记录或由刚写出的文件重算，
据此定位到大小约束；本地已用接近8 MiB的完整帧/相机/共视记录复现相同异常。
该真实场景的精确字节数还未获取；下次`four_view_record_compacted`会打印实际值。

`io/scannet_records.py`保留小记录原字节格式，仅对超限记录使用紧凑JSON；去掉排版空白，
不删除帧/窗口/相机/校验和。依然执行8 MiB上限和完整SHA验证，紧凑后仍超限则明确失败。
模型、reader、几何策略、科学源码、配方和输入根保持不变。三节点模拟已验证：
失败前已通过的几何回执可复用，新attempt完成双写及reader加载，全程不再读取固定窗口RGB。
不删除输入目录；新attempt/campaign见下方`20261104_03`命令，避开旧失败广播和run目录。

按用户要求，CPU保活每30秒只打印一行卡数/心跳状态；完整表保存在各CPU阶段的
`keepalive/npu-smi.txt`，各卡详细心跳在`keepalive/status.json`，继续随日志双写。
计算、健康检查和训练前释放行为保持；查询错误仍可在控制台看到。见[CPU作业说明](CPU_JOBS.md)。

## 2026-11-04 准备失败与可见性修复

用户日志中，`02f25e5fee`与`612f70fe00`分别出现相对z误差中位数.16846/.41092，
超过原.1门槛；落在目标有效深度区域的比例.76010/.64830。317/317是node0处理进度，
不是全节点验收成功。`NPU keepalive released`是失败退出后的正常清理；尚未进入模型训练。

原检查把“投影在图内且目标深度有效”当作同一可见表面，直接比较所有投影深度。
被近处物体挡住的背景点会与遮挡物深度比较，产生真实遮挡导致的误报。代码缺口已确认，
但旧日志没有误差正负、具体帧对及遮挡比例，**不能断言这两个场景仅有遮挡问题或都能通过修复**。

只对新四帧准备引入`fvtr-scannetpp-multiframe-recipe-v2`和显式`pair_geometry.version=2`：

- 对每个投影点计算`signed=(projected_z-target_z)/target_z`。大于+.1的点视为可能被遮挡，
  从可见点深度误差统计中移出；不改变原始GT有效mask或训练监督。
  遮挡容差复用原10%误差容差，避免将原本容许的+7%差异全部当成遮挡而丢失支持。
- 仍保留原始全点误差/有效投影比例，另报遮挡数、可见支持数、可见误差和有符号分位数。
  可见点占采样源点至少.05，可见点相对z误差中位数仍不超过.1。
- `signed<-.1`的点位于目标观测表面前方，属于自由空间矛盾，不能当作遮挡丢掉。
  此类点不超过可见点的10%；这是项目新增的保守审计策略，不是官方数据集标准或由这两条日志拟合的阈值。
- 四帧仍检查全部12个方向，四个固定窗口全部收集后再决定通过/失败。双向检查、可见支持
  和自由空间比例共同防止单靠剔除后方点掩盖错配，但不声称由此证明全部像素/训练窗口正确。
- 仍按原哈希选验证场景、按原规则选窗口，不删除上述两场景或换取容易的窗口。
  10%单帧有效面积、6条共视边、80%场景覆盖、IO/解码/SHA失败规则不变。

失败的逐方向证据在本地准备目录`window-diagnostics/<scene_id>.json`，并双写至
两份输入根的`window-diagnostics/<recipe_sha256>/<scene_id>.json`；各节点`report.json`的
`report.failures[].diagnostics`也包含相同证据。失败场景不生成成功缓存或`ready.json`。
启动打印`four_view_audit_protocol`含版本、配方SHA和全部阈值，方便识别实际执行协议。

新默认输入根为`scannetpp_multiframe_v14_visibility_v2`，旧v1回执不能当作v2验收。
仍复用v11已经封存的逐帧审计，仅重读48个固定四帧窗口；不重新扫描全库RGB。
新窗口文件SHA因审计协议记录而改变，使用下面的新campaign/attempt；不对旧run设置RESUME=1。
模型、loss、初始化权重、帧数、分辨率、容量门槛均未修改。

本地57项测试覆盖真实射线遮挡、错误深度/位姿、可见支持不足、双向容差、旧协议隔离、
完整失败证据双写/不发ready、重试和三节点复用、旧v11/MVS准备、训练/计时入口；
具体执行记录见PROJECT_CONTEXT。真实两场景是否通过、4帧NPU容量与收益仍需本次集群作业确认。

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

独立输入目录为`dependencies/experiments/scannetpp_multiframe_v14_visibility_v2`。
生成1/2/4v嵌套窗口及SHA；模板配置不能直接用于train，准备脚本将实际固定SHA写入
`/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_multiframe_v14_visibility_v2/scannetpp_multiframe_v14.yaml`。
三协议共用新的manifest和参考帧。不能把新窗口分数直接与v13旧48窗口均值横比。

## 启动与恢复

更新整个仓库到本次main版本，在三个worker执行同一命令（平台环境提供各自节点编号）：

```bash
CAMPAIGN_ID=multiframe_20261104_03 \
INPUT_ATTEMPT_ID=multiframe_inputs_20261104_03 \
RESUME=0 START_STAGE=pilot \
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
SOURCE_RUN_NAME=scannetpp_multiframe_v14_multiframe_20261104_03 \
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
