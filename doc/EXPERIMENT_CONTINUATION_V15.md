# v15：不加旁路的继续训练对照

状态：2026-11-06已收到并核查1000步及三模型计时，见[结果复盘](RESULT_CONTINUATION_V15.md)。
下文保留实验设计和可复用入口，不表示已完成run可以再以RESUME=0启动。
2026-11-06入口更正：使用常规`/cache/yexiaoyu/FVTR-Omega` checkout，旧独立源码目录不是运行要求。
本轮独立于`multiframe_20261104_03`的结果与产物，可以单独提交、排在它后面。
8/16帧和SP正式训练仍需先看四帧容量及质量；本轮补齐已有v13的归因对照。

## 回答什么问题

v13 Late/Pyramid从同一个v12 control继续训练后均变好，但缺少“不加旁路、同样继续训练”的独立对照。
最终权重上临时skip_off不能替代它，因为encoder、Ω和DPT已经随旁路共同适应。
本轮只训练一个无旁路模型，然后与已完成的v13两臂比较；不重新训练Late/Pyramid。

| 设置 | 本轮值 |
|---|---|
| 父run | scannetpp_detail_v12_control_detail_20261102_01，final1000 |
| 父checkpoint SHA | a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc |
| 父contract SHA | fa24d3b61ebaf61bb07853119517f5e201b6559ab52abfd8cd755df00680f99a |
| 初始化 | 严格恢复全部参数/buffers；重置optimizer/scheduler/RNG/sample stream |
| 模型 | 官方FastViTHD、adapter、预训练Ω、可学习×4恢复、完整DPT；无S2/S3 depth skip |
| 数据 | 已发布scannetpp_v11快照；原生1168×1752，padding至1216×1792，SP1 |
| 训练/验证 | 训练2帧；固定48窗口2v和嵌套1v验证，6个固定GT/深度/点云预览 |
| 调度 | 与v13相同：data seed3409、train seed3407、warmup50、1000步、相同六组LR与几何loss |
| 默认拓扑/预算 | 3×8；每rank一窗口，1000步=24000窗口/48000张图像呈现 |
| token | 每帧532 patch +17 prefix；没有增加全局token |

本轮所有模型已有预训练依赖均来自原OBS/本地缓存，不增加HF下载。
数据准备只恢复并验证已发布快照，缺失时明确失败，不触发全源审计或四帧准备。
完整父权重缺失时从固定旧run读取并校验；不等待v14产出。

## 自动流程和保存

64步训练/保存/全rank工程检查 → 精确resume到总1000步 → 全rank双写完成检查 →
同批设备分别重测no_skip/Late/Pyramid、每种计时全rank验收 →
无旁路step0/final深度、误差、GT和交互点云报告 → 三臂比较及各节点双目标校验。
报告集中在模型计时全部结束后生成；其他节点全卡保活等待完成标记，避免报告与下一模型启动重叠。

计时保持1v/2v、每协议三个窗口0/23/47、warmup20、正式100次，输出depth/camera/全图points。
历史Late/Pyramid的旧计时不与新设备混比；此次加载它们已完成的固定final权重重新测量。
训练DI继续写stdout/JSONL/TensorBoard/dashboard，单位tokens/s/npu，不作为推理速度。
准备、检查、报告和节点等待均经全卡CPU保活入口；模型执行前按现有协议停止并释放保活。

输出run为`scannetpp_continuation_v15_<CAMPAIGN_ID>`，双写到平台输出和个人`fvtr_omega/runs/`：

- `review/report.html`：本臂训练前后定量、GT/深度/误差、可旋转点云。
- `evaluations/[1v/]step_*.json`及workers：各rank原始窗口；比较脚本严格汇总全部48项。
- `comparison/report.html`：三臂step0/final、深度/边缘/位姿/point、DI、训练显存、新训练图像数和重新计时。
  同页展示6个固定案例的三模型预览，链接三份完整交互点云报告。
- `comparison/comparison.json`：每窗口/场景配对差值、训练预算、源码指纹和初始分数匹配状态。
- `measure_continuation_v15_{no_skip|late|pyramid}_<MEASURE_ID>`：新计时原始记录及全部rank回执。

比较要求共同父权重、名义训练策略、数据/窗口/原始帧ID相符。训练world改变时仍可跑，但预算差异明确标示。
历史v13科学源码SHA和当前版本存在差异，报告单独列出，不把它们冒充逐文件完全一致。
初始评估不同也单独标示；有这些差异时，对结构收益的因果解释需保留相应限制。
计时必须同硬件、占用拓扑、精度、帧和输出任务，任何不匹配都失败；不自动推广新模型。

## 提交到队列

沿用每个节点的`/cache/yexiaoyu/FVTR-Omega/`及正常拉取代码流程，不需要另建目录或解压源码包。
启动脚本按自身位置定位仓库，配置、训练和测量子脚本均来自同一个checkout，与调用时的工作目录无关。
数据/依赖缓存和输出命名保持原规则；仅修改下面的源码入口，不因路径修正更改实验编号。
当时的独立目录建议是为了保护正在运行的v14，现不再作为默认工作流；任何作业运行时仍不要更新它使用的源码。

```bash
CAMPAIGN_ID=continuation_20261104_01 \
RUN_NAME=scannetpp_continuation_v15_continuation_20261104_01 \
RESUME=0 START_STAGE=pilot \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_continuation_v15.sh
```

三个节点执行同一命令，节点编号由平台提供。新run允许更改NNODES，精确resume保持原world。
64步工程门槛或1000步既有v10质量/工程门槛失败时保留产物并阻止自动计时；不跳过检查继续训练。
真实910B容量/耗时/收益仍需集群确认，本地模拟测试不替代这些证据。

## 重试与结果判读

- 上述`RESUME=0`用于尚未产生训练状态的新run。若旧源码已产生v15断点，先核对科学源码和恢复契约；
  仅改目录不等于允许用更新后的源码精确续训，也不能用`RESUME=0`覆盖既有训练输出。
- pilot中断且存在合法断点：同ID `START_STAGE=pilot RESUME=1`；无断点不能静默fresh重启。
- pilot通过后训练中断：同ID `START_STAGE=train RESUME=1`。
- 训练完成只补计时：`START_STAGE=measure`。可用`START_MEASURE_ARM=late`或`pyramid`从失败臂开始。
  已完成臂保留原`NO_SKIP_MEASURE_ID`/`LATE_MEASURE_ID`，失败臂指定新的`PYRAMID_MEASURE_ID`等ID。
- 只补比较：`START_STAGE=compare`，沿用正确计时ID，使用新的`COMPARISON_ATTEMPT_ID`以免接受旧失败广播。
  `AUTO_MEASURE=0`会生成明确标注未附计时的质量比较；`AUTO_COMPARE=0`关闭自动三臂比较。
- 若新平台作业只补review/measure/compare，`TRAIN_OUTPUT_ROOT`指向原作业的`$OUTPUT_URL/fvtr_omega`，
  用于复查已有训练的两份输出；计时本身仍写当前作业输出。初始训练不设置该字段。
- 自定义已发布数据缓存用`CONTINUATION_INPUT_CACHE`；不继承v14的输入目录。

本轮不预设新的精度提升。若无旁路达到接近Late/Pyramid的结果，说明继续训练解释了相当部分收益，
下一细节结构应集中解决已诊断的弱空间条件性。若旁路在同预算控制之外仍有质量收益，再衡量其时延成本。
单种子、旧源码差异及内部ScanNet++划分限制始终保留，不能据此直接宣称SOTA或上游未见域泛化。
