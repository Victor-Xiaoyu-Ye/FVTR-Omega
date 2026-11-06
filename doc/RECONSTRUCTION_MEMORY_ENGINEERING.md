# 重建显存工程：参考实现对照与接入顺序

2026-11-06最新排期覆盖：用户要求效果优先，容量允许就继续加模块/帧数。
按[新计划](PLAN_QUALITY_SCALE.md)推进4v质量增强、8v、16v；E1/SP2不再作为能装下的新训练的前置条件。
以下E1→E2→E3保留为**需要工程时的接入及正确性顺序**，不是所有质量实验的排队依赖。
已有v14实测26.37GiB/48.11% reserved；不能凭此承诺8/16v必过，但可以先做短容量测试。
模型/帧数改变仍先检查完整optimizer/验证峰值，显存压力时插入工程，不等待长作业失败再定位。
旧作业状态与“下一步一定先SP”的文字为当时历史，当前训练结果见v14/v15复盘。

2026-11-05。用户指出：高分辨率、多帧的内存需求本来就是项目目标的一部分，不能等超限后才逐项补救。
本台账将显存与执行工程前移到扩帧前，不把“帧数增加导致更贵”作为反复失败的解释。

## 当前作业与证据范围

- 用户确认v14 `ad07a69` 已启动或排队；保留该源码、配置和续训契约，不在其pilot到1000步之间混入新代码。
- 本轮只更新工程对照与推进协议，未改变运行时代码、配置或数据；下文“待接入”均未启用。
- 参考快照为 `D:/workspace/Spatial4R-yanxu-spatial4r_vanilla`，原对话路径的本机实际目录。
  无`.git`，不能证明它与启动payload里固定的远端commit完全一致。
- 以用户指定 `loop_train/PathB/fastvit_s4_highres128_stage1_opensem_sp_llm_pangu_guiyang/loop_command.txt`
  的默认值、覆盖参数及实际前向调用链为依据；不把“接口存在”当成“此配方启用”。外部环境仍可能覆盖默认值。
- 不迁移ADS专用View Attention、语义或LLM分支。官方FastViTHD和Ω预训练结构仍是我们的基础。

## 已核查的实现对照

以下参考路径均相对于上述参考根；当前路径相对于FVTR-Omega。

| 工程项 | 参考实际路径与状态 | 当前ad07a69与接入决定 |
|---|---|---|
| DDP梯度桶复用 | 指定`loop_command.txt:910`默认`DDP_GRADIENT_AS_BUCKET_VIEW=true`；`mapanything/train/training.py:2170,2209`读取并传入DDP，2219打印bucket大小 | 当前`training/trainer.py:597`与`training/capacity.py:171`未开启。下一工程增量统一构造策略，显式启用并记录真实reducer信息 |
| 更新后清梯度 | `mapanything/train/training.py:3650`在update完成后zero_grad，然后处理指标/可视化 | 当前只在下一步开头清理；验证/保存时仍持有grad。下一增量在统计、clip、step之后立刻`set_to_none=True`，同时修改capacity |
| NPU分配器 | 指定`loop_command.txt:118`默认`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` | 当前代码未设置，集群继承环境未知。先记录实际环境，再受控验证支持情况与reserved/free变化；不能当作减少活跃张量的方法 |
| 本地帧预算 | 指定`loop_command.txt:525–531`区分每卡MAX_IMG与场景MAX_VIEWS，按分辨率设上限 | 当前固定每卡一个完整4v场景。后续建立分辨率×场景帧数×SP×每卡帧数预算；不在OOM后自动删帧或改分辨率 |
| 动态SP | 指定`loop_command.txt:578–603`开启max group8、动态2/4/8、dataset sharding；`mapanything/utils/scene_parallel.py:374–391`选可整除的最大尺寸 | main目前SP1。固定SP2正确性提前准备，不等8/16帧失败；动态2/4/8排在固定组等价之后 |
| 本地Encoder/稠密Head | `submodules/Spatial4R/src/depth_anything_3/model/encoders/fastvit_hd.py:1693–1697,2081–2124`只编码本地帧，Attention保持local query、gather跨卡context | 我们当前每卡持完整4v。SP需让RGB/GT/S2/S3/DPT/稠密loss留在owner，跨卡传紧凑token和必要统计，不全图gather抵消节省 |
| Encoder/DPT重计算 | 参考API只设置已有`use_checkpoint`属性；所选ADS encoder/融合block没有对应checkpoint执行。`hr_refine_dualdpt.py:225,233–257`有chunk接口，但`arch/with_scale.py:220–227`未传chunk_size | 当前已启用官方Encoder逐block与DPT训练逐帧checkpoint；不是尚未迁移的参考开关。三步稳态容量仍待910B结果 |
| BF16与几何精度 | 参考AMP BF16，但`arch/with_scale.py:1371–1373`关闭head autocast | 当前同样BF16前端、FP32几何Head。不能声称参考靠BF16 DPT解决问题，也不在未验精度时整体改半精度 |
| SDPA | 参考ADS encoder使用F.SDPA；fusion在保留intrinsics token时可进入NPU训练math fallback（`fastvit_hd.py:46–97,2271–2275`）。query分块109–122只在opt-in/no-grad启用 | Ω已用F.SDPA；需要实测内核，不能把API名等同Flash。不能抄math fallback作为显存优化，或把推理chunk当训练方案 |
| 大张量生命周期 | 参考`training.py:3399–3408`预览detach到CPU，3652–3653删除loss/batch | 我们已逐microbatch/验证窗口删除设备输出，预览转CPU；不重复把旧生命周期问题当新根因 |
| Adam分片/offload | 所选参考路径是普通AdamW，没有已启用ZeRO/FSDP/CPU激活offload的证据 | 当前也未启用。列为独立候选，不冒称已验证参考经验或在此轮一次改多个分布式机制 |

参考语义/LLM的pixel/token CE分块重计算不直接适用于本项目；几何分块必须保持全场景尺度和每项loss分母。

## 显存预算必须包含什么

当前965,291,193个可训练参数，FP32参数/梯度、普通AdamW：

| 项目 | 理论存储量（GiB） | 是否随场景帧数直接增加 |
|---|---:|---|
| 可训练参数 | 3.596 | 否 |
| 参数梯度 | 3.596 | 否 |
| 两份Adam moment | 7.192 | 否 |
| DDP bucket独立梯度存储 | 约3.596，具体依reducer实现/生命周期 | 否 |
| Encoder、S2/S3、Attention、DPT、几何loss与workspace | 需分阶段设备测量 | 是，增长规律各不相同 |

该表不是总显存预测：还有冻结参数、buffers、通信、设备上下文、缓存与workspace。
桶复用的潜在收益约一份完整梯度，不能承诺实际一定省3.596 GiB；更新后清grad也不能与之简单相加，
因为reducer仍可能持有bucket。BF16 autocast不表示FP32参数和Adam状态一起减半。

每个新帧数/分辨率/SP组合先测：加载、首轮前反向、首次Adam分配、第二/三轮反传和bucket重建、
带常驻Adam的验证、预览、保存恢复。同步记录allocated/reserved/physical-free，生命周期85%保护不重置。
模块profiling的局部峰值不能替代整生命周期峰值；准备/训练/验证/保存耗时分开。

## 接入顺序与验收

### E0：保护已启动v14，并行准备工程

v14仍是4v/SP1/同Late模型的质量与容量实验，不因本台账变更其步骤、数据或权重。
保留已有三步capacity→复用准备→64→1000流程；即使成功，SP仍是下一阶段的计划工作。
不再把“4帧勉强装下”当成8/16帧工程已完成。

### E1：无模型变化的内存基础项

下一次可修改源码时，统一trainer/capacity DDP构造，开启bucket view、打印实际bucket布局及grad字节；
在梯度诊断/clip/optimizer完成后及时清梯度。NPU allocator单独记录并受控验证，不与模型收益混合。
不同时改bucket cap、unused/static_graph、Adam精度或loss。

验收：同初始化多步参数/梯度/Adam状态、累积no_sync、clip、保存恢复一致；
现有CPU Gloo的bucket-view测试只是基础证据，还需完整训练路径及910B真实三步/验证/保存实测。
新科学源码对应新实验或明确初始化，不能拿当前v14断点伪装精确resume。

### E2：先固定SP2，证明是同一个几何问题

以现有可信4帧窗口做SP1/SP2对照，不先换数据或加到8帧。

1. 每组scene_id/frame_id/reference固定，读取仅本地RGB/GT；首帧owner与所有rank映射显式记录。
2. Encoder/S2/S3/DPT在owner计算。Ω的frame/global/register Attention顺序和预训练参数保持；
   global层用local query与全场景context，register层只交换prefix，不复制ADS的View Attention。
3. Ω CameraHead自己还有跨帧prefix Attention（`third_party/omega/vggt_omega/models/heads/camera_head.py:21,63–73`），
   因此还需交换小型camera/register特征；不能把CameraHead每卡独立跑就称等价。
4. 当前`geometry.normalize_targets`是首相机参考、全场景有效点距离均值；按组归约sum/count并共享reference。
   参考DA3 `losses/da3_loss.py:1244–1247`的dense local normalization不可直接复制，否则改变监督。
5. 每项loss分别推导全场景分子/分母、跨scene平均与DDP/SP梯度缩放；不能凭SP大小直接乘除所有loss。
6. 先检验前向、各模块梯度、优化器一步、逆序gather恢复、无效mask不均匀及组间隔离，再测原生分辨率。
   保存只保留一个逻辑完整模型/优化器身份，预览按原frame顺序组装。

现有`feature/spatial4r-research-modules`有layout/collective/routing原型，可复用经过测试的概念，
但早于main的upsampler/skip/完整恢复接口；不能整体cherry-pick或把旧toy测试当当前全模型SP验收。

### E3：SP4/8与4→8→16帧容量矩阵

固定SP2通过后，在现有4帧上验证SP4及多scene分组。SP8先用合法8/16帧的合成fixture验证通信，
待真实至少8帧的可信窗口就绪，再做全模型等价与容量验收；不能在4帧窗口上用重复帧凑SP8。
按测得的每卡帧预算安排真实8/16帧训练，而不是先启动后再处理容量超限。
单节点示例：1 scene×SP8时reference owner=NPU0；2 scenes×SP4时分别为NPU0/NPU4，
对应各子组local rank0。该映射要写入测试，不能混淆所有scene共享物理NPU0与每组rank0。
参考dynamic T-SP还有子组局部reference重定位（scene_parallel.py:445–482），我们必须保持所选窗口reference语义。
参考较小子组可能切同一个sampled sequence的重叠窗口，并不自动等于两个独立数据集scene；
我们计划给每子组独立scene，必须作为明确采样协议定义，不能声称逐字复制参考的全部数据语义。
SP主要分摊本地帧激活，不自动分片参数、梯度和Adam状态；这部分常驻预算仍须保留。

动态选择以显式可整除规则及测得预算为依据，各rank同步决定；不通过重复帧padding或失败后偷偷换SP处理。
SP改变每步独立scene数量，比较需匹配逻辑场景/图像/优化器更新预算，而不是只对齐step编号。
指标同时报告单场景端到端时延、通信占比、各卡峰值和总吞吐；不能用更多卡的总吞吐冒充单场景加速。

### E4：结构创新与工程分别归因

HR Memory、Scene Token、cache继续按主路线做质量/速度对照；它们改变信息路径或推理语义，
不能当作当前SP1精确等价的内存补丁。也不能等所有细节loss实验结束才准备SP工程。

## 本轮完成状态

已完成原始启动链路和参考SP/训练/Encoder/Head的静态核查，列出当前缺项并调整后续顺序。
未实现或启用E1–E3，未做新的NPU容量/速度测量，未改变已启动v14。
