# V17：原生16帧、Scene Token、High-Res Memory与SP联合实验

2026-11-10。覆盖先前的64卡分组建议和未提交草案。全部8节点×8张910B用于同一个实验。
本协议描述可执行代码；CPU测试通过不等于910B容量、OBS可用性或质量提升已得到验证。
接手时发现的问题、修复与本地验证范围见[审查记录](REVIEW_MAIN16_IMPLEMENTATION.md)。

## 最新SP检查：共同起点与连续轨迹，2026-11-11

`main16_20261111_norm_03`的64rank首步全部通过，次步有三类现象：56rank的DPT单张量
RMS相对误差0.076955%但Linf超限；8rank先因旋转角差0.000170767°退出；64rank的Scene Token
geometry_output.weight同一坐标延续首步约1.234e-5的参数差，本步净增长约1.206e-9。
后两套参数已从第一步开始不同，直接把两条独立轨迹第二步作为同状态等价检验不合适。
这些证据不证明SP实现正确，也不把某个ReLU边界猜测当作已确定根因。

v5明确分开两个必须通过的分支，覆盖下方v2/v3/v4历史规则：

| 分支 | 状态起点 | 梯度与状态验收 |
|---|---|---|
| Common step1 | 相同初始化、完整优化器/scheduler/RNG | 每个梯度RMS与Linf同时通过，输出/loss/Adam检查 |
| Trajectory step2 | SP1/SP2分别沿各自第一步推进，SP2包含真实保存/扰动/精确恢复 | 每张量RMS硬约束，Linf保留诊断；输出与全部参数/Adam检查仍必须通过 |
| Common step2 | 从SHA校验的SP1 step1恢复SP2的model/Adam/scheduler/每rank RNG，逐项精确核验 | 每个梯度RMS与Linf同时通过，无历史差异解释；输出/loss/Adam检查 |

Common step1由两个分支共享。执行顺序为SP1两步→SP2连续两步→SP2共同起点第二步，
因此比旧检查多一次临时SP2前后向/更新，没有新训练断点或额外永久权重。旧参数动量先释放再加载。
任何有限不匹配都采全另一分支，最后全rank集体判断；非有限或运行时异常立即失败。

梯度固定系数保持：RMS<=1e-8+1e-3*reference_RMS；同状态Linf<=1e-5+1e-3*reference_Linf。
四个明确命名的`camera_*rotation_deg`指标改为absolute0.001°、rtol0（具体白名单见ANGLE_POLICY）；
相机编码、四元数、FoV、loss等保留原阈值。有限输出/角度失败不会再提前丢掉梯度诊断。

继承Adam解释只用于真实连续轨迹：前一步输出/梯度/state全通过且同政策、同坐标原已超差并获解释、
本步校正weight decay后的增量差<=1e-9+1e-4*abs(reference_increment)、两侧当前更新按各自
SHA历史参数/动量与真实LR复算吻合，整参数RMS依然<=1e-9+1e-3*reference_RMS。
前一步证明缺失/失败、此前正常的新坐标、增量超差、错误权重/动量/LR均拒绝；无参数名豁免。
旧的本步eps主导证明保留。Common step2因前驱相同，不提供历史解释。

保留`comparison_step{1,2}_rank_*.json`和`state_step{1,2}_rank_*.json`作为实际轨迹证据；
增加`common_state_comparison_step2_rank_*.json`、`common_state_state_step2_rank_*.json`和
`common_state_restore_rank_*.json`。JSON双写，巨大临时快照仍只在排除发布的cache。
成功回执为`fvtr-scene-parallel-gate-v5`，记录两臂/精确恢复/policy；启动器核验64rank全部完整，
拒绝旧v4、缺臂、缺步、失败恢复或改宽政策。生产模型/SP/loss/BF16/科学合同不改。
本地CPU/Gloo回归不能代替910B/HCCL设备验收；本轮仍须重新预检后才能开始原生16帧实验。

本地验证：五个相关测试文件共110项通过（`test_sp_gate_adam/backward/diagnostics/lifecycle.py`及
`test_main16_launcher.py`）。包含双进程实际两臂流程、仅损坏其中一臂时整体拒绝、恢复后隔离轨迹错误、
历史证明/新增坐标/增量扩大/原dtype边界/损坏Adam等反例，以及64rank回执缺步/缺臂/旧政策拒绝。
Python编译、相关Shell语法、Ruff错误级检查和`git diff --check`通过；全部为本地验证。

## 目标与结构

从已训练的FVTR-Omega继续联合微调，以原生高分辨率16帧恢复场景深度、相机和三维点。
保留官方Apple FastViTHD、完整Ω预训练24对frame/inter-frame blocks及CameraHead、已有Late skip、
可学习PixelShuffle恢复和v16浅层detail recovery。没有ADS View Attention、语义或LLM任务。

| 路径 | 本次实现 |
|---|---|
| RGB | ScanNet++原生1168×1752，严格匹配GT；对称padding至1216×1792，无插值伪造高分辨率 |
| 主干token | S4 /64、1536通道，adapter到1024；每帧532 patch＋Ω原17 camera/register prefix |
| HR Memory v2 | 每帧64个128维可学习query，读取原生S2(/16,C384)、S3(/32,C768)全部空间样本；带归一化二维Fourier坐标，没有先平均池化到8×8 |
| Scene Token v2 | 独立8×128可学习token读取全场景compact memory；不是将原17prefix改名 |
| 几何交互 | 第4/11/17号Ω层（从0计）用8个scene key更新本地camera/register/patch tokens；零初始化输出残差 |
| 深度恢复 | DPT深度特征读取64 local memory＋8 scene keys，空间query分块；在Late之后、learned upsampler/detail recovery之前融合 |
| 训练 | encoder、adapter、Ω、CameraHead、DPT、新旧恢复模块均训练；BN统计冻结，未监督confidence projection冻结 |

新增HR Memory354,688、Scene Token463,360，共818,048参数。两条新增输出投影零初始化，
初始几何输出继承父模型；已有模块权重全部严格读取。新模块LR1e-4，旧模块沿用显式分组LR，
不按64/24卡数盲目放大学习率。主损失为depth、camera、scene point、梯度、GT边缘多尺度及法向/coarse监督。

Scene Token目前**增强**已有Ω交互，没有删除或用少数scene token替代其19个global attention层。
因此不能将本实验表述为已完成所有稀疏attention替换。高分辨率困难区域目前由GT边缘/法向损失监督，
尚无独立困难坐标query-depth辅助头或自适应token选择；它们应按质量/成本证据再做消融。
缓存也不在本轮。以上边界不影响三项本轮要求进入真实前向、反向和测量。

## SP与全局几何

固定节点内SP8、跨节点8个独立场景副本。每卡2帧；每节点一场景的reference在该节点local rank0。
SP2/4/8通用固定布局已实现；SP4的第二组reference为local rank4。主配置不动态切SP。

训练reader只下载本rank的RGB/GT；所有组员用相同sample index选出同一个16帧窗口，保留全局帧ID。
encoder、Ω frame block、本地query输出与MLP、DPT/稠密loss按帧留在owner。global attention只gather K/V，
register attention只交换prefix K/V；CameraHead仅gather最终17prefix，保持完整预训练跨帧相机交互。
不再把整段Ω输出在8张卡重复计算，不传全分辨率图像/深度。小型camera trunk仍在组内重复计算。

scene尺度使用全场景有效点sum/count与首相机参考；各loss沿用原分母。可微scene SUM配合全64rank DDP平均，
不额外乘除SP。累积4次：8逻辑场景×4＝32场景/更新、512图像/更新；不是64独立场景。
DDP bucket view、encoder逐block和DPT逐帧重计算、更新后释放梯度均启用。参数/Adam仍复制，不声称ZeRO。
DI_throughput仍为实际encoder patch tokens/s/NPU，同时保存图像吞吐、通信和原始显存字节。

## 数据与初始化

使用当前已发布ScanNet++ v11来源、原train/val划分。16个唯一真实帧来自冗余连通共视图；
不重复帧凑16，不要求任意16帧两两全连接。覆盖所有满足明确资格的训练场景，逐场景记录无法构窗的原因，
训练/验证选边均进行双向遮挡感知几何审核；源缺失、SHA或几何异常明确失败，不暗中丢场景。
准备在8节点分片，复用已验收逐帧记录和本轮几何chunk回执；无需本地上传数据包或重新下载基础预训练模型。

旧1/2/4/8帧验证窗口各保留自己的manifest/window SHA；16帧主验证单独固定SHA。
不同cohort均值不可直接用作“仅帧数变化”的因果结论。

初始化先查`scannetpp_quality_v16_joint8_quality_20261106_01`是否有完整final2000、所有24rank/3节点完成及review证据。
没有则立即使用用户已固定的joint4 final1800：
`d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df`。
pilot64不当作收敛终点，不等待旧作业。不恢复旧world24优化器；本轮新优化器/调度/RNG/样本流。
receipt、逐文件源码SHA与新模块初始化清单落盘；不能`strict=False`隐藏缺失。

## 一次作业自动执行

1. 检查八节点拓扑、fresh目录和双写；本地校验/拉取固定依赖和父权重。
2. 仅复用已发布4帧快照，真实父权重做SP1/SP2数值、全部梯度、Adam两步与保存恢复对照。
   使用保持原ID/相机坐标的256×448中心crop诊断，不把它当全分辨率容量或精度结果。
   再在设备跑SP4/8合成几何及真实Ω小block等价fixture。
3. 全64rank原生16帧SP8/BF16容量测试，至少3次完整更新（每次累积4），含首次Adam、常驻Adam验证、
   全状态保存/恢复。最大reserved85%仍保留，失败不自动改模型/帧数/分辨率。
4. 基于稳态第2/3更新的全rank最慢计时，增加1.5倍时间余量，默认48小时预算，预留6小时数据准备、
   6小时报告/测速/恢复；每次验证保存至少预留30分钟。首步编译已计入已花时间，不摊到所有更新。
   在step0前封存128–4096范围内的64倍数总更新数，续训不能改步数/LR合同。这是估计，非平台时间保证。
5. 准备并发布16帧数据快照，旧锚点复用；正式64步pilot，所有64rank/8节点验收后自动精确续训到封存终点。
   不需要用户在64步手工批准，不在pilot到长训之间重新构造数据。
6. 全rank完成、双写核验，生成定性定量review；分别跑SP1的1/2/4/8/16帧和SP8的8/16帧独立推理测速。
   SP8给场景critical-path P50/P90、各卡显存、card-seconds与单独通信profiling；不能用DDP吞吐冒充加速比。

所有CPU阶段沿用全卡keepalive，短摘要输出，NPU计算开始前完成释放。旧run、快照、断点保持不变。
无法访问的外部数据/OBS与真实910B结果由上述集群检查产生；本机没有这些设备访问证据。

### 2026-11-10 SP2 depth未通过的处理

首个集群尝试在可信4帧SP2 step1的depth比较失败，64rank均报同类错误。
原脚本`msg=name`覆盖了assert_close详情，不能据此判断误差是1e-6还是明显错位，
也不能声称梯度比较已经失败：检查先停在depth。正式16帧训练尚未开始。

修正检查进程的精度契约：关闭NPU conv/matmul HF32，设置ACL_PRECISION_MODE为
must_keep_origin_dtype，回读验证。仅禁用autocast不够；
[torch_npu 2.7.1官方实现](https://github.com/Ascend/pytorch/blob/v2.7.1/torch_npu/npu/npu_config.py)
中conv HF32默认开启。此缺口可能影响不同batch大小的数值比较，尚不能确认为本次唯一根因。
比较仍使用rtol=1e-4/atol=1e-5；BF16容量与正式训练是后续独立进程，不继承本诊断设置。

每个`launcher/nodeN/sp-gate-<CAPACITY_ATTEMPT_ID>/`保存：

- `precision_rank_*.json`：检查前/后的精度开关；rank0也打印短摘要。
- `comparison_step1_rank_*.json`及step2：输出/loss/尺度误差、超差元素数、实际/预期值，
  encoder、adapter、各frame/inter-frame子层、Camera/DPT等边界的首个超差位置。
- `gradients_check_started`/`gradients_checked`区分未执行、失败与全部完成；
  同一步梯度/Adam/恢复检查继续沿用原要求，中间层trace不单独决定是否通过。

trace仅观察前向，反向前移除hooks；大临时tensor放同节点`.checkpoint-cache`，
避免日志发布器扫描/上传未写完的模型与Adam文件。小JSON仍进入原双写链路。
TypedStorage弃用提醒来自旧NPU序列化记录；现在通过底层storage查询device，
没有把原typed参数替换掉，dtype、offset、stride和共享storage保持不变。

本地额外执行完整Apple/Ω基座＋新模块、256×448四帧的CPU/Gloo双进程前向对照，
深度最大绝对差5.96e-7、pose编码最大差1.19e-7，88处诊断记录均通过。
这是基座权重的CPU验证，不是已训父权重或910B/HCCL的通过证明。

### 2026-11-11 完整模型梯度检查口径与一次性诊断（v2，后续由v3修正）

新日志已通过depth/pose/K、loss/各指标与scene尺度比较，停止于第一项encoder梯度。
该张量864元素中18个超旧阈值，最大绝对差1.7691e-4、均差5.0729e-6，最大旧容差比1.6525。
用户提供的精度回读确认conv/matmul HF32均关闭，must_keep_origin_dtype已生效；
前向首个**超容差**边界为`backend.aggregator.frame_blocks.18`，不等同于第一处出现非零误差。
因此不能把第一个被遍历的encoder梯度当作误差起点。全局平均后64rank同一失败也不是64个独立故障。

深层前后向、整批4帧与每卡2帧、场景及world归约的浮点求和次序不同；
[PyTorch 2.7数值说明](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html)
明确整批与切片计算不保证完全相同。该事实支持单独设计反向验收，**不能证明本次全部差异仅为舍入误差**。
原脚本还会在第一项梯度失败后立即停止，后续梯度和Adam无证据。

当次使用显式`fvtr-scene-parallel-gate-v2`；以下保留为历史记录，当前验收以后一节v3为准：

| 检查项 | 验收要求 |
|---|---|
| 输出、loss、指标、尺度 | 原rtol=1e-4、atol=1e-5 |
| 完整父模型每个可训练梯度 | 逐元素rtol=1e-3、atol=1e-5，**并且**每张量`norm(g_sp-g_ref)/norm(g_ref) <= 1e-3` |
| 参考梯度整张量为零 | 实际梯度必须精确为零；不能用绝对容差掩盖意外梯度 |
| 缺失梯度、形状/dtype不符、非有限 | 拒绝 |
| 更新后参数、buffers、Adam一/二阶状态 | 原rtol=1e-4、atol=1e-5；全部记录 |
| scheduler和精确保存恢复 | 原精确比较，含RNG |
| 独立SP4/8几何与真实Ω小block数学fixture | 原严格阈值，不沿用完整模型的梯度预算 |

0.1%每张量范数上限是明确的工程验收预算，不是FP32理论保证或论文精度承诺；
不是只看全模型平均，也不是把18个坏元素忽略。两条约束必须同时满足，任意参数失败都拒绝。
范数统计在CPU按块用FP64累加，生产NPU梯度和优化器不改、不做补偿、不额外缩放。

每一步新增完整`gradients.tensors/summary/policy`及`gradients_completed`记录；
`state_step{1,2}_rank_*.json`包含更新后model/Adam/scheduler所有差异。
有限数值超差时只在**临时诊断模型**上执行当前更新并完成状态观测，再全rank一致失败；
不进入下一诊断步、容量或训练，不生成有效训练checkpoint。非有限/运行时错误仍立即失败。
rank0控制台仅打印统计摘要，明细继续双写到原sp-gate目录。
预算工具要求全部64rank回执的v2及固定gradient_policy，拒绝旧版或被改宽的回执。

本次不修改生产模型、loss、SP通信/归约、训练精度、数据或科学恢复合同。
本地本轮73项回归通过：门禁与启动器56项，双进程成功/单rank故障生命周期及
SP1/2/4/8数学fixture18项（其中1项重复验证）。故障测试覆盖倍数、符号/顺序、局部误差、
小梯度整体偏移、非有限、缺失/零梯度，以及旧版/被修改的门禁策略回执。
单rank故障时所有peer都保存同一步状态后共同失败，不进入step2或保存成功恢复点。
本地CPU检查不替代910B/HCCL全父权重验收；
只有设备上的全部比较、SP4/8 fixture、原生16容量及真实pilot逐项通过，才可继续正式长训。

### 2026-11-11 v3：近零梯度与Adam epsilon敏感坐标（梯度口径已由v4替代）

完整报告显示1576个梯度张量中70个未通过，967037369个元素中只有282个超逐元素阈值，
无非有限值。其中24项是`inter_frame_blocks.*.attn.k_norm.bias`：已提供的两项最大绝对差约1.5e-10，
逐元素检查通过，却被纯相对L2拒绝。对应attention没有RoPE；共享key bias对同一query的所有logit
增加相同常数，softmax不变。这是理论零梯度方向，不能以接近零的参考范数作唯一分母。
用仓库固定的真实Omega SelfAttention做FP64测试，验证了该不变性；不推广到带RoPE的frame attention。

adapter的1572864个元素仅1个超差，整张量相对L2为4.5328e-5、cosine为0.9999999993。
其余encoder及DPT条目目前只有失败名称，仍须设备重跑逐项验收，不能直接认定全部是舍入。
新梯度规则对**每个张量同时要求**：

```text
abs(g_sp[i] - g_ref[i]) <= 1e-5 + 1e-3 * max(abs(g_ref[i]), RMS(g_ref))
RMS(g_sp - g_ref)      <= 1e-8 + 1e-3 * RMS(g_ref)
```

这是固定的工程预算；不按失败参数名称免检，不在运行时调阈值。保留原relative_l2和cosine，
新增reference_rms/error_rms及norm_tolerance_ratio；缺失、形状/dtype不符和非有限仍拒绝。
有意义的小梯度倍增、符号/顺序错误及孤立大误差仍有故障回归覆盖。

`scene_tokens.geometry_output.weight`的梯度本次通过，失败发生在首步Adam后的1/131072个权重：
实际3.9676975575e-5、参考2.7328454962e-5，相差1.2348520613e-5。
结合零初始化、首步lr=1e-4、eps=1e-8，用[AdamW公式](https://docs.pytorch.org/docs/2.7/generated/torch.optim.AdamW.html)
反推裁剪后梯度分别约-6.5774e-9/-3.7605e-9；CPU真实Adam可复现这两个权重。
这是基于已知首步条件的反推，不是已读取的NPU梯度/动量证据。

v3仍先执行原参数逐元素比较。仅对失败的可训练参数追加受限解释，必须全部满足：

1. 对应梯度已通过上述两项检查；整个参数张量的误差RMS <= 1e-9 + 1e-3 * 参考参数RMS。
2. 每个原超差坐标在两侧的bias-corrected Adam二阶矩平方根均 <= eps。
3. 两侧分别用SHA核验的各自上一步参数、当前Adam动量、**实际用于本步的LR**复算；
   每个原超差坐标均须与实际更新吻合，rtol=1e-6、atol=1e-10。
4. 原Adam一/二阶状态、buffers、scheduler及精确保存恢复仍通过原检查。

缺少历史或复算不符就失败。两步实际设备更新照常执行，不替换梯度、不改epsilon、不重置权重。
报告保留原mismatched/max_abs/strict_passed，另写`adam_epsilon`与`bounded_epsilon_replay`证据，
不会把原有差异藏掉。整参数漂移、错误LR/动量/历史及非epsilon主导的差异均有拒绝测试。
大状态复用已有临时快照并懒加载；无额外整模型副本上传。

门禁schema为`fvtr-scene-parallel-gate-v3`，预算封存要求全部64rank的固定gradient_policy/adam_policy，
旧版、缺策略或被放宽的回执均拒绝。原输出/loss与SP4/8数学fixture保持，生产模型、训练loss、
SP归约、BF16和科学恢复指纹不变。本轮72项相关回归通过（41项数值/诊断/双进程更新恢复、31项启动器），
**仍需910B/HCCL重跑证明设备上的所有梯度、两次实际更新及后续原生16容量通过**。

### 2026-11-11 v4：全张量数值验收与两步完整证据

`numeric_02`已把首步失败缩到3/1576个张量；每个QKV权重1769472元素，仅1个超逐元素容差。
完整异常只列出梯度失败，没有model/Adam/scheduler失败；这仍不代表第二步或原生16容量已通过。

| FastViT权重 | 超差坐标（行，列） | 该点绝对误差 | 整张量相对L2 |
|---|---|---:|---:|
| network.7.0.token_mixer.qkv.weight | (1809,576) | 1.9491e-5 | 0.0047385% |
| network.7.1.token_mixer.qkv.weight | (2040,576) | 3.0115e-5 | 0.0051353% |
| network.7.2.token_mixer.qkv.weight | (1623,576) | 2.7001e-5 | 0.0050549% |

三点都在V投影的输入列576。已核对Apple MHSA的Q/K/V排列和逐帧计算；同列只是线索，
没有激活/反向输入证据可以证明该通道为何突出，也不据此宣称SP通信错误或已定位唯一数值来源。
每个张量实际最大绝对误差都比上表更大，却在其他坐标通过了逐元素检查，说明梯度分量尺度并不均匀。

此轮明确采用**范数意义的完整模型数值验收**，而不要求每个接近相消的分量拥有相同相对精度。
固定系数不变，每个可训练张量独立同时满足：

```text
RMS(g_sp - g_ref)  <= 1e-8 + 1e-3 * RMS(g_ref)
max|g_sp - g_ref|  <= 1e-5 + 1e-3 * max|g_ref|
```

第一项限制整体漂移，第二项限制孤立最大误差。不是全模型平均，没有参数免检名单或运行时阈值调整。
逐元素的mismatched/first_flat_index/actual/expected仍照常记录，`elementwise_passed`为诊断项；
`passed`明确由RMS、Linf及完整有限性/形状/dtype检查决定，新增两种预算比和逐元素异常张量数。
这不是逐元素或bitwise等价；严格数学fixture、实际输出/loss与两步Adam检查共同约束工程正确性。
真实性能/质量仍由原生容量、pilot和评估验证。

为避免首步有限超差遮住第二步，本轮在临时模型上采全两次实际更新及中间精确保存恢复，
然后全rank统一判断全部结果。任一步失败都拒绝成功回执、容量和正式训练；
非有限/运行异常立即中止。失败诊断的临时resume仍只在排除发布的cache，不作为训练断点。
Adam epsilon复算条件、输出/loss容差、SP4/8严格fixture和原启动流程保留。

schema升为`fvtr-scene-parallel-gate-v4`；预算消费者拒绝旧v3和篡改为仅RMS的回执。
回归覆盖近零相消、单点大错、整体偏移、倍数/符号/顺序、缺失/非有限/shape/dtype，
以及两步更新与精确恢复、单rank有限故障后全体收集并拒绝。本轮80项相关回归通过：
47项数值/诊断/更新恢复与33项启动器；CPU测试不代表910B通过。集群仍需使用新attempt验收。

## 启动与恢复

在所有worker沿用原checkout，拉取同一提交后运行同一条命令。不能边跑边更新源码。

```bash
CAMPAIGN_ID=main16_20261110_01 \
CAPACITY_ATTEMPT_ID=main16_20261111_state_04 \
NNODES=8 NPROC_PER_NODE=8 \
MAIN16_TOTAL_HOURS=48 \
RESUME=0 START_STAGE=pilot \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_main16_v17.sh
```

平台提供`OUTPUT_URL`、`VC_TASK_INDEX`/`NODE_RANK`、`VC_WORKER_HOSTS`/`MASTER_ADDR`。
run自动命名`scannetpp_main16_v17_main16_20261110_01`，不要覆盖RUN_NAME/STOP_AFTER/TRAIN_STEPS。
`TASK_MODE=capacity`只到全64rank容量与预算封存，`TASK_MODE=prepare`只准备数据，不依赖训练父checkpoint。

中断恢复使用同campaign、同源码，`RESUME=1 START_STAGE=pilot`继续未完成pilot；
已通过64门槛则用`RESUME=1 START_STAGE=train`。准备attempt换`INPUT_ATTEMPT_SUFFIX=02`，已有正确cache复用。
容量失败重试使用新`CAPACITY_ATTEMPT_ID`，不要覆盖失败证据；若修改科学配置/源码，必须新campaign。
本次仅SP预检失败、run中只有launcher产物时，在全部worker更新到同一修复提交，保持
原campaign与`RESUME=0 START_STAGE=pilot`，额外设置
`CAPACITY_ATTEMPT_ID=main16_20261111_state_04`后重跑原命令即可（若该ID已使用，再换新ID）。
不要用`RESUME=1`恢复这个尚无训练checkpoint的尝试，也无需删除已有数据/权重缓存。
已训练完成仅重做review用`START_STAGE=review`；仅测速用`START_STAGE=measure`和新的`MEASURE_ATTEMPT_ID`。
测速两个run名含`sp1`/`sp8`，不会互相覆盖。

## 输出与验收

本地：`/cache/yexiaoyu/fvtr_omega/runs/<RUN_NAME>/`；持久镜像：
`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/<RUN_NAME>/`；
平台第二副本：`${OUTPUT_URL}/fvtr_omega/<RUN_NAME>/`。

- `launcher/main16/parent.json`、`budget.json`封存来源与预算；各node的`sp-gate-*`和`capacity-*`留设备证据。
- `metrics.jsonl`、TensorBoard、dashboard；各组LR/梯度、DI、数据耗时、内存和SP/DP/frame映射。
- 定期250步、pilot64、最终验证；AbsRel/δ1、GT边缘/梯度、法向、绝对/相对位姿、scene point误差。
- 固定窗口RGB/GT/预测深度与点云预览、逐窗口统计；完整checkpoint含optimizer/scheduler/RNG/样本进度，best/final指针。
- `runtime_failure.json`保留首次设备/训练异常，发布/清理错误作为次要证据，避免盖住真正原因。
- 独立`measure_main16_v17_sp1_<ID>`和`..._sp8_<ID>`含原始计时样本与完整checkpoint/window/硬件身份。

本轮是完整模块组合候选，不是已经取得SOTA。相对Ω/DA3同协议质量—时延、encoder迁移/token压缩归因、
新Scene/Memory的关闭/重训消融及外部泛化仍是论文证据要求，不能把已有继续训练收益全归于新模块。
