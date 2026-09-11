# 与 Spatial4R 的设计对照

参照代码：`D:\workspace\Spatial4R-yanxu-spatial4r_vanilla`，以用户指定的 PathB 启动配置、`doc/ARCHITECTURE.md` 和实际模块/测试为依据。实现覆盖重建加速相关组件；语义单帧混训、多模态输入和 LLM 对齐不在本分支范围。

## 对齐的思想与有意保留的差异

| 环节 | 原项目实际代码 | FVTR-Omega |
|---|---|---|
| 官方 encoder | `model/encoders/fastvit_hd.py`，独立 encoder 和 wrapper | Apple 原码与权重；S4 stride64、1536 维，通过 adapter 到 Ω 1024 维。使用原生网格，不在 attention 前恢复到 patch16 网格 |
| 后端 | 指定 ADS 配置为 9 层 `[local,cross_view×3,temporal,register,temporal,register,temporal]` | 主分支保留 Ω 的 24 组 frame/inter-frame blocks。研究分支复用全部权重，前 4 组使用 frame + cross-view，后续保留 frame blocks，改变 inter-frame 路由。不是照搬 ADS 9 层 |
| 高分辨率 memory | `FastViTHDNativeMultiViewTransformer._build_highres_memory_tokens`：S2/S3、学习 query、Fourier 网格位置、门控 | 独立 `HighResMemory`；默认容量 32/64 queries，两层共享 query blocks。新增模块先用 256 维，投影到 Ω token 维度 |
| 困难采样 | `with_scale.py::_attach_memory_depth_aux`：有效深度池化到 S2、log-depth 边缘分数、hard/easy、query depth 辅助监督 | 独立训练辅助 loss，支持 hard ratio 按 step 线性变化。无效/不足 query 用显式 mask，不把重复补位算有效监督。只在训练使用 GT 选点 |
| 推理精修 | `heads/hr_refine_dualdpt.py`：S2/S3 与 memory 的门控残差，pixel shuffle | 保留 Ω Dense Head 的所有预训练参数；旁路读取 S2/S3 + memory，pixel shuffle 输出全分辨率 log-depth 残差。零初始化最后一层，初始输出等于原粗深度插值 |
| Scene Token | 原代码的 camera/register/memory 前缀跨帧交互 | Ω 已有 16 个 register，baseline 原样保留。研究分支可额外加入 Scene Tokens；`scene` 路由仅让 camera + 新 Scene Tokens 跨帧交互，其余 token 留在本地 |
| 缓存 | 原配置中 frame/cross-view 前置；未把原代码里的 feature 暂存误认为完整时序 KV cache | eval/no-grad 下缓存 encoder、memory 和前置 frame/view 结果。Ω 双向 temporal/global 后段随当前窗口重算；不缓存可能被新帧改变的后段输出 |
| SP 布局 | `mapanything/utils/scene_parallel.py` 与 axis/reference/loss 测试：T-SP、V-SP、动态子组 | 显式 `SceneLayout` / `ShardPlan`；time-major 排列、原始 frame IDs、reference owner、canonical gather。DL3DV loader 在线读取前分片；相机轴由通用接口/算子支持，需对应多相机数据 adapter |
| SP reference | 原测试要求每个 active subgroup 恰好一个参考 token | 一个场景×8卡：global rank0；两个场景×4卡：global rank0、4；四场景×2卡：0、2、4、6。各自为 subgroup-local rank0，不能把每卡局部首帧都设为 reference |
| SP 反向与归一化 | 原 gather backward 明确禁止“先取局部梯度再 all-reduce”；HCCL 使用完整梯度 all-reduce 回退 | 先对同一完整梯度求和再取所属分片；广播参考相机，汇总全场景 sum/count；局部 loss 梯度乘 SP size，再全局平均共享参数梯度 |
| 工程分层 | encoder / wrapper / head / loss / data / training 分离，统一几何输出 | 沿用同一边界，保留 `as_views` 输出。双读双写、校验、日志与恢复继续复用首版实现 |

## SP 场景与子窗口

原仓库还实现了把一个较长输入序列分配到多个子组、形成重叠子窗口的策略，并为每个窗口重设 reference。例如 T=12、SP4/max8 会得到 `[0,8)` 和 `[4,12)`。

本项目的 DL3DV adapter 本身就按 sample index 采样独立场景窗口。研究分支让每个 SP 子组取得一个独立 sample，再完整分片该 sample；不在 SP 层重复引入上述重叠窗口，也不静默复制帧补足卡数。非整除长度选择较小的合法 SP，例如 T=6→SP2、T=3→SP1。这是新的采样协议，与原多子窗口策略不是逐项数值复现。

同一微批的所有子组使用相同 SP size，大小按场景轴长度和合法除数选择，可设置固定值或由 `(seed, microstep)` 确定性选择。每个子组样本编号不同；切换 SP 大小时全局样本计数继续推进。场景内的有效点尺度和损失分母在组内汇总，不能按卡各算各的。

FastViT、FFN、DPT 和精修保持本地计算；需要跨分片的 attention 交换投影后的 K/V。Camera Head 只汇聚小型 camera/register token 特征，不汇聚高分辨率图像/点云。SP autograd 通信结束后才进行共享参数梯度归约，避免与 DDP reducer 交叠。

## 缓存契约

- 每个 cache 实例只属于一个场景流，batch=1；调用方必须提供 scene、reference、预处理版本和每帧不可变 content key。
- 当前窗口始终包含全局 reference；global sequence/time/camera IDs 必须保持唯一、按 time-major 排列。改变 reference、预处理、模型参数/缓冲、设备或 autocast 精度会清空缓存。
- 修改同一 timestamp 的任一相机内容会使该 timestamp 的前置结果重新计算。
- SP=1 或时间轴 SP 时可缓存完整前置 frame/view 结果。相机轴 SP 的 cross-view 需要通信，缓存只保存其之前的 encoder/memory 结果，前置 attention 仍重算。
- 条目数和字节数同时限制缓存；不把缓存写入 checkpoint，不对缓存做训练反向。

## 合并前需要的实验证据

CPU 的数值/梯度/恢复检查证明接口和参考数学实现可运行，不能证明新 attention 路由保留 Ω 的重建精度。新增 memory、精修、Scene Token 和路由均需训练与消融。

先验证主分支 910B 单卡 baseline，再按独立变量依次加入联合微调、多帧、更高输入分辨率、memory+aux/refinement、FVTR/Scene Token、缓存和 SP。当前约 960×536 的 processed 数据不适合通过上采样宣称 1080P；真正的 1080P 实验需要匹配的高分辨率 RGB/标定/监督源。

官方 FastViTHD 的 ConvFFN 仍含 BatchNorm。研究模型固定其运行统计量，即使解除 encoder 冻结也保留这一约定，affine 参数可训练；这是 SP 与 SP1 对照必须一致的条件。
