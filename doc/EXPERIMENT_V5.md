# DL3DV full-data adapter v5

目的：扩大场景覆盖，判断低密度 FastViTHD token 接入冻结 Ω 后的泛化能力。v4 已跑通 48 个 DDP rank / 200 步，但只使用 28 个训练场景；训练与验证误差有差距，还不足以断言完整数据上的能力。v5 先保持结构和可训练参数不变，不同时引入联合微调、高分辨率、更多帧或 SP。

## 固定配方

| 项目 | 设置 |
|---|---|
| 输入 | 每样本同场景 2 帧，256×448，首帧为参考 |
| 采样 | 场景均匀采样；帧列表中的 stride 1–8；全局样本编号决定随机性 |
| Encoder | 官方 Apple FastViTHD S4，stride 64 / C1536，冻结 |
| 适配器 | LN → Linear(1536,1024) → LN，1,579,008 个可训练参数 |
| 后端 | Ω 416-Reproduction 的完整 Transformer、Camera Head、Dense Head，冻结 |
| 初始化 | v4 best 第 200 步，只导入 adapter；其余模块从原始预训练包加载 |
| 分布式 | SP=1；本次 3 节点 × 8 NPU = 24 rank；每 rank 一个完整双帧样本 |
| 优化 | AdamW，lr 1e-4，weight decay 0.01，warmup 100，cosine 到 0.1×初始 lr |
| 预算 | 3000 次更新；24 rank 时为 72,000 个双帧训练窗口；不定义完整 epoch |
| 精度 | BF16 autocast；几何与 head 的必要路径 FP32；梯度裁剪 1.0 |
| 验证/保存 | step 0，然后每 500 步；最佳模型按固定验证集 depth_absrel |
| 未启用 | High-Res Memory、Scene Parallel、缓存、新 Scene Token、语义/LLM step |

冻结后端仍要保留对输入 token 的反向传播。当前冻结模块处于 eval 模式，activation checkpointing 的开关不会触发后端训练模式的重算路径。每张图 28 个 patch token；原版 Ω 在同输入下为 448 个。16 倍是图像 token 数比例，不是实测推理加速倍数。

## 数据和验证

数据规模、排除项和固定窗口数量见 [DATA.md](DATA.md)。保持原 pilot 32 个场景的 train/val 归属；所有新场景按同一场景哈希规则分组，禁止按帧随机划分。

完整训练索引来自五种模态对象名的交集，每场景抽查首、中、尾三帧，检查原始几何与 256×448 缩放后的有效比例。训练时继续逐样本验证；三帧抽查不能保证所有帧都无缺陷。数据错误会显示 scene/frame/sample ID 并退出，不自动替换样本。

每个验证场景固定四个双帧窗口，覆盖不同时间位置和 stride。协议文件同时锁定 manifest SHA256、分辨率和 frame ID。发布前逐窗口真实读取、解码和归一化检查；如需替换无效几何窗口，只能在发布前同场景内确定性重建并记录。网络错误不触发替换。训练期间窗口不变。

各 rank 处理 `range(rank, total_windows, world_size)`，无补齐、无重复；用指标总和/窗口总数全局归约，支持不等长分片和空 rank。每场景窗口数相同，因此场景权重相同。换卡数不改变验证集合，但 BF16 和浮点归约仍可能产生微小数值差异。

深度 AbsRel/δ1、depth_log_l1、camera translation L1、camera rotation degree 和总损失沿用统一场景尺度的原始预测评价，不做逐帧 scale/shift 对齐。DL3DV 监督属于来源版本未核实的伪几何；这是微调回归协议，不是独立扫描真值 benchmark 或 zero-shot 结果。

## 新实验与恢复

v4 best 的原始完整 checkpoint 已在本机 D 盘下载并验证：

```text
step: 200
checkpoint SHA256: 02b711c2bd224abec1d694feae102dad48c24132d3a3709c3b1d8da92153da72
adapter SHA256: 57d7f05fcd0aedf9d3cb26012a05bc3238332c3ddca776d9d4e8652515620c9e
```

导出只取 `adapter.*`，严格核对层形状、冻结设置和原始两份预训练权重 SHA256。首次准备由集群 node 0 下载一次 v4 的约 3.87 GB 完整断点，导出约 6.3 MB safetensors 和来源 metadata；其他节点和后续作业只读取导出的 adapter。旧 NPU 序列化的 CPU 导出仅用于可信、固定 SHA256 的本项目 checkpoint，不是训练恢复路径。上面的 adapter SHA 是本机导出记录；集群导出的文件由新 bundle 固定，来源 checkpoint 不变。

`torch_npu` 的 `torch.load(..., mmap=True)` 包装要求文件名为字符串；导出与 Ω 权重加载入口均先将文件路径转为 `str`，保留 mmap、CPU 映射及原有校验。若旧代码在 adapter 导出报 `f must be a string filename`，这是准备阶段失败，尚未进入 v5 训练；所有节点更新同一 main 后仍用 `RESUME=0` 重试原命令。末尾的 `Preparation memory released` 是异常清理，不是故障起点。

重试时保留各节点 `.building/`：已下载的 checkpoint 在 SHA256 匹配时直接复用，逐场景审计也有缓存。多节点流程尚不支持从“仅剩 adapter 导出”的阶段直接续接，会重新协调分片审计与实读验证窗口；完整双份快照发布成功后才能整体跳过准备。若平台重建节点并清空 `/cache`，本地缓存无法保留。

`RESUME=0` + 新 RUN_NAME：adapter 初始化后重新创建 optimizer/scheduler，重新设置 RNG 和样本编号，先验证 step 0。新训练契约 `fvtr-training-v2` 包含完整 manifest、固定窗口指纹及 adapter 来源。v4 的 optimizer、步数和 RNG 不进入 v5。

`RESUME=1` + 原 v5 RUN_NAME：从双目标恢复完整 v5 状态，保留 optimizer、scheduler、RNG、样本位置和历史；跳过 step 0 重评。不得同时修改数据清单、world size、训练计划或模型冻结设置。数据变化必须另起实验，不可伪装成精确续训。

同一个 step 只写一份完整 checkpoint；latest/best/final 指针可引用同一对象。正常 3000 步计划保存 7 份完整状态（0、500…3000），约 27 GB/目标，另有日志和预览；提前暂停会增加保存点。每处结果都独立发布并校验状态。

## 启动和对照

模型依赖继续复用 `dependencies/v1`，不改旧包，也不需要新的预训练模型。用户无需本地上传输入包；首次 `train_full_adapter.sh` 自动在集群完成审计、导出和发布。新输入放：

```text
OBS：obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/dependencies/experiments/dl3dv_full_adapter_v5/
集群：/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_full_adapter_v5
第二份：$OUTPUT_URL/fvtr_omega/inputs/dl3dv_full_adapter_v5/
```

`configs/dl3dv_full_adapter_inputs.json` 固定数据源、pilot SHA、场景/帧/划分目录指纹、采样参数和 v4 checkpoint SHA。首次各节点以 `index % NNODES` 分片审计场景，三节点各负责约 2126 个候选；node 0 汇总并检查无重复/遗漏及目录指纹，再生成同一份固定验证窗口。窗口按场景再次分片，各节点实读自己的部分；全部窗口验证覆盖且通过后，node 0 导出 adapter 并发布。分片阶段通过作业专属共享 OBS 交换带 SHA256 的结果；任何节点失败会通知其他节点。

最终输入写到 `snapshots/<bundle_sha256>/`，每份载荷上传后回读校验，最后写 `ready.json`；两个目标独立尝试。node 0 只有确认两份都成功后才发布作业 `release`，其他节点再校验读取并进入训练。已有完整输入直接复用，节点数变化不会改变既有数据/验证集合。训练/参考评估还在所有 rank 间核对契约；代码版本另在各节点 launcher 日志记录。

`OUTPUT_URL` 可能是支持写入但禁止 rename 的挂载目录。ready 标记先在本地生成，再复制到输出目的地并回读核验，不在挂载内执行 `.partial → ready.json` 重命名。如果旧版在此处报 `Operation not permitted`，不能因此跳过第二份发布；更新代码后会复用已经成功的个人 OBS 快照，补齐当前作业的副本。

2026-09-18 已从个人 OBS 实读验证集群发布的 bundle `3f9ba70906dbd7309630b5d836be1929923d553e35f49ae4857fe1e8204b7833`：四个输入文件 SHA256 与配方检查全部通过，6366 场景、2,158,650 帧、2592 固定窗口，验证 metadata 记录 3 节点全部解码通过。此快照已包含导出的 adapter。此次重跑仍用 `RESUME=0` 和原 RUN_NAME；正常会跳过场景审计、窗口验证及 v4 完整断点下载/导出，只校验读取快照并完成双写，再进入训练。不要删除已发布的快照。

准备中间结果保存在各节点本地同级 `.building/`；正确的逐场景审计缓存可复用。分片结果写个人 OBS 的 `runs/$RUN_NAME/launcher/input-preparation/$MASTER_ADDR`，每个节点有独立状态与结果，使用 SHA256 校验；不能用节点本地 `OUTPUT_URL` 挂载目录协调其他节点。等待有 `INPUT_WAIT_SECONDS`（默认 21600 秒）上限。首次同一输入前缀仅启动一个准备/训练作业；节点分片并行，最终快照仍只有 node 0 发布，不提供跨独立作业写锁。

所有节点准备期间默认启动一个独立显存占用进程，覆盖该节点的 `NPROC_PER_NODE` 张卡，每张 `HOLD_NPU_MIB=256` MiB。显式 `HOLD_NPU_MEMORY=1` 开启，`=0` 关闭；默认已开启。分配失败则作业报错，未确认全部卡分配完成不会进入准备；准备结束先停止并等待该进程退出，释放后才启动 torchrun。launcher 退出、SIGINT/SIGTERM 会清理；父进程消失时占用进程也会退出。状态随日志双写在 `launcher/nodeN/memory-hold-*/status.json`。这是有限的显存保留，不循环制造计算；是否满足平台空闲判定须以平台实际规则为准。

本机已有 6366 场景、2592 验证窗口的检查记录；集群会重新实际检查，不直接信任本机的包 SHA。由于审计时间等元数据可能不同，集群 manifest/window/bundle 的文件 SHA 以首次 ready 为准，逻辑场景/帧划分必须匹配已审计目录指纹。窗口检查不启用 repair，失败就停止。后续作业复用已发布版本，resume 不允许重新构建输入。

更新到最新 main 后，在两个独立的 ModelArts 作业中分别执行（每个 worker 使用相同命令）：

```bash
# v5：首次自动生成、双写、校验输入，再开始训练；平台分配 3 节点。
RUN_NAME=dl3dv_full_adapter_v5 RESUME=0 STOP_AFTER=0 NPROC_PER_NODE=8 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_full_adapter.sh

# 输入发布完成后，独立作业运行原版 Ω 对照。
RUN_NAME=dl3dv_omega_reference_v5 RESUME=0 NPROC_PER_NODE=8 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/evaluate_omega_reference.sh
```

也可单独执行 `prepare_full_adapter_inputs.sh`，同样按节点分片，完成即退出；这样可以先跑 Ω 对照。若自行使用 CPU 环境准备，显式设 `HOLD_NPU_MEMORY=0 NNODES=1 NPROC_PER_NODE=1`。默认主流程仍是同一个三节点训练任务。节点数优先采用显式 `NNODES`，其次平台 `VC_WORKER_NUM`，缺少两者时 v5 默认 3；每节点进程数默认 8。平台存在时校验节点数、node rank、host 列表，冲突提前失败。换节点数只需更改平台分配及相应覆盖值，分片和 DDP 均不写死三节点。

节点数变化意味着全局 batch 变化：当前为 `节点数 × 每节点卡数 × accumulation_steps × scenes_per_rank` 个窗口。保持 3000 步时训练总样本量随之变化，比较实验时需记录预算。新实验支持不同节点数；同一断点的精确 resume 仍要求 world size 与训练契约不变。跨 world size 的弹性续训未实现，不能自动改变采样/RNG 后仍宣称精确恢复。

两项作业分别默认使用 `dl3dv_omega_reference_v5` 和 `dl3dv_full_adapter_v5`。参考模型结果位于 `result.json`，训练曲线位于 `metrics.jsonl`、`dashboard.html` 和 `tb/`；每个 rank 在 `evaluations/step_*.json` 保存逐窗口指标、scene/frame ID 和协议 SHA256。每 rank 首个窗口还有 PNG/NPZ 预览。训练第 0 步给出 v4 adapter 在扩大验证集上的起点，不应拿旧 v4 的小验证集分数直接计算提升。

原版 Ω 推理入口已经在 CPU FP32、真实 checkpoint、双帧 256×448 上与上游 VGGTOmega 前向逐张量完全一致；FastViTHD 路径 strict load v4 adapter 并输出有限结果。当前测试覆盖真实 Gloo 1/3/6 进程评估、精确恢复、三节点分片准备与两节点复用、覆盖/校验和/失败传播、显存分配和清理控制（模拟 NPU）、双副本故障及可变节点配置；另以三场景合成数据实跑审计、窗口解码和汇总脚本。实际完整输入包也经过本地双份发布和三份节点缓存读取检查。以上不代替 910B/BF16/HCCL/MoXing 以及平台显存空闲规则实测。

## 下一步的判定

先比较同一固定窗口上 Ω reference、v5 step 0 和 v5 best 的深度/相机结果与定性图。扩大数据后的验证指标若继续改善，优先确认收敛趋势再延长预算。若 adapter 明显进入平台且与原版 Ω 的差距仍大，再开独立实验分阶段解冻 FastViTHD/Ω，并使用更小的 backbone 学习率；之后再加入多帧、高分辨率和 SP。每一步都保留速度、显存和精度的可比较结果，训练吞吐不能当作端侧推理延迟。
