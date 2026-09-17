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
| 分布式 | SP=1；每 rank 一个完整双帧样本；默认每 worker/node 启动 8 个 NPU 进程 |
| 优化 | AdamW，lr 1e-4，weight decay 0.01，warmup 100，cosine 到 0.1×初始 lr |
| 预算 | 3000 次更新；48 rank 时为 144,000 个双帧训练窗口；不定义完整 epoch |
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

导出只取 `adapter.*`，严格核对层形状、冻结设置和原始两份预训练权重 SHA256。发布的是约 6.3 MB safetensors 和来源 metadata，集群不用为初始化下载 v4 的约 3.87 GB 完整断点。旧 NPU 序列化的 CPU 导出仅用于可信、固定 SHA256 的本项目 checkpoint，不是训练恢复路径。

`RESUME=0` + 新 RUN_NAME：adapter 初始化后重新创建 optimizer/scheduler，重新设置 RNG 和样本编号，先验证 step 0。新训练契约 `fvtr-training-v2` 包含完整 manifest、固定窗口指纹及 adapter 来源。v4 的 optimizer、步数和 RNG 不进入 v5。

`RESUME=1` + 原 v5 RUN_NAME：从双目标恢复完整 v5 状态，保留 optimizer、scheduler、RNG、样本位置和历史；跳过 step 0 重评。不得同时修改数据清单、world size、训练计划或模型冻结设置。数据变化必须另起实验，不可伪装成精确续训。

同一个 step 只写一份完整 checkpoint；latest/best/final 指针可引用同一对象。正常 3000 步计划保存 7 份完整状态（0、500…3000），约 27 GB/目标，另有日志和预览；提前暂停会增加保存点。每处结果都独立发布并校验状态。

## 启动和对照

模型依赖继续复用 `dependencies/v1`，不改旧包，也不需要新模型下载。新输入包放：

```text
本机：D:\workspace\FVTR-Omega-assets\experiments\dl3dv_full_adapter_v5
OBS：obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/dependencies/experiments/dl3dv_full_adapter_v5/
集群：/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_full_adapter_v5
```

上传文件夹内部的 `bundle.json`、`manifests/`、`initialization/`，避免多套一层目录。`scripts/cluster/full_adapter_v5.env` 固定 bundle SHA256，启动时检查全部载荷；可通过 `EXPERIMENT_MIRROR_URL` 增加第二读取来源。2026-09-17 本机可读 OBS，但向此新前缀写入返回 403 AccessDenied；输入包需通过有写权限的环境上传。本机没有提交集群作业。

本次 bundle SHA256：`aae6e27f95de9c6284bae4715e690370d09ade5d9ea99a4691cf3594e21736a1`，解压后约 68.8 MB，只有 5 个文件。2592 个验证窗口全部检查通过，未替换任何窗口；训练前 48 个全局样本也通过在线读取与 CPU 几何检查。

更新到最新 main 后，在两个独立的 ModelArts 作业中分别执行（每个 worker 使用相同命令）：

```bash
# 原版 Ω：原生 DINO 前端 + 原生网格和头，共享 v5 的全部验证窗口。
RESUME=0 NPROC_PER_NODE=8 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/evaluate_omega_reference.sh

# v5：从 v4 adapter 初始化，扩大训练场景。
RESUME=0 NPROC_PER_NODE=8 \
  bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_full_adapter.sh
```

两项作业分别默认使用 `dl3dv_omega_reference_v5` 和 `dl3dv_full_adapter_v5`。参考模型结果位于 `result.json`，训练曲线位于 `metrics.jsonl`、`dashboard.html` 和 `tb/`；每个 rank 在 `evaluations/step_*.json` 保存逐窗口指标、scene/frame ID 和协议 SHA256。每 rank 首个窗口还有 PNG/NPZ 预览。训练第 0 步给出 v4 adapter 在扩大验证集上的起点，不应拿旧 v4 的小验证集分数直接计算提升。

原版 Ω 推理入口已经在 CPU FP32、真实 checkpoint、双帧 256×448 上与上游 VGGTOmega 前向逐张量完全一致；FastViTHD 路径 strict load v4 adapter 并输出有限结果。30 项本地测试通过，覆盖真实 Gloo 1/3/6 进程评估、空 rank、精确恢复、新阶段初始化、固定窗口与 bundle 校验。真实输入包的备用读取、禁止 SDK 初始化的缓存复用，以及 Python compile、shell 语法、diff 检查均通过。以上不代替本次新增入口在 910B/BF16/HCCL 上的实测；原版 Ω 的 token 数和显存需求明显高于当前 hybrid。

## 下一步的判定

先比较同一固定窗口上 Ω reference、v5 step 0 和 v5 best 的深度/相机结果与定性图。扩大数据后的验证指标若继续改善，优先确认收敛趋势再延长预算。若 adapter 明显进入平台且与原版 Ω 的差距仍大，再开独立实验分阶段解冻 FastViTHD/Ω，并使用更小的 backbone 学习率；之后再加入多帧、高分辨率和 SP。每一步都保留速度、显存和精度的可比较结果，训练吞吐不能当作端侧推理延迟。
