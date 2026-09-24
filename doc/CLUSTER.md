# 集群 protocol：低分辨率/SP=1

本项目参考 VggAE_Diffusion 的 ModelArts 工作方式，保留输入输出、恢复和分布式约定；不继承视频生成实验目标或其旧运行参数。

## 本地与持久路径

- Repo：建议 `/cache/yexiaoyu/FVTR-Omega`。
- 依赖：`/cache/yexiaoyu/fvtr_omega/dependencies/v1`。
- 临时运行目录：`/cache/yexiaoyu/fvtr_omega/runs/$RUN_NAME`。
- 个人 OBS 依赖：`.../y50046448/fvtr_omega/dependencies/v1/`。
- 持久结果：`.../y50046448/fvtr_omega/runs/$RUN_NAME/`。
- 平台结果：`$OUTPUT_URL/fvtr_omega/$RUN_NAME/`。

`/cache` 随任务释放，不能作为唯一副本。依赖根目录只有权重、manifest、来源和校验清单，不放原始训练数据。用户上传本地依赖包后，启动器逐文件校验并拉取到各节点本地；不需要集群访问 Hugging Face。

依赖与结果目录统一使用下划线 `fvtr_omega`，默认路径与用户的上传、下拉目录一致，无需覆盖 `DEPS_URL` 或 `FVTR_DEPS`。启动日志记录入口绝对路径、Git revision，以及依赖路径取自 default 还是 environment，便于发现旧节点代码或残留环境配置。

依赖准备优先读取本地 `bundle.json`，验证 schema、必需文件、相对路径、唯一条目和所有文件 SHA256；全部通过时不导入 MoXing/OBS SDK。旧 receipt 或仅有文件不能跳过校验。缺失、损坏或本地 manifest 非法时仍走主/镜像下载与校验，失败阻止训练。依赖按本地 bundle 固定；若远端同名 bundle 有更新，用 `DEPS_REFRESH=1`（CLI 为 `--refresh`）显式刷新，刷新失败不会退回旧包冒充成功。

## 启动阶梯

2026-09-24更新：平台会回收持续两小时利用率低于2%的任务，仅占显存未能避免此次回收。分配NPU的所有长CPU工作默认使用 [统一计算保活入口](CPU_JOBS.md)，每节点每卡独立持续GEMM、记录同步心跳和npu-smi；真实模型启动前退出并释放。补齐、依赖/实验输入准备及独立prepare入口已接入，下文较早“仅保留256MiB”描述以此更新为准。

1. 在目标镜像检查匹配的 torch、torch_npu、torchvision、CANN、MoXing。安装脚本将已安装的三个核心 Python 包版本写入临时 pip constraints，依赖冲突时失败，避免替换平台配套版本。
2. 单卡预训练接口 smoke：`python scripts/smoke_model.py --deps "$FVTR_DEPS" --device npu --bf16 --output smoke.json`。
3. 单卡真实在线数据：`NPROC_PER_NODE=1 STOP_AFTER=2` 启动 baseline，检查 loss、梯度、预览与两处输出。
4. 使用同一 RUN_NAME、`RESUME=1` 完成恢复验证。不要修改数据指纹、world size、分辨率、优化器或训练计划。
5. 使用新 RUN_NAME、`NPROC_PER_NODE=8` 验证 DDP；每个 rank 仍有完整场景，reference 是本样本第一个输入视图。
6. 确认以上步骤后再正式训练、扩大 manifest、增加帧数。SP 和高分辨率是之后的独立改动。

2026-09-17：v4 已完成 6 节点 × 8 NPU、200 步，48 rank 均完成，6 个 launcher 退出码为 0，读取到的 54 份发布状态均为 synced。下一项是 [v5 全量可用场景实验](EXPERIMENT_V5.md)：本次 3 节点 × 8 NPU，保持冻结模块和双帧输入，另起 RUN_NAME，仅从 v4 初始化 adapter，不恢复旧优化器。`train_full_adapter.sh` 首次在集群 node 0 自动准备和双写输入，其他节点等待校验后训练，免本地上传。只准备输入可运行 `prepare_full_adapter_inputs.sh`；输入存在后，同窗口原版 Ω 对照使用 `evaluate_omega_reference.sh`。SP 仍为 1。

`NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT` 可显式配置；默认读取 ModelArts `VC_WORKER_NUM/VC_TASK_INDEX/VC_WORKER_HOSTS`。不能把 torchrun world size 当 SP size，也不能默认每个 node 都是 rank 0。

启动时检查平台节点数、host 列表、node rank 和覆盖值，冲突即失败，并打印实际 world size。v5 无平台节点数/显式覆盖时回退 3 节点；原 pilot 默认不变。固定评估集合不随节点数改变；训练全局 batch 会随 world size 改变，必须记录比较。不同节点数可用于新 run；已有 checkpoint 的精确 resume 仍拒绝 world size 变化。所有 rank 在模型创建前核对训练契约/评估协议，发现不同输入或配置直接退出。

分布式入口由选定的 `PYTHON_BIN` 执行 `scripts/launch_distributed.py`，直接调用官方 `torch.distributed.run.main`（与 torchrun console entry point 相同）。避免 `python -m` 经 runpy 再执行已被设备插件导入的模块；不会关闭设备插件自动注册，也不屏蔽 RuntimeWarning。

## Python 包与预训练文件

运行时包以仓库根目录 `requirements.txt` 为准，`pyproject.toml` 动态读取同一清单。`install.sh` 安装清单时保护平台核心包版本；不要额外从通用 PyPI 升级 torch/torch_npu/torchvision。OBS SDK 已包含在清单；MoXing 由平台提供，未安装时运行代码可切换到 SDK，但需要显式 OBS 凭据。

Python 包安装可使用集群内部 pip 镜像。若镜像完全禁止访问包源，需事先准备与其 Python/CPU 架构匹配的 wheels，并配置 `PIP_NO_INDEX=1` / `PIP_FIND_LINKS`；editable 安装的构建依赖 `setuptools>=68` 也必须可用。当前模型依赖包不是 Python wheelhouse。

模型加载仅从 `FVTR_DEPS/checkpoints` 读取两份已经准备的文件：`fastvithd_apple.safetensors`、`vggt_omega_1b_416_reproduce.pt`。没有其他预训练文件的运行时下载，也不需要 Hugging Face token。启动前若本地依赖未准备齐，`prepare_dependencies.py` 仍会从指定 OBS 依赖目录拉取；在线训练数据和双目标发布同样需要 OBS 网络与权限。

## 写入与读取

v7 的当前命令、分组学习率和输出见 [有限解冻实验](EXPERIMENT_V7.md)。其30步 smoke 和2000步正式训练使用同一预算契约，可用 `RESUME=1` 连续恢复；不要把 `train.steps` 改成30。新入口复用固定 manifest/windows，仅 node0 导出 v6 adapter，避免再次扫描数据；双写/回读成功后所有节点开始训练。

模型状态先写本地临时文件，然后原子 rename。远端 checkpoint 名称不可变、带 step 与唯一 ID；latest/best/final JSON 指针最后发布。两处目标各自记录增量复制进度；一处失败仍尝试另一处，周期重试，最终失败退出码非零。

上传从同文件系统的稳定快照读取；不可变 checkpoint 优先使用硬链接。网络复制不持有训练日志/保存锁，已同步的文件按目标独立跳过。

恢复按当前输出→个人镜像尝试完整 pointer+checkpoint 对，核验 SHA256、step 和不可变训练契约。两处失败时拒绝从零启动。`DEPS_MIRROR_URL` 为依赖包提供可选备用路径；数据的 RGB/camera 根和 depth/mask 根是不同模态，不是副本。

checkpoint 含全模型、optimizer、scheduler、每 rank RNG、已消费微批次和指标历史；BF16 无 GradScaler，当前无 EMA。resume 恢复历史后继续记账，旧本地日志另存，避免把超出恢复 step 的记录混入当前曲线。

每 rank 状态/预览放独立目录；节点 launcher 日志和 NPU 日志独立发布，避免 rank 间覆盖。旧 pilot 验证量为每 rank 两个样本；v5 使用单独固定的窗口清单，总验证集合不随 world size 改变，逐窗口指标保存在各 rank 的 `evaluations/`。step 0 验证后以及每 500 步保存完整状态；同一步的多个指针共用一个 checkpoint。

## 指标解释

所有训练入口通过公共 trainer 默认输出 `DI_throughput`，沿用参考仓库 `VggAE_Diffusion/scripts/scale/R7_README.md` 的原始 `tokens/s/npu` 口径，以及 `train_r7_window_diffusion.py` 的同步后最慢 rank 更新计时。当前计数对象为 FastViTHD 实际输出到 Ω 接口的图像 patch tokens，包含参考帧，排除通道维、camera/register 等前缀、Transformer 层数和反向重计算；不是输入像素数。

```text
每 rank 更新 token 数 = Σ微批次 (实际场景数 × 实际帧数 × patch_tokens_per_view)
DI_throughput = 各 rank 更新 token 数的均值 / 最慢 rank 更新秒数
```

DDP 每卡等量时就是本卡 token 数/秒，不乘 world size，不除以 1000 等额外缩放。当前 256×448 双帧、每卡 1 场景、累积 1 次：每卡更新计 1×2×28=56 tokens；3 节点 × 8 卡仍为 `56/seconds`，全局图像吞吐为 `48/seconds`。改节点数、分辨率、帧数或梯度累积后按实际 batch 和模型输出自动计数。计时含在线读取等待、前向、反向、优化器和设备同步，验证/保存/日志工作在计时区间外；首步编译开销保留，不悄悄滤除。

rank 0 每次更新打印 `step=... DI_throughput: 123.45 tokens/s/npu`，`metrics.jsonl` 使用数值键 `DI_throughput`，另有 `DI_throughput_unit`、`DI_token_basis=encoder_patch_tokens` 和 `patch_tokens_per_step_per_rank` 便于核对。TensorBoard 使用精确顶层 tag `DI_throughput`，dashboard 同步展示带单位的曲线。所有文件沿用现有双写目录；CPU/CUDA 检查的单位分别标为 `tokens/s/cpu`、`tokens/s/cuda`。续训从下一步开始记录新字段，不回填旧日志；模型、训练配置和恢复契约不因此改变。

后续新增训练必须沿用公共实现。接入 SP 时应传入本 rank 独占的原始 patch token 数，不能把 all-gather 后的整场景副本重复计数；新增 query/memory token 数应另外记录。改变 token 数时，必须同时看全局图像吞吐、分辨率与帧数，不能仅以 DI_throughput 的升降判断重建加速效果。

`global_images_per_second` 是训练更新期间的全局图像吞吐，包括在线数据等待与前向/反向/优化器，不包含验证和 checkpoint 保存。它不是推理 FPS，也不是端侧延迟。另记录 data_seconds、OBS bytes、梯度、学习率、显存、验证耗时；最近一次本地完整断点保存/校验/同步耗时在 `checkpoint_timing.json`。`dashboard.html` 可与 samples 文件夹一起下载查看；TensorBoard 指向 `tb/`。

深度 AbsRel/δ1 对清理后的 DL3DV 伪深度计算，使用与相机平移一致的场景尺度；当前指标不能代替独立扫描真值上的重建评价。微调验证集也不能作为 zero-shot 结果。

## 当前边界

### v5 输入准备没有进入训练

旧版 `train_full_adapter.sh` 只在 node 0 审计 6378 个候选场景、实读固定验证窗口，其余节点等待。用户确认平台会在空节点两小时后停止作业；`STOP_AFTER=0` 不是停止原因。按用户最终要求，保留同一个三节点训练任务：所有节点分片处理场景和验证窗口，再校验汇总；每个节点的每张卡在准备阶段默认保留 256 MiB 显存缓冲区，正式训练前退出独立占用进程并确认释放。设置与释放协议见 [v5 实验](EXPERIMENT_V5.md)。

分片审计完成标志是各节点的 `MANIFEST ...`，汇总并发布完成后输出 `Experiment inputs verified: ...`；每个节点显存占用进程退出后才进入 torchrun。逐场景 `frames/valid` 日志不是训练 step。占用显存是否满足平台的空闲判定需要集群确认，CPU 测试不能证明这一点。

2026-09-17 的一次 v5 作业使用 `96e0e8a`：个人 OBS 日志只记录 720 个成功场景和 5 个异常，后者包含 3 次非数据故障（两次 `error return without exception set`、一次 `cannot commit - no transaction is active`）。node 1/2 仍在等输入，17:29–17:30 后三节点发布状态不再更新，未见退出码或训练指标。平台终止原因来自用户确认；读取异常的具体 SDK 根因仍未确认。

已修正 MoXing 列目录后的逐文件 `is_directory` 查询：使用官方 `list_directory(..., remove_sep=False)` 保留的目录标记，避免对全量帧对象额外执行 metadata 请求（[官方接口说明](https://github.com/huaweicloud/ModelArts-Lab/blob/master/docs/moxing_api_doc/obsolete/MoXing_API.md)）。准备阶段的 MoXing 调用在进程内串行保护，降低共享缓存并发风险；OBS SDK 仍可并行，训练 DataLoader 与后台发布的并发策略不变。该保护是针对已观察异常的缓解，尚未在此集群版本验证其根因。

审计日志包含 `AUDIT [本节点完成数/本节点总数]`；I/O/运行时错误立即写 `.failed.json` 和完整 traceback，取消尚未开始的场景，不再标成 EXCLUDED 扫完整库后才失败。真正的无效几何仍按原协议排除。已有正确的逐场景审计缓存保持可复用，逻辑场景/帧划分不变；首次发布的文件指纹由汇总后的实际文件固定。

输入准备状态改为共享个人 OBS 下的 `runs/$RUN_NAME/launcher/input-preparation/$MASTER_ADDR/nodeN/status.json`（另保留 node 0 的顶层 status），避免节点本地 `OUTPUT_URL` 使其他节点读不到状态。ModelArts 的主节点 hostname 随作业变化；手动使用固定 master IP 且复用 RUN_NAME 时，设置 `EXPERIMENT_STATUS_URL` 为本次作业专属共享 OBS 前缀。分片结果、计划和 release 都检查配方与节点数，一处失败不得发布完整输入。

### 有效点数异常诊断

`Less than 100 valid points in a scene` 不一定表示原始深度稀疏。默认 loader 在 CPU 上已经要求每帧有效比例至少 1%。PIL 的 mode `1` 可把 bool 真值输出为字节 255，因此 mask 缩放现在使用 0/1 灰度，返回标准 bool；几何、loss 分母和 δ1 计数均显式转 INT32 后累加。逻辑过滤规则、100 点保护阈值和采样顺序不变。报错会包含 scene/frame/sample ID 以及 CPU/device 点数。

更新源码后，可先在单卡运行无需权重的在线检查；默认包含与训练相同的两个 DataLoader worker，检查真实样本计数及 CPU/NPU 场景尺度：

```bash
python /cache/yexiaoyu/FVTR-Omega/scripts/check_data_geometry.py \
  --manifest /cache/yexiaoyu/fvtr_omega/dependencies/v1/manifests/dl3dv_pilot32.json \
  --device npu --workers 2 --samples 2 \
  --output /cache/yexiaoyu/dl3dv_geometry_check.json
```

报告保留原 bool 求和、显式 INT32/FP32 求和以及 CPU 参考值。可通过 `--sample-index` 指定报错样本编号；DDP 第一个微批次、每卡一个场景时编号等于 rank。此工具不自动跳过失败样本或下载模型。失败发生在首个 checkpoint 之前时，重启训练应使用新 RUN_NAME；没有完整断点不能设置 RESUME=1。

### 依赖成功后进程段错误

2026-09-16 集群报告 `All dependencies staged and SHA256 verified` 后，`prepare_dependencies.py` 进程 SIGSEGV。该日志位于脚本最后一步，提示问题可能发生在原生 SDK 退出阶段；没有 native backtrace，尚不能确定 MoXing、OBS C SDK 或 MemArts 中的具体故障位置。完整本地包现在走不初始化 SDK 的路径，日志应为 `All local dependencies SHA256 verified; no OBS client initialized`。此修复避免不必要的远端访问，不代表已修复集群原生库本身；首次远端下载和结果发布仍使用平台 SDK。不会忽略非零退出码或用强制成功退出掩盖段错误。入口默认开启 `PYTHONFAULTHANDLER=1`，后续故障保留更多调用栈。

其他节点若只出现 runpy 的模块预加载警告，不能据此认定也是 SIGSEGV；各节点独立准备依赖，一个节点退出后，其余节点可能继续进入 rendezvous 等待。重跑前需确认所有节点使用同一份最新代码。

本机只具备 CPU 和 OBS SDK。v4 的 48-rank 集群训练和发布已经有完成记录；v5 新增初始化、固定验证、集群输入准备和原版 Ω 入口仍需在 910B 上验证。CPU/Gloo 检查不等同于新增路径的 NPU/HCCL/MoXing 证据。本机没有自动提交集群作业。新输入在集群生成并发布，用户不需要从本机上传压缩包。
