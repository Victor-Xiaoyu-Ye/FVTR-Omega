# 独立研究分支的使用范围

分支：`feature/spatial4r-research-modules`，基于主分支 `23f2855`，不自动合并。

`configs/dl3dv_baseline.yaml` 保持原样。`configs/experiments/dormant.yaml` 中 master 开关、memory、refinement、aux、FVTR、cache、SP 均关闭，Scene Token 数为 0。关闭时工厂直接创建原 baseline，不分配研究模块参数。

## 模块与接口

| 文件 | 功能 |
|---|---|
| `models/extensions/memory.py` | S2/S3 learned query memory、Fourier PE、hard/easy query 采样与辅助深度、门控 pixel-shuffle 精修 |
| `models/extensions/routing.py` | 复用全部 Ω 权重的 frame/view/temporal/global/register/scene 路由与局部 Q、全局 K/V |
| `models/extensions/cache.py` | 有界、推理专用、可失效的 LRU |
| `models/research.py` | 组装新模块、reference roles、缓存前段与原生 Ω Heads |
| `parallel/layout.py` | 纯布局规划、动态大小、独立场景编号、time/camera 分片 |
| `parallel/collectives.py` | 进程组、可求导 gather、参考相机广播、统计归约、独立梯度归约阶段 |
| `data/scene_shards.py` | DataLoader worker 在读 OBS 对象前取得分片，无分布式 API |
| `training/extensions.py` | 数据、前向、loss、采样器与 SP 训练的统一接点 |

所有张量依旧是 `[B,V,...]`，V 表示按 time-major 展平的输入图像。多相机调用需提供完整矩形网格的 `sequence_indices/time_ids/camera_ids`；不要依靠张量长度猜测是时间还是相机轴。现有 DL3DV 数据集只产生时间轴布局。

## 将来逐项启用

先使用主分支 baseline 完成集群实测。下面是未来的配置方式，当前没有执行这些集群命令。

脚本支持 `extends` 和显式 `--set dotted.key=value`，集群启动器会透传这些参数。每个研究实验使用新的 RUN_NAME；不能拿改变拓扑/数据/SP 协议的新配置直接 resume 旧 checkpoint。

```bash
# 示例：仅打开 memory、辅助监督和精修，保持原 Ω attention 与 SP1。
CONFIG=/cache/yexiaoyu/FVTR-Omega/configs/experiments/dormant.yaml \
RUN_NAME=dl3dv_memory_trial NPROC_PER_NODE=1 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_baseline.sh \
  --set model.extensions.enabled=true \
  --set model.extensions.highres_memory.enabled=true \
  --set model.extensions.memory_aux.enabled=true \
  --set model.extensions.refinement.enabled=true
```

启用 FVTR：设置 `model.extensions.fvtr.enabled=true`；`front_layers` 限定 1–4，结束于 Ω 第一个 DPT 取特征层之前。`tail_attention` 可选 temporal/global/scene；scene 还要求 `model.extensions.scene_tokens>0`。所有 24 组 Ω block 参数仍会使用，但路由变更需要微调。

启用 SP：设置 `runtime.scene_parallel.enabled=true`，并先开 master；`allowed_sizes=[1,2,4,8]` + `mode=max` 按当前布局选最大合法除数。固定 SP4 用 `[4]` + `fixed`；动态实验用 `random`。DL3DV `data.views=8`、8 卡可对照 SP8 单场景、SP4 双场景、SP2 四场景。

SP 模式使用独立的梯度平均阶段，代替会与 SP 反向通信重叠的 DDP reducer；这仍实现等权场景的数据并行平均。`scene_placement.json` 和每 rank 预览记录 reference owner、rank group、局部索引。物理卡编号仍由集群设备可见性决定，应结合 `LOCAL_RANK` / 可见设备映射核对 NPU0。

更高输入分辨率通过 `data.resolution=[H,W]` 设置，均须为 64 的倍数，且不超过真实图像支持的有效裁剪大小。改变分辨率不自动启用 memory，也不自动启用 SP。

## 训练阶段

1. 原 baseline：前后端冻结，adapter 预热。
2. SP1 下联合微调：先 `freeze_backend=false`，稳定后再 `freeze_encoder=false`；使用研究 wrapper 时 BN 统计始终冻结。
3. 增加帧数/分辨率分别建立对照。
4. 单独加入 memory+query aux、精修，再做 FVTR/Scene Token 消融。
5. 检查缓存与完整重算相同；随后单独验证 SP 不改变目标和梯度。

默认辅助 hard ratio 为 0.7；可指定 `hard_ratio_end` 与 `schedule_steps` 做线性变化。GT 仅用于训练采样与监督；推理精修不需要 GT。置信度投影沿用 baseline 的冻结约定，当前不新增 confidence loss。

## 已执行检查与边界

- 原 baseline 回归及新模块共 21 项单元测试通过，包括 BN 统计冻结、矩形网格/ID 校验与配置默认关闭。
- 8 进程 Gloo 对照覆盖 SP2/4/8、T/V 两轴、五种 attention、输出/输入梯度/参数梯度、canonical gather、reference、尺度与 loss；36 个分片对照包含整个分片无有效深度，另验证了单 rank 读取失败传播到所有 rank。
- 真实 trainer 的 8 进程小模型实验完成动态 SP、双目标保存、进程退出后恢复，最终权重与不中断训练一致。
- 完整官方预训练模型完成 CPU FP32 前反向；memory/query/refinement/position/scene 参数获得梯度；新帧加入后的缓存结果与完整重算一致；改权重后缓存失效。

完整模型 smoke 用少量 query 控制检查成本，分布式对照用小尺寸真实 Ω blocks。尚未执行完整大模型的多卡 NPU/HCCL、BF16、910B 性能或收敛实验。数学对照不意味着重新路由后的预训练模型已经保持原精度。

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python tests/distributed_scene_check.py --output /path/sp_math.json
PYTHONPATH=src python tests/distributed_training_check.py --output-dir /path/new_unique_test_dir
python scripts/smoke_extensions.py --deps /path/dependencies/v1 --device cpu --output /path/extensions.json
```

仅显式运行诊断脚本会在内存中启用被测模块；它们不改默认配置、不提交集群作业。
