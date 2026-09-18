# DL3DV v6：可追溯的训练窗口重采样

v5 已正常训练8步，在取第9步的全局样本198时，某一帧只有550个有效深度点（0.48%），低于每帧1%的既有门槛。该问题在CPU直接读取OBS时完全复现；此前首/中/尾三帧抽查没有覆盖这个窗口。OBS 的 latest/best 仅保存到 step 0，没有保存这8步更新。

v6 从同一份 v4 adapter 初始化，复用已经发布的 v5 输入快照、6366场景和2592个固定验证窗口。模型、两帧256×448、冻结范围、学习率、3000步预算、每500步验证/保存、SP=1均沿用v5；唯一训练协议变化是显式处理稀疏几何窗口。

## 采样和记录

- 每个 sample_index 的首次候选与 v5 相同；不足1%有效几何时，在同一 scene 中沿私有 RNG 继续选择 start/stride，最多16次（含首次）。不变更场景、不减少每卡 batch。
- 成功样本保留最终 frame IDs、frame indices、reference_index=0。完整记录被拒绝候选及各帧有效点、最终选择和读取字节；相同seed/index在不同worker、预取和续训情况下选择一致。
- 网络、权限、对象缺失、相机/数组损坏不触发重采样；16次仍失败会明确报错。验证窗口始终固定且不重采样。
- 此策略改变训练窗口分布，使用 `fvtr-training-v3` 固定版本和尝试上限。v5旧配置保持遇错退出，不能把v6当作v5精确续训；v6自己的续训仍要求策略/world size/计划等契约一致。

每个rank的 `geometry_sampling.jsonl` 随结果双写；rank 0位于run根目录，其余位于 `workers/rankN/`。记录只在训练进程消费batch时落盘，避免把未消费的预取算成训练；`planned_step` 表示计划更新步，`session` 区分重启后重放的样本，事件本身不证明该更新已完成。尝试耗尽的候选清单在异常和launcher日志中。

每个完成更新的全局汇总为 `geometry_resampled_windows` 和 `geometry_rejected_windows`，包含所有rank及累积微批，写入metrics.jsonl、stdout、TensorBoard的 `train/` 标签和dashboard。前者是需要重采样的输出窗口数，后者是拒绝候选总数。拒绝比例可用后者除以“全局输出窗口数+拒绝候选数”；本次24卡每步输出24窗口。`obs_bytes_per_step` 包含失败候选读取，DI_throughput继续只计实际编码token，计时包含重采样与事件记录开销。

## 启动

所有节点更新到同一main版本后，在平台分配3节点、每节点8卡，使用：

```bash
RUN_NAME=dl3dv_full_adapter_v6 RESUME=0 STOP_AFTER=0 \
NNODES=3 NPROC_PER_NODE=8 \
HOLD_NPU_MEMORY=1 HOLD_NPU_MIB=256 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_full_adapter_v6.sh
```

该入口只读取已发布v5输入，不重新审计或下载v4完整断点。首次仍做step 0固定验证；使用新的run目录，不覆盖v5。模型依赖保持 `dependencies/v1`，无需新增预训练模型。节点数可调；确定性采样由全局index决定，精确续训仍固定world size。

之后恢复v6时使用相同run和 `RESUME=1`。结果仍双写当前作业的 `$OUTPUT_URL/fvtr_omega/dl3dv_full_adapter_v6/` 与个人 OBS 的 `fvtr_omega/runs/dl3dv_full_adapter_v6/`；训练本地目录为 `/cache/yexiaoyu/fvtr_omega/runs/dl3dv_full_adapter_v6/`。

## 检查范围

59项CPU/本地测试通过，包括稀疏几何有界重试、固定验证不变、0/2worker一致、恢复后模型与调度器一致、策略变更拒绝续训、重试字节计数、审计日志双写和指标展示，以及既有Gloo/存储/发布测试。真实OBS样本198经一次拒绝后选到同场景frame_00148/00155，有效点27076/25631，归一化通过。以上不替代整场景质量普查或910B/HCCL重采样训练实测。
