# v7：有限解冻 Ω

本阶段检验：允许低密度 FastViTHD tokens 调整 Ω 尾部和 Camera Head，能否缩小 v6 的位姿差距并保住深度。v6 的固定验证 AbsRel=0.206217、δ1=0.719202、旋转误差=2.546807°、平移 L1=0.020474；原版 Ω 同协议分别为 0.203984、0.608191、0.189074°、0.006606。

## 已完成结果（2026-09-20）

3×8 910B、2000步已完成；24 rank complete、3 launcher exit0、27发布回执synced。9次验证均覆盖相同2592窗口，step0与v6最终逐窗口旧指标完全一致。最佳深度和最佳位姿都在step2000。

| 验证指标 | v7 step0 | step2000 |
|---|---:|---:|
| 深度AbsRel↓ | .206217 | .203679 |
| δ1↑ | 71.9203% | 72.4902% |
| 平均旋转误差↓ | 2.546807° | 2.344052° |
| 归一化平移L1↓ | .020474 | .019772 |
| 相对首帧旋转↓ | 4.866192° | 4.640885° |

当前配方已接近平台：最后500步深度仅改善.15%，相对旋转改善.36%，最后250步相对旋转仅改善.016%。首帧误差已经降至.054809°，非首帧仍4.641592°；位姿目标未达到。冻结范围/梯度日志正常，不支持将收益小解释为未解冻。也不能把深度接近Ω当作整体重建达到Ω。

末期LR已降至峰值约10%，热身后99.89%更新触发全局梯度裁剪；这些是后续诊断线索，尚未隔离因果。训练AbsRel有5个极值，损失/梯度有限；曲线使用明确标注的100步中位数，验证没有删窗口。完整复盘在本机 `D:/workspace/FVTR-Omega-assets/validation/cluster-v7-review/REVIEW.md`。当前保留step2000，不直接原样延长训练；以下为本轮已执行的协议与命令。

## 固定条件与可训练部分

双帧、256×448、28 patch tokens/view、SP=1；无 High-Res Memory。保持原 24 对 frame/inter-frame 顺序、camera/register tokens 和 Dense Head。FastViTHD 与未列出的 Ω 参数全部冻结，冻结层保持 eval 模式，但梯度仍穿过后端到达 adapter。

| 参数组 | 解冻范围 | 参数量 | 峰值 LR |
|---|---|---:|---:|
| adapter | LN → Linear → LN | 1,579,008 | 2e-5 |
| aggregator | frame/inter-frame 索引 20–23，共 8 blocks | 100,788,224 | 5e-6 |
| camera_trunk | Camera Head trunk 索引 3 | 50,362,368 | 5e-6 |
| camera_output | camera_branch、token_norm、trunk_norm | 2,115,593 | 1e-5 |

主实验共 154,845,193 个可训练参数。`VARIANT=camera_only` 关闭 aggregator 解冻，共 54,056,969 个；其他条件完全相同。初始化后先固定随机种子，解冻不改变初始前向数值。activation checkpointing 仅应用于训练模式下的解冻 aggregator blocks；评估模式不重计算。

每个可训练 tensor 必须恰好属于一个优化器组；启动检查各组参数量和所有 rank 指纹。`trainability.json` 记录完整名称、形状、数量和 LR。每次更新检查全部可训练 tensor 都有梯度，并输出分组裁剪前 L2 梯度范数与本次实际使用 LR。

## 初始化、数据与训练预算

- 固定从 `dl3dv_full_adapter_v6` 的 best/step3000 初始化，checkpoint SHA256 为 `0bf3d347651f379a20af244828d5ace5999e59b11ff18415061403a10ab2f5ca`。该阶段 encoder/Ω 均冻结，因此 v6 adapter 加同两份预训练权重可完整还原模型。这里不恢复 v6 optimizer/scheduler/RNG。
- 节点 0 在集群下载一次 v6 完整断点、校验后导出小 adapter；每个节点读取双份发布的新输入快照。无需本地上传输入包，也不下载新 Hugging Face 模型。源断点约 3.87 GB；集群 checkpoint-cache 留在 `/cache/yexiaoyu`。
- 复用已经审计/解码的 v5 数据快照：6366 场景（5718 train / 648 val），2592 个固定验证窗口。原 manifest/window 文件 SHA256 在配方中固定，不重新扫描全量数据。RGB/深度仍逐 batch 在线读 OBS。
- 数据 seed=3407、max_stride=8；同场景无效几何重试最多16次，保持 v6 策略。训练全局样本编号从 **72000** 开始，接续 v6 的3000×24个窗口；新阶段 optimizer/scheduler 从0开始。主实验和消融使用同一编号顺序。
- 默认 3 节点×8 NPU，每卡1场景2图像，accumulation=1，每次更新48张图像。2000次更新、100步 warmup、沿用余弦衰减和0.1下限、AdamW weight_decay=.01、全局梯度裁剪1.0。bf16 主干、FP32 heads。保持原 depth/camera/gradient 损失权重1/1/.1。
- 先验证 step0；每250步验证、保存，结束再保存。节点数可用于**新 run**；精确 resume 必须保持 world size、采样、组参数、输入指纹和2000步预算一致。跨节点数对比需按实际样本数另行匹配预算。

恢复契约为 `fvtr-training-v4`，增加部分解冻策略、优化器组、sample_offset、诊断版本、验证分组和模型选择规则。断点记录已消费全局样本位置、trainability SHA、best-depth/pose 状态，以及原有完整模型、优化器、调度器、每 rank RNG 和指标历史。v1–v3 的已有配置和恢复契约保留。

## 指标与模型选择

损失公式不变，只增加无梯度诊断：

- `camera_rotation_quaternion_l1`、`camera_translation_l1`、`camera_fov_l1`：拆开 camera loss，避免 FoV 下降掩盖旋转退化。
- `camera_reference_rotation_deg` / `camera_nonreference_rotation_deg`：首帧和其余帧的绝对旋转误差；原 `camera_rotation_deg` 保留原口径。
- `camera_relative_rotation_deg` / `camera_relative_translation_l1`：每个非首帧相对首帧，按 w2c 的 `R_i R_0^T`、`t_i - R_i R_0^T t_0` 计算。平移仍是场景归一化坐标，**不是米**。新旋转误差用符号对齐四元数的 atan2 计算，减少小角度 acos 数值不稳定。
- `listed_*` / `not_listed_*`：Ω 公开训练名单中出现/未出现的572/76个验证场景，分别2288/304窗口；名单、窗口对应与 SHA256 固定。名单未出现不意味着 checkpoint 从未见过，两个组都不是独立 zero-shot 基准。
- `learning_rate_<group>`、`gradient_norm_<group>`：本次更新 LR 与裁剪前梯度范数。旧 `learning_rate` 仍是 scheduler 更新后的第一组 LR，比较时优先使用新字段。

每 rank 的逐窗口结果进入 `evaluations/step_*.json`，全局与分组使用 sum/count 归约，不能平均不等长 rank 的均值。JSONL、TensorBoard 和 dashboard 都展示新指标。预览 NPZ 额外保存目标相机外参/内参，后续无需重新读取 OBS 即可检查位姿。

`best.json` 与 `best_depth.json` 按最低验证 AbsRel 选择；`best_pose.json` 按最低 **camera_relative_rotation_deg** 选择，但必须同时满足 **AbsRel≤0.2165**。若没有合格模型，不生成 best_pose。所有别名都在对应完整 checkpoint 上传后发布，双目标独立尝试。

断点同时保存当时选中模型的身份。新作业没有本地缓存时，resume 会按校验和恢复旧最佳模型的文件及别名，再纳入双写；不会仅恢复最新权重而丢失历史 best，也不会使用比所恢复训练状态更晚的远端 best 指针。

本阶段观察目标是旋转误差<1°、平移L1<.012，同时 AbsRel≤.2165；这只是验收目标，不是预期结果保证。若 step0 对不上 v6，先排查初始化与协议。若位姿改善而深度越过门槛，应先检查组梯度和 LR，另开配置比较；不要在同一个 resume 中改损失权重。

`DI_throughput` 沿用原始 tokens/s/npu，当前每卡56 tokens/update；包含在线读取、前反向和更新，排除验证、保存和发布。部分解冻会增加训练成本，不代表推理变慢：推理结构与 token 数没有变化；实际推理延迟仍需独立测量。

## 集群命令

所有节点使用同一份最新 main；沿用平台 `OUTPUT_URL`、节点 rank、master 等配置。先30步检查，再从同一2000步训练契约续跑：

```bash
# 所有节点先更新到同一提交
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

RUN_NAME=dl3dv_partial_omega_v7 RESUME=0 STOP_AFTER=30 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_partial_omega_v7.sh
```

检查 step0 的 v6 可比指标、所有组有限且非零的梯度、trainability 数量、三节点正常退出与双份发布成功；30步仅验证运行路径。`STOP_AFTER` 不修改配置中的2000步预算。然后各节点运行：

```bash
RUN_NAME=dl3dv_partial_omega_v7 RESUME=1 STOP_AFTER=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_partial_omega_v7.sh
```

消融入口已准备，先不与主实验同时启动：

```bash
VARIANT=camera_only RUN_NAME=dl3dv_camera_only_v7 RESUME=0 STOP_AFTER=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_partial_omega_v7.sh
```

准备阶段继续在所有节点每卡有限占用显存，进入训练前释放。个人结果目录为 `obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/dl3dv_partial_omega_v7/`，另一份在当前 `$OUTPUT_URL/fvtr_omega/dl3dv_partial_omega_v7/`。输入单独发布到 `dependencies/experiments/dl3dv_partial_omega_v7/` 与当前任务的 `fvtr_omega/inputs/dl3dv_partial_omega_v7/`。

本地 CPU 测试不能替代新解冻路径的 910B/BF16/HCCL 实测；本机不直接提交 ModelArts 作业。

本次本地验证：72项测试通过，包含原有恢复/固定评估协议、新组参数与模式、姿态约定、损失和梯度不变、完整断点精确恢复、样本偏移、输入复用和发布故障行为。真实两份预训练权重在 CPU FP32、合成双帧256×448上完成一次前向/反向/AdamW更新，四组梯度均有限且非零，冻结参数前后SHA一致；使用固定随机 adapter，不能当作 v6 精度复现。compile、8个shell语法和变更文件基础lint通过。
