# v6 的原版 Ω 对照

目的：衡量双帧 256×448 下，用每帧 28 个 FastViTHD token 替换原版 Ω 的 448 个 DINO token 后，当前 adapter baseline 的精度差距。模型只做评估，不更新任何权重。本次使用 v6 完全相同的 648 场景 / 2592 个固定验证窗口。

## 预训练数据重叠

Ω [论文 §3.5.1](https://arxiv.org/html/2605.15195v1#S3.SS5.SSS1) 明确将 DL3DV 列入训练数据来源。官方 [README](https://github.com/facebookresearch/vggt-omega/blob/b2c61f6631d9f344a2d914bfba5d9529d6fc1d35/README.md) 说明发布了训练场景名单，其中包含 [DL3DV 名单](https://github.com/facebookresearch/vggt-omega/blob/b2c61f6631d9f344a2d914bfba5d9529d6fc1d35/training/valid_seqs/dl3dv.txt)。

2026-09-18 将名单的 `group_hash` 与本项目的 `group/hash` 规范化后逐项匹配：

| 本项目划分 | 场景数 | 出现在官方名单中 | 未在名单中找到 |
|---|---:|---:|---:|
| train | 5718 | 4993 | 725 |
| val | 648 | 572 | 76 |

官方名单有 7928 个不重复场景，固定上游 revision 为 `b2c61f6631d9f344a2d914bfba5d9529d6fc1d35`，本地读取文件 SHA256 为 `fd57e937fccfd3254e34a88d542d74562483d591340b33f4dc7a3ba827b1deb4`。验证集有 88.27% 的场景与该名单重叠。

这是公开训练名单的场景级重叠，不是 416-Reproduction checkpoint 的逐样本曝光记录；不能断言每个匹配场景都参与过这份权重的实际更新，也不能把未匹配的 76 个场景认定为未见数据。官方 [reproduction 说明](https://github.com/facebookresearch/vggt-omega/blob/b2c61f6631d9f344a2d914bfba5d9529d6fc1d35/reproduction.md) 建议使用当前 416-Reproduction 做 benchmark，并不意味着我们的 DL3DV 内部验证划分与其训练数据无重叠。

因此本次结果标为 **DL3DV 域内压缩回归对照**，不是 zero-shot 泛化或论文最终 SOTA 证据。评估仍保留全部固定窗口；后续可按“名单匹配/未匹配”补充分组统计，不能静默删去重叠或困难样本。论文外部 benchmark 需要独立审计两种模型的训练来源、场景和评估协议。

对 v6 step3000 已保存的逐窗口指标分组重算：名单匹配的 2288 窗口 AbsRel=0.183070、δ1=73.52%；未匹配的 304 窗口 AbsRel=0.380432、δ1=59.89%。两组场景难度和伪深度质量未控制，不能将差距归因为预训练曝光；原版 Ω 完成后也应按同一分组报告。

重叠审计可复现，不需要下载 RGB/深度：

```bash
python scripts/audit_dl3dv_overlap.py \
  --manifest /cache/yexiaoyu/fvtr_omega/experiments/dl3dv_full_adapter_v5/manifests/dl3dv_full.json \
  --upstream-list /path/to/pinned/vggt-omega/training/valid_seqs/dl3dv.txt \
  --upstream-revision b2c61f6631d9f344a2d914bfba5d9529d6fc1d35 \
  --output /cache/yexiaoyu/omega_training_overlap.json
```

这项审计已在本机完成；不作为集群评估启动的网络依赖。

## 与 v6 固定对齐

- 使用已有 `dependencies/v1` 的 `vggt_omega_1b_416_reproduce.pt`，恢复原版 DINO、全部 Ω Transformer 和相机/深度头。无需新增模型下载，也无需读取 v6 的完整 3.87 GB 训练断点。
- 复用已经发布的 v5 输入快照；v6 没有改变它。`EXPERIMENT_BUILD=0`，不会重新扫描全数据或导出 v4 adapter。
- 保持双帧 256×448、BF16、相同 loss/几何归一化/掩码，验证不重采样、不逐帧拟合 scale/shift。
- 这是为了与 v6 比较固定的低分辨率输入；不是复现官方 416 参考像素面积预处理下的论文分数。
- 配置 `dl3dv_omega_reference_v6.yaml` 固定 manifest、window、Ω checkpoint 三个 SHA256，以及窗口数、分辨率、视图数、有效比例门槛和 metric/train 配置。任何不匹配在模型加载前失败，并检查各 rank 的实际协议与预期配置一致。
- 默认仍为 3×8，支持更改节点数；按窗口序号无重复分片、按总和/总数汇总。准备阶段继续在所有节点所有卡保留有限显存，进入评估前释放。

## 启动和产物

所有节点更新同一 main 版本，在 ModelArts 作业每个 worker 使用：

```bash
RUN_NAME=dl3dv_omega_reference_v6 RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
HOLD_NPU_MEMORY=1 HOLD_NPU_MIB=256 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/evaluate_omega_reference_v6.sh
```

平台提供 `OUTPUT_URL`、节点身份和 master 环境。不得复用已经有结果的 RUN_NAME；失败后若已留下评估结果/状态，使用明确的新名字（例如 `_retry1`），评估入口不支持从训练断点 resume。

结果双写到 `$OUTPUT_URL/fvtr_omega/$RUN_NAME/` 和个人 OBS 的 `fvtr_omega/runs/$RUN_NAME/`。默认个人路径：

```text
obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/dl3dv_omega_reference_v6/
```

- `result.json`：汇总误差、样本数、评估耗时和完整评估协议。
- `run.json`、`rank_status.json`、`publication_status.json`：模型配置、协议、完成与双写状态。
- `evaluations/step_00000000.json`：rank 0 的逐窗口结果；其他 rank 在 `workers/rankN/`。
- `samples/step_00000000/`：各 rank 首个固定窗口的 PNG/NPZ，其他 rank 同样在独立目录。
- `launcher/nodeN/`：各节点日志、退出码和准备阶段状态。

这是只评估入口，没有训练更新，因而不输出训练 DI_throughput。`eval_seconds` 包含在线读取、首次编译、loss、保存预览和同步，不能拿来直接计算与 v6 训练吞吐的推理加速倍数。纯推理 benchmark 应在相同预热、同步、输入和硬件条件下另测。

## 当前检查范围

新增协议错配拒绝、实际评估入口双份结果发布、失败状态发布、场景名单匹配测试，与既有固定窗口/Gloo 不等长分片等共 13 项本地测试通过。实际本地权重 SHA256、已发布 manifest/window 与 v6 run 契约逐项一致。原版 Ω 已有 CPU FP32 对上游前向一致性记录。

## 2026-09-20 实测结果

上述默认run已完整完成3节点×8张910B/BF16评估，24 rank complete、三个launcher退出码0、27份发布回执synced。全部2592窗口身份和实际协议与v6一致。该run已占用；如需重跑，使用明确的新RUN_NAME。

| 指标 | 原版 Ω | v6 step3000 |
|---|---:|---:|
| AbsRel ↓ | 0.203984 | 0.206217 |
| δ1 ↑ | 60.82% | 71.92% |
| 旋转误差 ↓ | 0.189074° | 2.546807° |
| 归一化平移L1 ↓ | 0.006606 | 0.020474 |

名单匹配组Ω/v6 AbsRel为0.190554/0.183070；未匹配组为0.305063/0.380432。位姿差距普遍存在：Ω在2588/2592窗口旋转误差更低。24个已保存预览（6场景）重新实读GT后，相对旋转仍为Ω 0.1997°、v6 4.5141°；FoV L1为0.082788/0.021669，说明这个子集里的更低camera_loss掩盖了旋转和平移退化。该小子集不代表全量相对位姿统计。

当前结论是平均深度AbsRel接近，但位姿和名单未匹配组仍有差距，不能宣称整体达到Ω。下一步先补位姿分项/相对位姿指标，再进行有限解冻消融。129.53秒的在线评估时长不作为纯推理benchmark。本次只复盘结果，没有启动下一轮训练。
