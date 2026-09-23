# v8：普通分辨率多帧场景重建

v7 已预测深度、相机位姿和内参，并可反投影点云；它训练的是双帧窗口。本阶段把训练扩展到同一场景的 2/4/8/16 帧窗口，增加共同参考坐标下的三维点监督，检验更多视图能否改善跨帧位姿和场景几何。先保持 256×448，下一阶段再单独比较高分辨率。

这里的场景训练使用全部 5,718 个训练场景作为采样池，每次取一个多帧窗口；不是一次输入整段数百帧，也不表示解冻整个模型。6000 步按场景有放回采样，不保证每个原始帧都被遍历。

按帧数使用对应的可用场景集合：2/4/8帧包含全部5718个场景，16帧包含5717个。清单中有1个场景仅12个可用帧，它继续参加2/4/8帧训练；不填充或重复帧，也不从manifest删除场景。该规则由 `data.view_scene_policy: eligible_by_views` 显式启用。

## 与 Ω 的帧数关系

Ω [论文](https://arxiv.org/html/2605.15195v1) 的训练每次随机取 1–24 个视图并调整 batch size。我们使用的 [416-Reproduction 官方说明](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) 则是先 2–16 帧训练，再 2–32 帧微调；两种配方应区分。来源核对日期：2026-09-21。

本轮采用离散 2/4/8/16 帧、每卡一个场景窗口，便于先核对 910B 上的显存与编译成本；并非复现 Ω 的完整 batch、分辨率、损失和数据配方。后续可独立增加 24/32 帧阶段，不能通过修改当前断点的配置来精确续训。

## 模型、初始化与损失

FastViTHD S4 → LN/Linear/LN adapter → Ω 原有 24 对 frame/inter-frame blocks → 深度与相机。每帧 4×7=28 个 patch tokens，另有原生 camera/register tokens。保持 SP=1；每个 rank 独立处理整个窗口，首帧始终为该窗口 reference。DDP 不涉及跨卡切同一个场景。High-Res Memory、缓存及研究分支的 Scene Parallel 未开启。

继承 v7 的部分解冻范围：aggregator 最后 4 对 blocks、Camera Head 最后 1 个 trunk block 及 camera_branch/token_norm/trunk_norm，加上 adapter，共 154,845,193 个可训练参数。FastViTHD、Dense Head、prefix tokens 及其余 Ω 参数继续冻结，但计算图保留 adapter 的梯度路径。

源为 `dl3dv_partial_omega_v7` best/step2000，完整 checkpoint SHA256：

```text
e89410a189ca7ea0cf310ff10e703130726bc26744b5328f26743d924e4cdde3
```

节点 0 在集群下载并验证约 5.10 GB 的源断点，导出所有被微调模块的参数及持久缓冲区（包括 attention bias masks），形成约 0.62 GB 的 `stage.safetensors`。其余冻结参数从原有两份固定预训练权重恢复。仅导出 adapter 会丢失 v7 已训练的 Ω 部分，因此本轮使用新阶段初始化接口。新阶段不继承 optimizer/scheduler/RNG；从样本编号 120000 继续采样，重新 warmup。以后 `RESUME=1` 才是 v8 自身完整状态的精确恢复。

损失为：

```text
L = L_depth_log + L_camera + 0.1 * L_depth_gradient + 0.5 * L_scene_point
P_pred = R_pred^T (unproject(depth_pred, K_pred) - t_pred)
```

`L_scene_point` 在 GT 有效像素上计算三维坐标平均绝对误差，每个场景按其有效点总数归一化。GT 的所有视图一起变换到首帧坐标，并使用同一个场景尺度；不对预测逐帧拟合尺度或对齐。梯度同时作用于预测深度、位姿和内参。新增 `scene_point_l2` 为有效点欧氏距离均值，仅作指标。两者均为场景归一化单位，不是米，也不是 Chamfer/F-score。

这是深度与相机共同构成的场景点监督；尚未加入显式跨视图对应/重投影损失、独立 point head、匹配 head、置信度监督或 mesh 优化。保留旧深度/相机损失的定义；总 loss 因增加点项不可直接与 v7 总 loss 比大小。

## 训练与评估设置

| 项目 | v8 |
|---|---|
| 数据 | 原有 5,718 train / 648 val；RGB/深度逐窗口在线读 OBS |
| 输入 | 256×448，2/4/8/16 帧；stride 1–8 |
| DDP | 默认 3 节点×8 NPU；1 场景/rank，accumulation=1 |
| 预算 | 6000 updates，300 warmup，AdamW，weight decay .01，梯度裁剪 1.0 |
| 峰值 LR | adapter 2e-5 / aggregator 5e-6 / camera trunk 5e-6 / camera output 1e-5 |
| 精度 | BF16 主干、FP32 heads/几何；解冻 aggregator blocks activation checkpointing |
| 原验证 | 固定双帧 2592 窗口，step0 / 每250步 / 最后一步 |
| 新验证 | 固定8帧 1296窗口，覆盖全部648 val场景，step0 / 每500步 / 最后一步 |
| 保存 | 每250步及停止/结束时保存完整断点；双目标发布 |

前四个 optimizer updates 依次使用 2/4/8/16 帧，让短检查覆盖所有输入形状；其后用 seed 和 update 编号的确定性哈希等概率选择四档。所有 rank 和同一次更新内的累积微批使用相同帧数。DataLoader worker 数与预取不影响选择，精确恢复继续原序列。3×8 时每步 24 个场景窗口，图像数随帧数为 48/96/192/384。不会为了增加帧数同时改变全局场景 batch。

先确定全局帧数，再从至少拥有该数量可用帧的场景集合内均匀抽取场景，随后确定stride和帧窗口；不先抽一个过短场景再换场景。短场景可参与的帧数档位较少，因此整体曝光概率低于长场景，不能称为全场景等概率采样。任何场景连最小档位也不支持、或某个配置档位没有可用场景时仍报错。首次候选之后的几何重试继续严格留在已选场景内。

固定双帧验证继续用于 `best`/`best_depth`（最低 AbsRel）、`best_pose`（AbsRel≤.2165 时最低相对首帧旋转误差），保留旧分组指标。新8帧结果独立记录为 `val_8v`，不替换原选模规则。比较跨版本时使用双帧协议；比较8帧表现时使用同一份新窗口快照。不同窗口的场景尺度不同，不应把双帧/8帧 point error 当作严格同协议结果相除。

保留每个候选的 scene/frame/reference 身份。训练只对不足1%有效几何的窗口执行至多16次同场景确定性重采样，所有拒绝都记录；I/O/解码/相机错误仍失败。新8帧验证文件在发布前逐窗读取检查，构建期间允许至多32次同场景候选并保存拒绝记录，不移除场景；发布后验证窗口固定，不在评估时重新采样。

## 集群准备与启动

无需本地上传。三个节点按场景分片构建/检查新增8帧验证窗口；原训练清单和双帧窗口按 SHA 直接复用，不重扫全部训练数据。节点0汇总无重复、无遗漏后导出 v7 参数，双写完整输入快照并发布 ready。所有节点校验后进入训练。准备阶段沿用所有卡各保留256 MiB的进程，模型启动前退出并等待释放。

所有节点先更新同一 main 提交，使用平台的 `OUTPUT_URL`、节点身份和 master 配置。先检查30步：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

RUN_NAME=dl3dv_scene_v8 RESUME=0 STOP_AFTER=30 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_scene_v8.sh
```

确认 step0 双帧深度/相机指标复现 v7 step2000（AbsRel约 .203679、旋转约2.344°、相对旋转约4.641°，允许设备数值误差）；8帧评估覆盖1296窗口；前四步为2/4/8/16帧；各组梯度有限非零；无16帧OOM；24个rank和3个launcher正常退出，双份发布成功。该检查不证明收敛。`STOP_AFTER` 不改变6000步预算。

启动时的 `view_sampling` 日志及 `view_sampling.json` 应显示 `eligible_scenes_by_views={"2":5718,"4":5718,"8":5718,"16":5717}`。2026-09-23的 `Mixed views would exclude scenes` 在构建训练集时退出，还没有训练断点；更新代码后按上面的 `RESUME=0` 命令重跑即可，保留已有输入及权重缓存。已发布输入可跳过准备阶段交换，不需要再创建新输入包。若其他实验已有旧采样策略的真实训练断点，必须另起run，不能把它当作新策略的精确续训。

然后所有节点从同一 run 续跑：

```bash
RUN_NAME=dl3dv_scene_v8 RESUME=1 STOP_AFTER=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_scene_v8.sh
```

也可新 run 直接使用 `RESUME=0 STOP_AFTER=0` 完成6000步。新实验允许改节点数；已有输入可以跨节点数复用，但训练精确 resume 必须保持原 world size/配置/输入指纹。不要让两个独立作业同时构建相同输入前缀或写同一训练 run。

如果16帧遇到资源问题，应另建命名清楚的配置/run调整帧数，并重新记录协议；不能在 v8 断点下静默降帧。首次各帧数可能触发编译，不把前几步当稳态吞吐。

## 保存与查看

### 2026-09-22：修复准备期大文件回读上限

首次集群运行已导出181个stage tensors并生成bundle，但双份发布后的校验误用了默认128 MiB上限的 `read_bytes`；约620 MB的 `stage.safetensors` 因此触发 `Object exceeds read limit`。这一步尚未启动训练。改为分块完整SHA256后，文件格式、bundle内容和训练契约保持不变。

本次失败重跑保留原三节点、`RUN_NAME` 和 `RESUME=0`，不要删除 `/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_scene_v8.building/`。若本地缓存还在，会校验后复用场景验证缓存和stage导出；已有上传对象重新校验，正确时不重传。若更换了无缓存的集群节点，仍需重新准备缺失文件。此次完成发布前保持 `NNODES=3`，避免 `.building/bundle.json` 已固定的 `prepared_by_nodes` 内容发生变化；成功发布后的输入可跨节点数复用。

默认准备状态目录包含master地址，同一地址重跑可能读到其他节点上一轮的failed状态。因此这次为所有节点指定同一个新的状态目录（后续再次失败重试需再换后缀），不用删除旧日志：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main
export EXPERIMENT_STATUS_URL=obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/dl3dv_scene_v8/launcher/input-preparation/publish-retry-20260922

RUN_NAME=dl3dv_scene_v8 RESUME=0 STOP_AFTER=30 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_scene_v8.sh
```

等30步及双写检查通过，再按前文使用 `RESUME=1 STOP_AFTER=0` 续训。成功发布的ready会绕过旧准备计划。

个人结果目录：

```text
obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/dl3dv_scene_v8/
```

另一份位于 `$OUTPUT_URL/fvtr_omega/dl3dv_scene_v8/`。本地位于 `/cache/yexiaoyu/fvtr_omega/runs/dl3dv_scene_v8/`。输入另存到个人 `fvtr_omega/dependencies/experiments/dl3dv_scene_v8/` 和 `$OUTPUT_URL/fvtr_omega/inputs/dl3dv_scene_v8/`，集群本地也有校验后的缓存。原模型依赖 v1 不变，没有新增 Hugging Face 模型下载。

- `metrics.jsonl`、`tb/`、`dashboard.html`：train/val/val_8v，深度、位姿、点误差、组梯度和实际帧数。
- `view_sampling.json`：manifest SHA、采样策略版本、每个帧数的可用场景数/有序ID集合SHA、短场景ID和可参与档位；各rank保存并双写，rank0也打印启动摘要。
- `DI_throughput`：实际消费的 encoder patch tokens/s/npu，单卡每步为56/112/224/448 tokens；stdout、JSONL、TB精确标签和dashboard均保留。计时包含数据/前反向/更新，排除验证与保存，不是推理吞吐。
- `evaluations/step_*.json`：旧双帧逐窗指标；`evaluations/8v/step_*.json`：8帧逐窗指标。其他rank文件在 `workers/rank*/` 对应目录。
- `samples/step_*/` 与 `samples/8v/step_*/`：RGB/深度PNG，`geometry.npz` 保存所有视图，`predicted_scene.ply`/`target_scene.ply` 为共同参考坐标的彩色点云。PNG最多显示2/4帧，点云按像素stride8且使用GT有效mask，不经过ICP、mesh融合或逐帧尺度拟合。`sample.json` 明示口径。
- 完整 checkpoint、latest/best/best_depth/best_pose/final 指针、发布状态及采样拒绝审计沿用原协议。当前v8使用 `fvtr-training-v6`，在v5的帧数序列、点损失版本及8帧验证文件SHA之外，固定按帧数选择场景的策略版本、场景数和集合SHA。未启用新策略的旧配置保留原契约与采样行为。

本地检查与真实模型接口验证不等同于910B/BF16/HCCL/MoXing实测。本机没有提交 ModelArts 作业，集群结果以这轮实际输出为准。

本地验证：78项完整测试通过，涵盖多worker/多rank/累积/续训的帧数身份、三维点监督与梯度、源阶段全部参数和缓冲区覆盖、真实训练循环中断/恢复、三节点分片构建及两节点复用（含旧准备计划）、双份保存及完整8帧数值/点云预览。已有两份真实预训练权重在CPU FP32上完成2/4/8/16帧前向及双帧反向/AdamW更新，四个训练组梯度有限非零。此检查使用合成RGB和固定随机adapter，并非v7精度复现，也未实测16帧NPU训练显存。日志在本机 `D:/workspace/FVTR-Omega-assets/validation/v8-scene/`。

2026-09-23短场景修复后：90项完整CPU测试通过，包含按帧数分池、跨worker/rank采样身份、真实训练循环精确恢复和审计双写；与集群同SHA的真实manifest通过24rank×30步元数据采样回放，共720个窗口，未实读RGB/depth。76个Python compile、9个shell语法及变更lint/格式/diff检查通过。日志在 `D:/workspace/FVTR-Omega-assets/validation/v8-short-scenes/`，本次尚未在910B复跑。
