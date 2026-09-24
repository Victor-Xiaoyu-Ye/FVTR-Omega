# WAI 数据检查与 DL3DV 补齐

2026-09-24：用户确认迁移已结束，需要补齐。此入口在集群处理数据，不需要本机上传数据包，不切换训练源，也不启动训练。

## 检查结果

目标根目录：`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/dataset/wai_dataset/`。

| 数据集 | 场景目录 | 索引场景 | 当前证据 |
|---|---:|---:|---|
| DL3DV | 10571 | 10462 | 元数据存在，跨1K–11K抽查88场景均不满足完整监督组合 |
| ScanNet++ v2 | 1006 | 956 | 抽样文件、解码和静态几何通过；索引外50场景无渲染深度字段 |
| MVS-Synth | 120 | 120 | 抽样文件、解码和静态几何通过 |
| DynamicReplica | 523 | 523 | 抽样通过；需要区分时间和左右目身份 |
| PointOdyssey | 146 | 146 | 全量元数据中22场景、35876帧有反射或非正交旋转问题 |
| Spring | 47 | 37 | 抽样通过；索引外10场景无GT depth/外参 |

全部12413个场景检查了元数据对象存在性，12244个索引场景均有非空元数据。非DL3DV仅完整核对了15场景引用文件，并实际解码60帧；不是全库载荷验收。

DL3DV的88个分层样例中，46个首尾RGB缺失，84个声明了深度/置信度/mask/共视矩阵但对象缺失，另外4个缺相应字段。109个无元数据目录不在索引中，工具不会将其加入训练。

参考仓库 `configs/machine/h200_old_path.yaml` 提供的匹配格式源：

```text
obs://yw-ads-training-gy1/data/external/personal/s00587161/data/g00833899/spatialAI/202512/wai_dataset/DL3DV
```

真实OBS只读检查场景 `4K_c158d4251540275fd2b04310e0753d5a064d4e1099a07d66f114e6b6e751f9b0`：源/目标元数据内容一致，源端1641个声明对象均存在且非零，目标1641个均缺失。源RGB为476×267、MVSAnywhere深度为640×480，已实际解码。后续WAI adapter必须处理模态尺寸和内参，现有 `DL3DVOnline` 的旧NPY/NPZ布局不能直接换root使用。

诊断在本机D盘 `FVTR-Omega-assets/validation/current-review-20260923/`，工具smoke在 `validation/wai-repair-smoke/`。后续集群已补齐129场景，但2026-09-24因利用率低于2%持续两小时被平台停止；全量未完成，修复后的保活与重跑命令见 [CPU_JOBS.md](CPU_JOBS.md)。PointOdyssey不自动做SVD修正或加入训练。

## 复制契约

`configs/wai_dl3dv_repair.json` 固定源、目标及目标sequence索引SHA256：`4521a1197918e2e6901a785076526dd9723afbd3b8073fbce225f5cfffbee9d8`。pickle禁止global调用和外部引用；所有相对路径检查越界。

1. 排序后按 `index % NNODES` 分配，每场景只有一个节点负责。
2. 先核对源/目标全部元数据相同，包括scene/frame/camera身份。必须声明RGB、MVSAnywhere深度/置信度、MoGe mask及共视矩阵；复制全部声明的帧模态及共视矩阵，不镜像整个原始目录。
3. 每场景各LIST源/目标一次。源缺文件、可见零字节源文件或缺字段时失败。MoXing LIST无size，复制/验证时再查目标大小，读取源时拒绝空内容。
4. `APPLY=1`只补缺失或空文件，每个新文件完整读取源/目标比较SHA256及字节数。OBS SDK使用服务端COPY，MoXing使用平台copy。校验按块读取，不把数据缓存到磁盘。
5. `VERIFY_EXISTING=1`还校验所有已有文件。非空文件与源不一致时失败，不自动覆盖；元数据差异和源端缺失需单独处理。不会用旧ADS深度替代新WAI标注。
6. 场景结束重新确认元数据未变，记录逐对象结果。普通场景错误不会阻止其余场景处理，最终按失败汇总退出。

全量SHA验证会读取源和目标的全部引用内容，具有实际I/O成本。只读计划不等于验证通过。工具不修改scene_meta、sequence索引或train/val划分。补齐成功后仍需EXR解码、尺寸/内参、mask及几何验收和训练adapter。

## 集群启动

所有节点运行同一命令，平台提供不同的 `VC_TASK_INDEX` 和 `OUTPUT_URL`。节点数可以修改，但须与平台一致。`REPAIR_JOB_ID` 每次作业尝试使用新值，所有节点共用；不要各自随机生成。重跑时按目标实际内容重新检查。

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main
RUN_NAME=wai_dl3dv_repair_v1 REPAIR_JOB_ID=wai_dl3dv_20260924_01 \
NNODES=3 NPROC_PER_NODE=8 APPLY=1 VERIFY_EXISTING=1 REPAIR_WORKERS=4 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/repair_wai_dl3dv.sh
```

默认 `APPLY=0 VERIFY_EXISTING=0` 只列计划；上述命令显式开启补齐及已有文件校验。可先加 `REPAIR_SCENE=4K_c158d4251540275fd2b04310e0753d5a064d4e1099a07d66f114e6b6e751f9b0` 检查单场景权限/复制，之后全量作业换job ID并去掉此限制。

默认全部节点每卡保留256MiB并独立持续执行4096矩阵GEMM，等待其他节点时继续计算；全部分片及双份报告完成后退出释放。实际利用率记录在launcher内，不能只用显存判断是否达到平台2%阈值。可用 `HOLD_NPU_MEMORY=0` 显式关闭；其他参数见 [CPU_JOBS.md](CPU_JOBS.md)。每节点4个处理线程；MoXing调用有进程级串行保护，线程数不代表MoXing一定并发。该作业不训练模型，不输出伪DI；训练入口DI协议不变。

节点结束时通过共享OBS交换带SHA的run/summary，逐节点核对分片覆盖，双写 `global_summary.json` 并互相确认后才退出。异常节点发布失败状态；缺失节点受 `REPAIR_WAIT_SECONDS` 限制，默认每次等待最多86400秒。硬杀或平台回收可能留下部分结果，重试按实际对象重新校验，不信任旧成功标记。

同一目标只允许一个补齐作业，不提供跨独立作业写锁。改节点数前先停止旧作业；新分片对已有正确对象只验证、不复制。

## 输出与验收

本地 `/cache/yexiaoyu/fvtr_omega/data-repair/$RUN_NAME/`，每60秒及结束双写：

```text
$OUTPUT_URL/fvtr_omega/data-repair/$RUN_NAME/
obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/data-repair/$RUN_NAME/
```

`<contract_hash>/node<N>/` 内有 `run.json`、`summary.json`、`global_summary.json`、`publication_status.json` 和 `scenes/<scene>/{status.json,objects.jsonl}`。contract含job ID、节点数、rank、模式和限定场景，不同节点hash不同。同步标记另在个人目录 `exchange/$REPAIR_JOB_ID/`。

只读计划也可返回complete。补齐验收需同时满足本次run的 `apply=true`、`verify_existing=true`、全节点 `global_summary.complete=true`、双份发布成功、每场景 `fully_checksummed=true`。这些条件仅证明引用载荷与匹配源一致，不生成训练ready标记。失败场景列在summary；非空冲突文件保留。

本地测试覆盖三进程/空分片/全局完成、失败传播、换节点数重试、旧job ID拒绝、幂等复制、元数据冲突、源缺失、空目标和SHA失败。真实OBS只读通过；本地测试不替代平台MoXing实测。
