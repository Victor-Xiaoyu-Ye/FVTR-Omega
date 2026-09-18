# DL3DV 数据协议

审计时间：2026-09-11。第一版采用已经处理、可逐文件读取的数据，避免训练时解压 1.38 TB 的总归档。

RGB/camera 根目录：
`obs://yw-ads-training-gy1/data/external/x00445638/data/train_spatial/open_datasets/DL3DV_v1/DL3DV-ALL-480P-NEW/processed_dl3dv_ours`

Depth/mask 根目录：
`obs://yw-ads-training-gy1/data/external/x00445638/data/train_spatial/open_datasets/DL3DV_v1/processed_dl3dv_ours`

每个根目录下面按 `1K/<scene>/dense/` 等组织。`1K/3K/5K` 是数据分组名称，不是图像分辨率。

| 模态 | 文件 | 契约 |
|---|---|---|
| RGB | rgb/frame_XXXXX.png | 已处理 RGB |
| Camera | cam/frame_XXXXX.npz | intrinsic:3×3，pose:4×4 camera-to-world |
| Depth | depth/frame_XXXXX.npy | float32 z-depth，非 metric |
| Sky | sky_mask/frame_XXXXX.png | >=127 无效 |
| Outlier | outlier_mask/frame_XXXXX.png | >=127 无效 |

采用与 CUT3R DL3DV loader 一致的有效性规则：去除非有限值、非正深度、天空、离群点；对剩余深度去掉最高 2% 尾部。原始深度存在负值和极端值，不能省略过滤。处理后深度按相机/图像对应关系使用；具体 MVS 生产版本尚无元数据证明，manifest 标记 provenance 未核实。`da3_depth*` 多套派生深度不自动混用。

32 个场景的五模态对象交集包含 10,699 帧，抽查 96 帧：RGB/depth/mask 尺寸一致、相机 SE(3) 合法。抽查尺寸约为 946–972 宽、531–539 高。清理后有效比例约 18%–59%。首相机经原始 transforms.json 的坐标变换与处理后 pose 数值一致。3 对相邻帧的中位相对深度重投影差约 0.08%–0.16%；这只是少量近邻诊断，不能当作全数据质量保证。

`DL3DV/DL3DV-ALL-480P` 下面是 HF snapshot/blobs 和原始图像、transforms；其 transforms 元信息使用 4K 尺寸，需要缩放/去畸变，不能与处理后深度随意拼接。首版直接使用同一处理流水线的 RGB+cam+depth。

manifest 明确记录双根目录、scene、完整 frame 列表、划分、深度过滤策略和审计范围。按 scene hash 固定约 10% 为 val；首批为 28/4。此划分仅用于微调和回归验证，未审计与预训练语料的交集，不能标为 zero-shot benchmark。

扩大数据时运行 `scripts/audit_dl3dv.py`，`--groups auto --max-scenes 0` 自动发现数字 K 分组并索引全部当前可用场景。`--cache-dir` 复用相同审计协议的成功记录，`--preserve-manifest` 强制保留之前场景的划分。索引构建读取对象列表及少量样本，不下载全量图像。网络/未预期错误阻止发布；几何无效场景记录到 excluded。随后固定新的 manifest SHA256；变更数据清单意味着新训练契约。未来增加数据集用独立 adapter，统一输出 OpenCV 相机、z-depth、valid mask 和 scene/frame identity。

## v5 扩展审计：2026-09-17

自动发现 processed 根目录下 `1K`–`7K` 的 6378 个候选场景，接受 6366 个场景、2,158,650 个五模态齐全帧。这里的“full”指该 OBS 处理目录当前可用数据，不代表名义 DL3DV 全部原始场景。

| 划分 | 场景 | 完整帧 |
|---|---:|---:|
| train | 5718 | 1,937,627 |
| val | 648 | 221,023 |
| 总计 | 6366 | 2,158,650 |

保留原 pilot 全部 32 个场景和原划分，没有跨组重复场景身份。对象交集排除了 128 个模态不齐全的帧；另外排除 12 个场景：4 个抽查帧无有效深度、7 个缩放后有效比例不足 1%、1 个裁剪后的源尺寸不足以支持 256×448 且禁止上采样。此次没有网络/权限错误被当作数据缺陷排除，详情均在 manifest 的 excluded 字段。

接受场景实际解码了 19,098 帧（每场景首、中、尾 3 帧），并检查 camera/RGB/depth/masks 及缩放后的有效性；其余训练帧只检查模态对象交集，不能宣称全量像素质量已验证。所有训练样本继续在线读取和检查，错误明确退出。

固定验证为每场景 4 个双帧窗口，共 2592 个窗口/5184 个帧槽位。`build_eval_windows.py` 构建协议，`verify_eval_windows.py` 实读检查每个窗口及统一场景尺度；无效几何候选如需替换，限制在同一场景、确定性生成、在发布前记录。运行时不替换窗口。协议随小型实验依赖包分发，两个模型和任意 world size 共享同一组 frame ID。

本次 2592 个窗口全部实读检查通过，失败和替换均为 0；前 48 个全局训练样本也通过在线读取与 CPU 几何归一化。验证窗口 SHA256 为 `dcf67c5f322fa2815596c73fc769b152cd34c2b3b3c7620ce0bfd4e807067dfe`。

```text
v5 manifest SHA256:
9df77e34c5e287a99e08f5ea7905dd3e25ddace6cbbfac75a84c610bcfacbcb9
```

源 processed 深度的生产版本、与 Ω 预训练集合的重叠仍未核实。增加数据覆盖不改变这些限制；正式论文评估仍需要独立、明确来源的评测集。

## v6 训练窗口有效性：2026-09-18

v5 全局样本 198 在 rank 6 读取 `5K/e0a9fb58bef246cd87f1ff08d4d81bba591eaf9cca4567a6830eadc8774ccf59` 的 `frame_00374/00377` 时失败。OBS 实读在 CPU 上复现每帧有效点 `[2521,550]`，即 2.20%/0.48%；第二帧原始过滤后比例 0.46%，缩放后 0.48%。该场景抽查的首/中/尾三帧都合格，不能由抽查推出所有窗口都合格。

v6 保留同一 manifest、1% 门槛和2592个固定验证窗口，训练显式启用同场景有界重采样：首次候选与 v5 相同；仅几何有效比例不足时，沿本 sample_index 私有 RNG 继续抽取 start/stride；最多16次（含首次），仍无合格窗口则报错。I/O/权限/损坏相机等错误不触发替换，验证不重采样。这改变的是训练中该场景的条件窗口分布，需报告拒绝率，不能将其称为完整数据质量修复。

同一真实样本在该策略下第二次选中 `frame_00148/00155`，有效点 `[27076,25631]`，统一尺度归一化通过；日志保留原窗口和失败点数。所有重试读取计入 bytes_read，训练计时包含重采样等待，DI_throughput 只计实际送入 encoder 的图像 token。更改策略要求新 run 和 v3 恢复契约，说明见 [v6 实验](EXPERIMENT_V6.md)。
