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

扩大数据时运行 `scripts/audit_dl3dv.py`，增加 `--max-scenes` 和显式 `--groups`；索引构建读取对象列表及少量样本，不下载全量图像。随后固定新的 manifest SHA256；变更数据清单意味着新训练契约。未来增加数据集用独立 adapter，统一输出 OpenCV 相机、z-depth、valid mask 和 scene/frame identity。
