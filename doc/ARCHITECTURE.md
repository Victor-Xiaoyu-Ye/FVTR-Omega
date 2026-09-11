# 架构与修改规范

沿用源 Spatial4R 的分层原则：encoder 本体、后端、适配器、数据读取、训练和评测分开；统一几何输出；模型工厂按需导入。首版是独立仓库，不复制 ADS 混训、语义或 LLM 任务。

```text
configs/                         实验与机器参数
src/fvtr/data/                   数据格式适配、场景采样
src/fvtr/io/                     OBS/MoXing/local I/O，发布与恢复
src/fvtr/models/encoders/        独立 FastViTHD encoder
src/fvtr/models/backend.py       预训练 Ω 的 token 接口
src/fvtr/models/hybrid.py        组装与标准几何输出
src/fvtr/models/research.py      显式启用的研究 wrapper
src/fvtr/models/extensions/      memory、精修、Query Decoder、attention 路由、缓存
src/fvtr/parallel/               场景布局、reference、SP 通信与梯度归约
src/fvtr/geometry.py             坐标、反投影、场景尺度
src/fvtr/losses.py               明确的首版监督目标
src/fvtr/training/               DDP、恢复、指标、预览
scripts/                        CLI 与集群入口
third_party/                    固定版本官方代码与许可证
tests/                          接口与故障行为测试
```

## 当前模型契约

输入 RGB `[B,V,3,H,W]`，范围 `[0,1]`。基线输入 `[256,448]`，H/W 为 64 倍数。FastViTHD 使用官方五级结构，取分类扩展 `conv_exp` 前的 S4：stride 64、1536 通道。前端 checkpoint 中仅显式丢弃分类扩展和分类 head；所有使用到的参数 strict load。

LayerNorm → Linear(1536,1024) → LayerNorm 适配到 Ω。保留完整 24 组 frame/inter-frame blocks、camera/register tokens、原 attention 顺序和四级输出。外部 token 网格用于 RoPE；不在 attention 前上采样。

Ω Dense Head 保持 patch-size-16 的参数形状，通过显式 `grid_hw` 解释外部低密度网格，产生输入 1/4 分辨率的深度；首版用双线性插值对齐输出尺寸。该插值不作为高分辨率创新。Camera Head 保持预训练参数。默认两个预训练模块冻结，梯度穿过 Ω 到达适配器；冻结不等于对后端执行 no_grad。

原始结构和权重来自 Ω 416-Reproduction；不使用文本对齐。后续联合微调时 confidence 投影保持冻结，因为当前损失不训练 confidence。

## 几何输入输出

- 数据 camera pose：OpenCV camera-to-world，4×4。
- depth：沿光轴 z-depth；有效 mask 与 RGB 完全对齐；DL3DV 为非 metric。
- 监督坐标：以本样本第一帧相机为参考，全场景有效点平均距离归一化。对深度与相机平移使用同一个尺度。
- 每帧保留 `scene_id`、原始 frame ID、场景中 frame index，以及 `reference_index=0`。
- 内部模型输出字典；`as_views` 转为 `List[dict]`，包括 pts3d、pts3d_cam、ray_directions、depth_along_ray、depth_z、cam_trans、cam_quats、conf。四元数沿用 Ω 的 xyzw 顺序。

## 独立研究分支契约

`feature/spatial4r-research-modules` 实现后续重建组件但不启用。原 baseline 配置不变；master `model.extensions.enabled=false` 时工厂不创建研究参数。具体源代码映射与有意保留的差异见 [SPATIAL4R_ALIGNMENT.md](SPATIAL4R_ALIGNMENT.md)。

研究 prefix 顺序为原 camera(1)、register(16)、可选 Scene Tokens、可选 memory、S4 image tokens。RoPE 只用于 image grid；DPT 显式跳过全部 prefix，Camera Head 仍只读取原 17 个 camera/register 特征。Ω 全部 24 组权重保留；改变 inter-frame 路由是需要微调的研究配置。

Memory 与 Query Decoder 独立于 encoder；精修不改预训练 Dense Head 的参数形状。GT 边缘采样只用于训练辅助监督，推理输出不依赖 GT。缓存仅在 eval/no-grad、batch=1 与显式 scene/reference/content 身份下使用；时间前段可复用，后段双向 attention 随窗口重算。encoder BN 统计在研究 wrapper 中固定，affine 参数可训练。

`SceneLayout/ShardPlan` 明确 time/camera 网格和 group/global rank。分片在数据读取前完成，保留全局 sequence/time/camera IDs，不复制帧补足卡数。每组一个 reference，组内共享场景尺度与 loss 分母；attention 仅局部 Q 与汇聚 K/V，DPT 保持本地。SP autograd 完成后才平均共享参数梯度。运行保存 `scene_placement.json`，恢复契约升级为 `fvtr-training-extensions-v1` 并纳入研究模型及 SP 配置。

## 实验推进边界

1. 先验证低分辨率、SP=1 的预训练接口与训练。
2. 相同协议下联合微调、增加帧数。
3. 高分辨率与 High-Res Memory 作为独立配置和消融。
4. 研究分支的 Scene Parallel 单独验证；主分支及旧 `model.scene_parallel_size>1` 仍明确报错。新入口是 `runtime.scene_parallel`，须同时显式启用 master。

SP 必须核对每个 scene 的 reference owner、group-local/global rank 映射、1 scene×8 卡与2 scenes×4 卡的分组、全局 frame IDs、全场景尺度和损失分母、通信反向梯度、无重复无遗漏的 gather 顺序。用户指定的 reference 放置规则必须先与原实现对照，不可仅按张量均分实现。

每次改变数据坐标、尺度、token 顺序、attention 结构、采样或训练状态，更新契约版本和相关测试。不能以 strict=False 隐藏预训练权重缺失。脚本必须支持从任意工作目录调用；配置改动同步修改 CLI、文档和恢复契约。
