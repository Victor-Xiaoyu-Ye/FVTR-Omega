# Project context

## Accepted scope, 2026-09-11

- 目标：使用官方 FastViTHD 与预训练 VGGT-Ω 实现高效重建，面向论文研究。
- 当前先做 DL3DV 单数据集、低分辨率、SP=1 baseline。不要同时引入 High-Res Memory 或 Scene Parallel。
- 下一阶段分别增加多帧、高分辨率、memory、SP；每一步保留可比较的基线。
- SP 未来必须核对 reference 所属卡、每场景分组、scene/frame ID、全局尺度/分母和通信梯度。首帧参考信息不能在数据接口里丢失。
- 训练与推理初期硬件是 Ascend 910B，端侧硬件未定。

## 独立研究分支，2026-09-11

用户进一步授权：先核对原 Spatial4R 的处理思想，把重建相关后续组件实现到独立分支，先不启用、之后再合并。分支为 `feature/spatial4r-research-modules`，基于 main `23f2855`。原 baseline 配置保持原样；`configs/experiments/dormant.yaml` 所有研究开关为 false，Scene Token 数为 0；工厂在 master 关闭时直接返回原 baseline。

已实现 S2/S3 Query Memory、Fourier 坐标、训练专用 hard/easy 深度 Query Decoder、门控 pixel-shuffle 精修、额外 Scene Token、Ω 全部权重复用的 FVTR 路由、推理前段缓存、动态 SP2/4/8 与训练/恢复接入。语义混训、多模态输入和 LLM 对齐仍不在范围。

对齐思想而非逐层复制 ADS 九层模型：保留 Ω 24 组 blocks 与预训练 Heads；精修作为旁路零初始化残差。缓存只复用不受新增时间帧影响的前段，双向后段重算。研究 wrapper 固定官方 encoder 中 BN 的运行统计，即使 encoder 解冻也不改变此约定。

SP 每组独立采样一个完整场景窗口，OBS 读取前按时间轴分片。多相机轴有通用布局与通信接口，DL3DV adapter 只产生时间轴布局。一个 SP8 场景 reference 在全局 rank0，两个 SP4 场景分别在 rank0/4；尺度和损失分母按场景归约。SP 反向先汇总完整 gather 梯度再切本地片，共享参数梯度最后单独平均，不与 DDP reducer 重叠。

CPU 检查覆盖新增模块、8 进程 Gloo 的 SP2/4/8×时间/相机轴数值与梯度对照（包含整个分片无有效深度）、小模型实际 trainer 双目标保存与进程退出后续训、完整官方模型扩展前反向及缓存对照。真实大模型 NPU/HCCL/BF16 与收敛/速度尚未验证。没有合并 main，也没有启动集群作业。

详见 [源代码对照](doc/SPATIAL4R_ALIGNMENT.md) 与 [分支使用说明](doc/RESEARCH_BRANCH.md)。

## Data evidence

OBS 实读发现 RGB/camera 和 depth/masks 分属两个目录；原始 HF snapshot 不是可直接用统一 WAI 类读取的 processed scene。
初始 manifest 对 32 个场景索引 10,699 个完整帧，28 train / 4 val；实际解码 96 帧。3 对近邻帧重投影深度中位相对误差约 0.08%–0.16%。第一帧相机与原始 transforms 转换后相同。
数据可用于首版几何适配；不是高分辨率扫描真值。深度生成版本元数据未核实，不混用 da3_depth_v1/v2/v3/v4。

## Model interfaces

FastViTHD S4 pre-conv_exp: stride64/C1536；adapter 到 C1024；保留 Ω 全部预训练 Transformer、Camera Head 和 Dense Head 参数。Dense Head 新增网格参数，粗深度插值到输入大小；不以此宣称高分辨率恢复。
官方 FastViTHD 622 个所用参数/缓冲键 strict load，7 个分类相关键明确忽略；真实权重前向输出 `[1,2,28,1536]`（输入 256×448）。
Ω 选择 416-Reproduction；4,576,703,488 字节文件已下载，SHA256 与官方 HF 固定版本记录一致。保留的 1,043 个后端键 strict load；368 个原前端键明确省略。真实权重 FP32 前反向通过，两帧 256×448 → 每帧 28 个图像 token → 64×112 粗深度 → 插值至 256×448。

## Workflow

新仓库 FVTR-Omega；GitHub 使用用户现有个人账号，私有仓库。训练数据在线读取；权重/manifest 打包后由用户上传个人 OBS，再由启动器拉取到 `/cache/yexiaoyu/fvtr_omega/dependencies/v1`。
结果双写 OUTPUT_URL 与个人持久目录。完整断点、指标、TensorBoard、PNG/NPZ 预览、静态 dashboard、每 rank 状态和节点日志均纳入发布。
AK/SK 和 Hugging Face token 只存在于本机任务外部加密凭据与临时进程环境，不在仓库。

用户要求大文件放 D 盘：本机依赖在 `D:\workspace\FVTR-Omega-assets\dependencies\v1`，下载分片与上游缓存也在同一 assets 根目录下。不要将权重、大型缓存写入 C 盘。代码仓库位于 `D:\workspace\FVTR-Omega`；GitHub 私有仓库为 `Victor-Xiaoyu-Ye/FVTR-Omega`。

## Validation status

已验证：12 项单元/故障/数值测试通过；小型真实 trainer 暂停恢复达到逐张量相同；Ω 外部 token/grid 接口与原算子数值一致；两套真实预训练权重 strict load、FP32 前反向；真实在线 DL3DV 两次 optimizer 更新，loss/梯度有限、adapter 参数改变，PNG/NPZ 与指标生成成功；依赖包逐项 SHA256 检验。异步上传不会占用训练写锁。
待完成：910B 单卡 BF16、DDP/HCCL、MoXing 与双 OBS 写入集群实测。没有启动集群训练，也未获得新模型的收敛精度/速度结果。CPU BF16 探针因过慢终止，不能算作 BF16 验证通过。

## Known limits

- 当前学习目标是 adapter 预热，默认后端/encoder 冻结。不是完整最终训练配方。
- 本机格式化/CPU 测试不证明 NPU 可运行。
- 当前每个 DDP rank 独立恢复 checkpoint；可在后续集群 I/O 实测后优化为每节点一次读取。
- 整个场景的深度和相机平移统一归一化；不得改成按 rank 分别归一化后声称 SP 等价。
- 初始 val 是微调回归集合，与预训练语料重叠尚未审计。
