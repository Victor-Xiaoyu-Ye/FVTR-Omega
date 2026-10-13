# 高效视觉几何重建研究调研

检索截止2026-10-13；服务于FVTR-Omega的研究决策。覆盖基础模型、token/attention/模型压缩、高分辨率、稀疏query、流式记忆、SP和数据协议，重点核查2025–2026及最近一个月。采用arXiv全文、会议原文和作者官方仓库/项目页；聚合站仅用于发现线索。日期默认首次arXiv公开的UTC日期，不以抓取时间或会议年份代替。

这是针对项目的广泛调研，**不声称检尽全领域**。下列性能均为作者报告，未在本项目复现；没有下载新权重。代码/权重未核实时明确保留未知。综述范围大于实际必跑基线：实验选择见[工作计划](LONGRUN_RESEARCH_PLAN.md)，不能把文献数量变成无边界重训任务。

## 1. 最影响项目定位的发现

1. 单纯换FastViT、压缩16倍patch、增加少量scene tokens不够。Ω本身已有register交互；许多方法保留dense query而压KV，和我们的永久粗网格压缩存在关键差别。[Ω](https://arxiv.org/abs/2605.15195)、[Spark3R](https://arxiv.org/abs/2605.06270)
2. 低分辨率全局几何配HR局部分支已经有直接先例。CARVE更直接用低分辨率Q读取高分辨率K/V；“Query Decoder取S2/S3细节”需要更具体机制与强消融。[HD-VGGT](https://arxiv.org/abs/2603.27222)、[CARVE](https://arxiv.org/abs/2604.21713)
3. 几何/边缘保护、分层预算、相机和首帧保护也已有明确设计。仅给选择器换一个几何名字不足以区分。[RegimeVGGT](https://arxiv.org/abs/2606.18439)、[FlashVGGT](https://arxiv.org/abs/2512.01540)
4. 压缩与蒸馏不能只评价深度。最近学生模型也承认宽基线和跨域pose不足；这与本项目的深度接近、姿态落后高度相关，但不证明根因相同。[OTT3R](https://arxiv.org/abs/2609.36374)
5. 短视图高分辨率仍值得研究，但不是无人覆盖的空白。论文必须给完整输入到几何输出的成本和质量，不拿1000帧attention最高倍率或Gaussian渲染FPS作为对照。[AVGGT](https://arxiv.org/html/2512.02541v2)、[Speed3R](https://arxiv.org/html/2603.08055v1)

## 2. 基础模型与质量基线

| 工作/首次公开 | 原始来源 | 与本项目的关系 |
|---|---|---|
| DUSt3R / 2023-12-21 | [论文](https://arxiv.org/abs/2312.14132)、[代码](https://github.com/naver/dust3r) | pair pointmap基础；多视图需计入alignment成本 |
| MASt3R / 2024-06-14 | [论文](https://arxiv.org/abs/2406.09756)、[代码](https://github.com/naver/mast3r) | 几何加匹配表征；当前仓库后续系统不可与原checkpoint混称 |
| Fast3R / 2025-01-23 | [论文](https://arxiv.org/abs/2501.13928)、[代码](https://github.com/facebookresearch/fast3r) | 多图并行重建；已有多设备分摊DPT head，逐帧head分卡不独立构成新意 |
| VGGT / 2025-03-14 | [论文](https://arxiv.org/abs/2503.11651)、[代码](https://github.com/facebookresearch/vggt) | 原始全局/逐帧交替几何主干；比较须用修复内存问题的明确版本 |
| π³ / 2025-07-17 | [论文](https://arxiv.org/abs/2507.13347)、[代码](https://github.com/yyfz/Pi3) | 置换等变视图处理与相机/局部几何；减少固定reference依赖 |
| π³X / 2025-12-28工程发布 | [官方发布](https://github.com/yyfz/Pi3) | 独立checkpoint/工程改进；不能未经核实继承π³训练数据清单 |
| MapAnything / 2025-09-16 | [论文](https://arxiv.org/abs/2509.13414)、[代码](https://github.com/facebookresearch/map-anything) | metric几何与可选先验；RGB-only和给定几何输入必须分开，research/Apache模型不同 |
| Depth Anything 3 / 2025-11-13 | [论文](https://arxiv.org/abs/2511.10647)、[代码](https://github.com/ByteDance-Seed/Depth-Anything-3) | depth-ray与teacher/student；几何、单目、metric和NVS模型须区分 |
| VGGT-Ω / 2026-05-14 | [论文](https://arxiv.org/abs/2605.15195)、[复现说明](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) | 本项目继承的后端；compact registers与轻量dense head已属其方法。416-Reproduction和原论文大规模配方不同 |

## 3. Token、attention、蒸馏和量化

| 工作/首次公开 | 机制与来源 | 对本项目的约束 |
|---|---|---|
| FastVGGT / 2025-09-02 | [merge/attention/unmerge](https://arxiv.org/abs/2509.02560)，[官方代码](https://github.com/mystorm16/FastVGGT) | 成熟免训练对照；恢复dense路径与永久stride64不同 |
| QuantVGGT / 2025-09-25 | [旋转/平滑和几何校准量化](https://arxiv.org/abs/2509.21302)，[代码](https://github.com/wlfeng0509/QuantVGGT) | 有短序列加速，CUDA INT4算子效果不等于910B效果 |
| HTTM / 2025-11-26 | [head-wise temporal merging](https://arxiv.org/abs/2511.21317) | 通用head/时间token分配已有先例 |
| Fin3R / 2025-11-27 | [encoder适应/蒸馏](https://arxiv.org/abs/2511.22429)，[代码](https://github.com/Visual-AI/Fin3R) | 前端几何对齐是强控制，非天然加速创新 |
| FlashVGGT / 2025-12-01 | [完整Q+压缩descriptor KV+reference保护](https://arxiv.org/abs/2512.01540)，[代码](https://github.com/wzpscott/flashvggt) | 已含16倍patch KV压缩及复用；不能把少量全局描述符或首帧保护当首次 |
| AVGGT / 2025-12-02 | [早期global换frame、空间KV采样](https://arxiv.org/abs/2512.02541) | frame前置与规则KV稀疏已研究；短序列收益需重新测 |
| LiteVGGT / 2025-12-04 | [几何merging、跨层索引复用、微调/FP8](https://arxiv.org/abs/2512.04939)，[代码](https://github.com/GarlicBa/LiteVGGT-repo) | 组合最高倍率不是纯免训练或无损结论 |
| Speed3R / 2026-03-09 | [粗分支选择HR显著token+蒸馏](https://arxiv.org/abs/2603.08055)，[代码](https://github.com/Visual-AI/speed3r) | coarse-to-fine selection已很接近，需超过普通显著性选择 |
| HeSS / 2026-03-26 | [head敏感性预算](https://arxiv.org/abs/2603.25336) | 层/head敏感度分配不是空白 |
| Spark3R / 2026-05-07 | [Q/KV不对称压缩](https://arxiv.org/abs/2605.06270) | 查询信息与共享上下文作用不同；v2包含Ω扩展，复现需固定版本 |
| Lite3R / 2026-05-12 | [部分attention蒸馏、稀疏线性、FP8 QAT](https://arxiv.org/abs/2605.11354)，[代码](https://github.com/AIGeeksGroup/Lite3R) | 竞争精度不等于无损，需看绝对/相对误差变化 |
| RegimeVGGT / 2026-06-16 | [分层regime、几何边缘保护、相机/首帧KV保护](https://arxiv.org/abs/2606.18439) | 已直接覆盖“保护几何token+分层预算+pose路径” |
| VGGT-Prime / 2026-09-20 | [router分配pooling/代理/full attention](https://arxiv.org/abs/2609.23733) | 最新路由先例；硬件等条件不全时不导入跨论文时延排名 |
| OTT3R / 2026-09-28 | [π³到102M学生、相对pose蒸馏](https://arxiv.org/abs/2609.36374)，[代码](https://github.com/TheFourthKaramazov/OTT3R) | 同时压模型是强竞争路线；teacher pose一致性不是GT pose精度 |
| Does the VGGT Family Need All Layers? / 2026-09-29 | [裁层、special/patch分别校准，含Ω](https://arxiv.org/abs/2609.36842) | Ω后端也需压缩控制；参数比例不能等同整网加速 |
| VASC / 2026-10-01 | [value差异+跨层未满足需求的稀疏预算](https://arxiv.org/abs/2610.01013)，[代码](https://github.com/kosakayamahoo-design/VASC) | “内容重要性+覆盖”已进一步细化，GPU稀疏kernel需移植验证 |
| BC-attention / 2026-10-07 | [Hardware-Aware Calibrated Clustered Attention](https://arxiv.org/abs/2610.09274) | 将hardware locality纳入稀疏设计；backbone速度不等于整网 |
| Zebra3D / 2026-10-08 | [线性/稀疏混合attention、校准与关系蒸馏](https://arxiv.org/abs/2610.12727) | 最新预印本；不能再泛称首个混合高效attention/关系蒸馏 |

另核验了[eVGGT](https://arxiv.org/abs/2509.15880)的机器人策略任务和[Distill3R](https://arxiv.org/abs/2602.00865)学生方案。机器人encoder速度不能直接当完整重建速度。未核实名为EfficientVGGT、LightVGGT、VGGTQuant的独立原文，不能与eVGGT/LiteVGGT/QuantVGGT混用；这不是不存在的证明。

### 带条件的速度证据：不作跨论文排名

| 工作/论文表 | 作者报告条件 | 实际可推导的结论 |
|---|---|---|
| [AVGGT v2](https://arxiv.org/html/2512.02541v2) | A100/FA2，10视图，.307→.291秒；同表AUC@5 63.176→59.583；dtype/尺寸未在所读段确认 | 约1.055倍；同文800帧约7.94倍，不能移用最高倍率 |
| [Speed3R](https://arxiv.org/html/2603.08055v1) | H100、π³，32图.50→.37秒；1024图202.39→16.38秒；精度格式/尺寸未核实 | 约1.35倍对12.4倍，序列规模是决定性条件 |
| [RegimeVGGT](https://arxiv.org/html/2606.18439v1) | H800/518×392，1000图477.3→71.5秒，100图6.8→3.0秒 | 约6.68/2.27倍；无已核8–24帧时延 |
| [FlashVGGT](https://arxiv.org/html/2512.01540v2) | H800，1000图372.80→35.32秒；推理尺寸/dtype未独立确认 | 约10.55倍，不能把训练设置直接补成测速条件 |
| [QuantVGGT](https://arxiv.org/html/2509.21302v4) | RTX4090/CUDA INT4，20图约2.49倍，显存约3.65倍减少 | 真实短视图竞争路线；低比特核、质量和移植成本须同时报告 |
| [Ω裁层](https://arxiv.org/html/2609.36842v1) | RTX6000Ada，30图，48→30 blocks，整网1.98→1.58秒 | aggregator参数降37.5%，整网时延约降20.2%，不是同一比例 |
| [CARVE Table3](https://arxiv.org/html/2604.21713v1) | H200，32图、预热后100次，1036²：15.26FPS对HR VGGT2.54FPS | 约6倍相对朴素HR；低分VGGT518²为24.85FPS，不能混分辨率 |
| [Zebra3D](https://arxiv.org/html/2610.12727v1) | MI355X、编译BF16、1024图518×378，VGGT6.2倍、π³7.1倍 | 7.1倍不是VGGT结果；编译/稀疏kernel不是910B证据 |

Lite3R的一个BlendedMVS表中AbsRel .0184→.0271（相对增加约47%），配合约1.76倍推理加速；因此“竞争质量”不能重述为“无损”。LiteVGGT的FP8组合也有明确重建误差代价。以上均需在选定协议重测。[Lite3R原文](https://arxiv.org/html/2605.11354v1)、[LiteVGGT原文](https://arxiv.org/html/2512.04939v1)

## 4. 高分辨率、稀疏query和相邻任务

| 工作/首次公开 | 原文/机制 | 必须区分的任务与创新边界 |
|---|---|---|
| Depth Pro / 2024-10-02 | [多尺度细节与边界协议](https://arxiv.org/abs/2410.02073)，[代码](https://github.com/apple/ml-depth-pro) | 单目方法；可借边界指标和局部细节控制，不替代联合pose基线 |
| UniQueR / 2026-03-24 | [稀疏3D queries读多视图、输出Gaussians](https://arxiv.org/abs/2603.22851)，[项目](https://uniquer3d.github.io/) | NVS/场景补全，典型Q4096、每query64 Gaussians；PSNR不证明几何精度 |
| HD-VGGT / 2026-03-28 | [低分几何、HR引导上采样、浅层refiner和feature modulation](https://arxiv.org/abs/2603.27222) | 直接HR邻居；报告16张910C训练两周，不是910B推理或本项目时间预算 |
| LSRM / 2026-04-06 | [surface voxels、3D距离路由、HR残差、block SP](https://arxiv.org/abs/2604.05182) | 已知相机的object NVS；“几何路由+SP”已有先例，任务有区别 |
| CARVE / 2026-04-23 | [Unlocking the Power of Critical Factors for 3D Visual Geometry Estimation](https://arxiv.org/abs/2604.21713)，[官方仓库，目前占位](https://github.com/aim-uofa/CARVE) | 低分Q读HR KV、零初始化gate，加几何一致性训练；最直接的融合对照 |
| ATSplat / 2026-07-22 | [误差监督uncertainty、选择3D anchor扩展](https://arxiv.org/abs/2607.20417) | RE10K→DL3DV的NVS；1136FPS是渲染，不是重建 |
| PocketSplat / 2026-10-02 | [world-space latent allocation与固定输出预算](https://arxiv.org/abs/2610.03192) | mobile资产构建、使用capture pose/alignment；输出数量不等于执行量 |
| EagleDepth / 2026-10-03 | [低分latent引导高分像素深度](https://arxiv.org/abs/2610.04554) | 单目相邻路线；本轮不引入未完整核对的速度数字 |

CARVE是最终方法名；优先引用已公开最终论文，不继续引用旧匿名OpenReview标题。截至本轮其官方仓库只有README/LICENSE，未见实现或权重；当前可做的是明确标注的CARVE式结构控制。论文同时讨论数据、loss、对齐策略，与其比较需分开结构和配方作用。HD-VGGT公开可下载checkpoint/完整可复现时延本轮未确认；不能造一列“官方复现”。

PocketSplat附录D说明移动端图仍保留N行再以opacity屏蔽未选项，最后导出B；因此精简输出不代表网络按B计算。其4视图256×448、FP32移动端资产构建约10秒量级，和Gaussian渲染帧率属不同指标。[原文](https://arxiv.org/html/2610.03192v1)

本项目值得测试的是相机误差/遮挡下的几何证据补充，而不是重复“有少量query”。必须优于FPN/普通融合、均匀/边缘/预测误差采样；新增相机反馈与仅深度refinement分开消融。可见性mask、几何残差、难例监督都是已知工具，不单独宣称原创。

## 5. 流式、记忆和长序列

| 工作/首次公开 | 原始来源 | 机制及边界 |
|---|---|---|
| Spann3R / 2024-08-28 | [论文](https://arxiv.org/abs/2408.16061)、[代码](https://github.com/HengyiWang/spann3r) | working/long-term空间记忆；压缩近似，仍可能漂移 |
| SLAM3R / 2024-12-12 | [论文](https://arxiv.org/abs/2412.09401)、[代码](https://github.com/PKU-VCL-3DV/SLAM3R) | I2P窗口+L2W配准；窗口未来上下文/等待须计入 |
| CUT3R / 2025-01-21 | [论文](https://arxiv.org/abs/2501.12387)、[代码](https://github.com/CUT3R/CUT3R) | 固定持久state与ray查询；不是离线双向模型的精确cache |
| MUSt3R / 2025-03-03 | [论文](https://arxiv.org/abs/2503.01661)、[代码](https://github.com/naver/must3r) | 对称decoder、层级memory、3D反馈；重渲染和因果预测计时不同 |
| StreamVGGT / 2025-07-15 | [论文](https://arxiv.org/abs/2507.11539)、[代码](https://github.com/wzzheng/StreamVGGT) | 因果attention/KV与teacher蒸馏；未剪KV随序列增长 |
| WinT3R / 2025-09-05 | [论文](https://arxiv.org/abs/2509.05296)、[代码](https://github.com/LiZizun/WinT3R) | 局部窗口+全局camera token pool；pool非恒定存储 |
| TTT3R / 2025-09-30 | [论文](https://arxiv.org/abs/2509.26645)、[代码](https://github.com/Inception3D/TTT3R) | 在线学习视角的state更新；不等于保存全部历史证据 |
| XStreamVGGT / 2026-01-03 | [论文](https://arxiv.org/abs/2601.01204)、[代码](https://github.com/ywh187/XStreamVGGT) | importance pruning+KV量化；模拟量化和实际低比特kernel区分 |
| InfiniteVGGT / 2026-01-05 | [论文](https://arxiv.org/abs/2601.02281)、[代码](https://github.com/AutoLab-SAI-SJTU/InfiniteVGGT) | key diversity和层预算，保留首帧anchor；近似压缩 |
| LongStream / 2026-02-13 | [论文](https://arxiv.org/abs/2602.13172)、[代码](https://github.com/3DAgentWorld/LongStream) | keyframe-relative pose、尺度学习、cache一致训练/刷新；参考管理已有先例 |
| VGG-T³ / 2026-02-26 | [论文](https://arxiv.org/abs/2602.23361)、[代码](https://github.com/nv-dvl/vgg-ttt) | TTT MLP全局场景记忆、分布式推理；场景构建是offline |
| LoGeR / 2026-03-03 | [论文](https://arxiv.org/abs/2603.03269)、[项目](https://loger-project.github.io/) | chunk双向、全局TTT+局部完整KV；紧凑全局/详细局部组合已有先例 |
| FrameVGGT / 2026-03-08 | [论文](https://arxiv.org/abs/2603.07690) | coherent整帧证据块与原型记忆；不能把整帧证据保护当首次 |
| STAC / 2026-03-18 | [论文](https://arxiv.org/abs/2603.20284)、[代码](https://github.com/Rainzor/STAC) | temporal working+voxel spatial KV、chunk4、首帧保护；总空间cache随场景范围增长 |
| RetrieveVGGT / 2026-05-10 | [论文](https://arxiv.org/abs/2605.09644)、[代码](https://github.com/zzctmd/RetrieveVGGT) | 相似帧检索和空间稀疏；活跃attention受限不等于全部元数据恒定 |
| LoG-VGGT / 2026-09-18 | [论文](https://arxiv.org/abs/2609.21437) | window4/stride2、跨窗口cache、camera-to-register全局修正；默认最终pose用完整序列 |

StreamVGGT与未核实的“StreamingVGGT”不重复计数；XStreamVGGT还有同作者同题[第二arXiv记录](https://arxiv.org/abs/2602.21780)，不算两份独立证据。[VGGT-SLAM](https://arxiv.org/abs/2505.12549)及[2.0](https://arxiv.org/abs/2601.19887)提供显式全局优化/回环对照，与纯神经memory分开评价。

关键口径：StreamVGGT的约.07秒是40帧流的**末帧更新**，不是重建全部40帧；LoG-VGGT默认包含完整序列之后的修正，不能当严格在线结果；VGG-T³的分布式fast weights已经比较Ulysses并行VGGT。因此泛称cache/scene memory/SP新颖不成立。[StreamVGGT v2](https://arxiv.org/html/2507.11539v2)、[LoG-VGGT](https://arxiv.org/html/2609.21437v1)、[VGG-T³](https://arxiv.org/html/2602.23361v1)

我们的复杂度推论：固定局部窗口不自动限制全局camera/register池、host KV或输出地图；LoG-VGGT收集所有窗口register时存储随窗口数增长，其camera-to-all-register阶段也不能称严格线性。FlashAttention避免显式存储完整attention矩阵，不能把所有实现的实际显存都笼统称平方增长。所有“恒定memory”主张必须列出究竟限制哪部分。

## 6. Scene Parallel的定位

[Ulysses](https://arxiv.org/abs/2309.14509)、[Ring Attention](https://arxiv.org/abs/2310.01889)、[USP](https://arxiv.org/abs/2405.07719)、[LoongTrain](https://arxiv.org/abs/2406.18485)已经提供序列分片/通信的系统基础。LSRM有几何block SP，VGG-T³有分布式重建，Fast3R有逐帧head分卡。

动态SP2/4/8可以成为有价值的系统贡献，但需证明：同语义预测/loss/梯度、reference归属正确、1×8/2×4等分组无交叉污染、非整除切片正确；在固定总卡数下比固定分组/DDP有实测吞吐或容量收益。只通信scene tokens属于改变模型的近似，不能称原attention的精确并行。墙钟、每场景NPU秒和通信字节一起报告。

## 7. 数据曝光与评估协议

| 数据 | 原始证据 | 可写的结论 |
|---|---|---|
| DL3DV | [Ω Sec3.5](https://arxiv.org/html/2605.15195v1)、[MapAnything数据](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md)、[DA3](https://arxiv.org/abs/2511.10647) | 多个基础模型训练来源；内部holdout不是天然zero-shot |
| ScanNet++/v2 | 同上，Ω附录承认早期使用；MapAnything有v2 | 后期从训练中剔除不抹除早期曝光；需具体checkpoint/scene审计 |
| MVS-Synth | Ω、MapAnything research、DA3、CARVE/HD-VGGT均披露来源 | 可作几何诊断，不能称Ω未见数据集 |
| T&T | [MapAnything处理说明](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md)的MegaDepth管线注明包含T&T | 需核物理场景/图像；目录名不同不是独立数据证据 |
| ETH3D/DTU/7Scenes | 常见评价来源，需核全部上游/teacher版本 | 未在披露名单出现仅表示未列出；内部数据/图像预训练仍可能未知 |

区分三种记录：论文收集来源、仓库支持的reader、**具体权重实际训练名单**。Ω论文广泛来源不能直接当416-Reproduction的逐scene完整清单；后者以官方配方、本地SHA、已匹配manifest和仍未知部分分别记录。teacher也带来上游知识，蒸馏不会清除曝光。

[DA3官方benchmark](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/BENCHMARK.md)与[MapAnything WAI处理](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md)使用不同场景子集：所查版本ScanNet++为20对30、ETH3D为11对13。DTU49与DTU64、给定pose与预测pose、毫米与米不能混表。Ω论文10帧测试与其复现的多视图测试也不同。必须统一scene/frame/mask/尺度/融合与对齐协议后重跑，不能直接拼论文数字。

建议主评价：已验收的ScanNet++场景holdout做真实HR细节，ETH3D做互补真实表面，DTU另作object-scale；Ω同协议短视图depth/pose继续作为锚点。数据未获取或未验收前只是候选。真实深度缺失的薄结构不能用伪标签自证，边界指标参考[Depth Pro](https://arxiv.org/html/2410.02073v1)的有效监督范围，pose/跨视图一致性同时报告。

## 8. 对工作计划的具体改变

- 主线限定离线短多视图HR重建；流式/SP后置，不为了全功能同时打开所有模块。
- 先诊断永久粗token是否损失对应证据，区分encoder表示、空间预算和优化不足；不能只继续更大数据长训。
- 先用普通融合与oracle预算实验判断有无改进空间，再实现可见性/几何收益选择和相机反馈。候选机制不是已确认原创或有效的方法。
- 必须比较强Ω压缩方法、CARVE/HD-VGGT式HR基线及同数据微调Ω；数据/训练预算不是隐藏变量。
- 以同910B端到端Pareto曲线为主要效率证据，争取交叉GPU验证；算子移植不成熟的对照明确披露。
- 主论据是跨数据几何质量、pose保持、边界与预算；DI、token数、显存和SP属于支持指标。

详细实验矩阵、预期目标、失败后转向与正常节奏见[工作计划](LONGRUN_RESEARCH_PLAN.md)。若核心机制无法超越简单控制，当前实现可作为工程/实证基础，但不能靠模块数量补足方法论文贡献。

## 9. 证据保存与后续更新

本地完整检索笔记在D:/workspace/FVTR-Omega-assets/validation/research-survey-20261013/，分为efficiency.txt、highres_evaluation.txt、streaming.txt，保留所读版本、章节、数字条件和未确认项；未向C盘下载大文件。仓库本文提供可移植的主要来源与结论，不依赖本机笔记才能理解。

启动对比前重新核对官方代码/权重的可用性并固定commit；提交论文前再做一次截止日期更新。非常新的预印本只作为当前先例和待复现对象，不能仅凭作者摘要称其性能已被独立验证。未知硬件/dtype/尺寸的报告不进入严格跨方法速度排名。
