# DL3DV 三臂固定预算对照：final2000 已齐

复核日期：2026-11-14。完整机器可读证据见 [review JSON](D:/workspace/FVTR-Omega-assets/validation/paper-controls-review-20261114/analysis.json)、
[分析报告](D:/workspace/FVTR-Omega-assets/validation/paper-controls-review-20261114/analysis.md) 和 [统一目录](evidence/experiment_catalog_20261114.json)。
本记录补齐 [DINO native](RESULT_PAPER_V18_DINO_NATIVE.md) 与 [pool4](RESULT_PAPER_V18_POOL4.md) 的历史复盘。

## 完成和共同协议

FastViT 完成连续 2000 次训练更新，final/latest/best_pose=2000，best_depth=1500。
独立测量 24 个 rank 均 complete、发布 synced，三个 launcher 均 exit=0。
原始评测分片重算覆盖 2v 的2592、8v 的1296个唯一窗口，聚合误差小于5.5e-7。
训练导出仅有rank0最终回执；本机没有11.6GB checkpoint实体，不宣称重验全部训练rank或权重字节。
三个控制结果已收集；大suite仍标记partial，是另六个阶段pending，不是这三组失败，pending_publication为空。

共同条件为 DL3DV 伪几何、448×256、2帧训练、2000步、seed3407、24个数据并行进程，
相同固定窗口与损失/优化预算。全部测量统一使用final2000，8帧是评估外推，不是8帧训练。
DINO native/pool4 的encoder和后端来自同一个Ω权重；FastViT来自Apple预训练并新增adapter。
因此这是固定预算下迁移/压缩路径比较，不是消除了预训练适配差异的encoder能力排名。

FastViT只用S4；1536→1024 adapter、可学习PixelShuffle×4、完整DPT和后端参与训练。
没有Scene Token、High-Res Memory或高分辨率skip，不能当作最终16帧模型。
native为448 patch/frame，两个压缩臂为28；加入17 prefix后，总token为465→45。
16倍只指patch数，实际含prefix总数减少10.333倍。

## 统一 final2000 结果

| 模型 | 评测 | AbsRel ↓ | δ1 ↑ | 相对旋转° ↓ | 归一化Point L1 ↓ | 边缘AbsRel ↓ |
|---|---|---:|---:|---:|---:|---:|
| DINO native | 2v | 0.076 | 0.946 | 0.179 | 0.036 | 0.384 |
| DINO pool4 | 2v | 0.130 | 0.864 | 2.162 | 0.063 | 0.471 |
| FastViT S4 | 2v | 0.212 | 0.722 | 5.494 | 0.102 | 0.672 |
| DINO native | 8v | 0.083 | 0.949 | 0.576 | 0.036 | 0.731 |
| DINO pool4 | 8v | 0.150 | 0.837 | 5.194 | 0.081 | 0.727 |
| FastViT S4 | 8v | 0.300 | 0.620 | 19.892 | 0.177 | 0.945 |

压缩本身引入精度损失：pool4相对native的2/8v AbsRel增加70.909%/81.144%。
同为28 patch，FastViT相对pool4再增加62.989%/100.080%。这些负结果必须保留；
它们支持细节恢复与几何适配的必要性，不能写成“单换FastViT已超过Ω”。

FastViT最后500步2/8v AbsRel恶化1.014%/2.238%，边缘恶化6.537%/4.601%；
相对旋转仍改善1.980%/0.804%。判断为深度平台、位姿缓慢改善，而非充分收敛。
全部训练步裁剪前梯度范数超过1，最后100步中位20.164；这是优化诊断，不是已证实的bug根因。

## 速度、可视化和论文边界

native使用16×910B1+8×910B2，pool4为24×910B2，FastViT为16×910B2+8×910B1。
比较器给出incompatible_hardware，三臂speedup为null；不自动挑同型号rank拼加速倍数。
原始按硬件分层的独立时间保留在review JSON，训练监控指标不作为论文证据。

48 PNG、48 NPZ、96 PLY完整。PNG实际三列RGB/伪标签/GT有效区预测，尽管sample.json误写四列；
展示按真实三列标注。Point L1是共享归一化坐标内的对应点误差，不是可见表面Chamfer或全mesh评测。
完整表和配置适合补充材料；正文可用紧凑对照解释为什么压缩后仍需恢复。

## 身份

- FastViT final2000 checkpoint SHA：`6c7d8227f4375c09446f363c390b0046c7efe51f31c5580ea4f6aa8f6133c502`。
- review JSON SHA：`63d771a2c163c2670833662998a4481aea40f238b3adcbd1218637cb3dc4b567`。
- catalog SHA：`33f74738f7f9cf648dcf5d1972f61180bb390ee141550b7bd3bf9b1e28b99c99`。
- 原始导出：`D:/中转站/fvtr_omega/measure_paper_v18_control_fastvit_s4_s3407_paper_20261113_fastvit_01`。
- 小文件与四个固定定性案例已存入review目录evidence，不依赖中转目录长期保留。
