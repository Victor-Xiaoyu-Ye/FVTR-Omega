# DINO pool4 控制结果，2026-11-13

本地导出：`D:/中转站/fvtr_omega`。本轮实际suite为`paper_20261111_02`，
测量ID为`paper_20261112_controls_01`。本次未访问集群/OBS，结论来自导出证据。

## 完成与异常

- pool4训练step1–2000连续、唯一；24rank均complete/synced，final/best depth/best pose均2000。
- 独立测量24rank均complete/synced，3launcher均exit0。原始测量和全完成证据通过history验证。
- 最终collector比较硬件时失败：pool4全24张Ascend910B2；历史native的rank0–15为B1、16–23为B2。
- FastViT及后续native/Ω阶段未启动；不能把pool4完成写成整个suite完成。
- 个别训练launcher有退出barrier超时警告，但后续独立测量成功；不是本次汇总失败的归因。

## 同条件质量

两臂均seed3407、DL3DV、256×448、双帧训练2000更新；同Ω初始化及训练预算。
2v评估2592窗口，8v评估1296窗口；quality_contract逐项一致。8v只是评估，不是8v训练。

| 指标 | DINO native | DINO pool4 |
|---|---:|---:|
| 2v AbsRel↓ | 0.076143 | 0.130135 |
| 2v δ1↑ | 0.945948 | 0.863561 |
| 2v 相对旋转°↓ | 0.178539 | 2.161831 |
| 2v scene-point L1↓ | 0.036257 | 0.062960 |
| 2v edge AbsRel↓ | 0.384495 | 0.470855 |
| 8v AbsRel↓ | 0.082665 | 0.149744 |
| 8v δ1↑ | 0.949201 | 0.837454 |
| 8v 相对旋转°↓ | 0.576026 | 5.193898 |
| 8v scene-point L1↓ | 0.035640 | 0.081261 |
| 8v edge AbsRel↓ | 0.730654 | 0.727401 |

pool4自身2v AbsRel从0.263626降至0.130135，8v从0.269581降至0.149744。
最后500步2v从0.131582降至0.130135，8v从0.152600降至0.149744，仍有小幅改善；
不能据最终一步最好就断言完全收敛。边缘指标在1500更好，不是全部指标最终最优。

结论：当前2000步预算下，规则pool4压缩及可学习恢复仍明显损害深度和位姿。
它是有价值的压缩控制，不能代表FastViT结果，也不能证明更充分训练或结构无法恢复损失。
pool4完整运行448patch DINO encoder，仅Ω输入448→28patch；17prefix保留，总token465→45。

## 时延的证据边界

pool4独立全24张B2的2v/8v P50为139.833/143.720ms。由于历史native包含不同型号，
正式全rank比较不生成倍率。附录探索性切片可取两次共同rank16–23（全部B2），
其他环境/CASE字段全部相同；每协议8rank×3case×100次warm，共2400次：

| 协议 | native P50/P90 ms | pool4 P50/P90 ms | P50比值 |
|---|---:|---:|---:|
| 2v | 188.118 /195.051 | 141.344 /146.876 | 1.331× |
| 8v | 197.243 /203.494 | 145.259 /150.025 | 1.358× |

这是明确裁剪的同型号历史子集，不是原全24rank比较通过；新自动collector不做该筛选。
跨作业噪声仍存在，主论文速度优先使用完整匹配硬件的新测量。
计时包含resident RGB→depth/camera/FP32 points，排除IO/评估；SP1，24独立副本，不是SP加速。
scene-point L1为对应点误差，不是融合点云Chamfer/F-score。

## 复用身份与恢复

- checkpoint：`c23c5353f523bb9d602e28cb9cbcd17f9236dea63062149b4107222dd1570cd8`
- measurement：`2cffb58a087234f8e45befeaf13520ecb1019026f20191e991cf7a1a80b50cfc`
- proof：`facf2d86fdd9d61bf271e0f256366d46208e76645ff8c4cf7c629ec6ddef7574`

原始测量run为`measure_paper_v18_control_dino_pool4_s3407_paper_20261112_controls_01`。
重启从FastViT开始；完整命令见[实验协议](EXPERIMENT_PAPER_V18.md)。旧native和pool4结果均复用。
本地结构化复算保存在`D:/workspace/FVTR-Omega-assets/validation/paper-pool4-review-20261113/analysis.json`。
