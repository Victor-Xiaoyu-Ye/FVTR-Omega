# v18 DINO native seed3407：训练完成，汇总阶段中断

审阅日期：2026-11-11。来源为用户导出的`D:/中转站/fvtr_omega`。
训练run：`paper_v18_control_dino_native_s3407_paper_20261111_01`；测量run加`measure_`前缀。
本轮是三节点论文对照中的未压缩DINO基线，尚不能证明FastViT或token压缩的收益。

## 已完成的证据

- `metrics.jsonl`训练step1–2000连续，无缺步；final与best指向同一2000步checkpoint。
- 训练、测量分别有24份complete状态与24份synced发布回执、3份exit_code=0。
- 三节点CPU任务日志均记录全节点completion通过。测量身份绑定同一final2000。
- 本机审阅的是导出记录，未重新访问OBS两目标或下载13.7GB的checkpoint载荷。

final SHA256：`d1283d507fed5d8b27d54451a25864179b6b5bd4e4a9dc66ea5b312ceb4eabc1`。
源revision为`81f17a4`。配置：DL3DV256×448，双帧训练，SP1/24个场景副本，
DINO与Ω联合微调，448patch+17prefix/帧，seed3407、2000更新、原生可学习DPT。
源码清单比对：集群保留8个本地已不在清单的旧WAI审计文件，其中一个在data目录，
使集群科学指纹80文件与本地79文件不同；所有双方共有的科学文件SHA均一致。
本次修复只改scripts/测试/文档，不改变共有的模型、数据reader、loss或优化器实现。

## 固定验证窗口的收益

| 协议 | 指标 | step0 | final2000 | 相对变化 |
|---|---|---:|---:|---:|
| 2v，2592窗口 | Depth AbsRel ↓ | 0.204 | 0.076 | −62.665% |
| 2v | δ1 ↑ | 0.608 | 0.946 | +33.770个百分点 |
| 2v | 相对旋转误差° ↓ | 0.314 | 0.179 | −43.229% |
| 2v | 边缘AbsRel ↓ | 0.555 | 0.384 | −30.741% |
| 8v，1296窗口 | Depth AbsRel ↓ | 0.181 | 0.083 | −54.443% |
| 8v | δ1 ↑ | 0.688 | 0.949 | +26.095个百分点 |
| 8v | 相对旋转误差° ↓ | 0.654 | 0.576 | −11.982% |

2v AbsRel随step0/64/500/1000/1500/2000为
0.204/0.142/0.087/0.079/0.078/0.076；最后500步仍改善2.316%。
8v最后500步AbsRel从0.082216变为0.082665，回退0.547%，属于平台附近的小幅波动。
位姿的8v改善弱于2v，不能把双帧训练当作多帧充分收敛。
后续三臂保持final2000主对比，不能针对本模型另选步数或额外加预算。

这里比较同模型step0与2000在相同内部DL3DV窗口、同尺度协议下的结果；
不能跨表与原生ScanNet++v16数字直接比较，更不能称为官方外部测试或SOTA。

## 独立测量

| 协议 | 合并P50 ms | 合并P90 ms | 峰值allocated GiB |
|---|---:|---:|---:|
| 2v | 188.611 | 193.867 | 4.398 |
| 8v | 197.353 | 202.049 | 4.793 |

使用现有比较器校验协议、rank、窗口、样本数及数值；每协议24rank×3窗口×100次=7200次，
P50/P90为合并原始计时分位数，不是各rank分位数的中位数。
Ascend910B1/BF16/SP1独立副本；计时从驻设备RGB到depth/camera/全图FP32 points，
不含I/O、H2D、质量计算与保存。这是单卡单场景时延，不能乘24声称场景加速。
训练稳态step中位数2.200s，峰值allocated19.304GiB；训练吞吐与推理时延分开。

## 中断归因与接续

node0在完成DINO测量之后执行`scripts/paper_suite.py collect`，首先回查历史native_joint8，
抛出“两份副本不一致”的笼统异常。旧代码每次扫描全suite，把持久owner与本次OUTPUT_URL
作为所有历史阶段的两个目标；更换平台作业后，历史阶段缺当前平台副本就会触发同一异常。
该代码缺陷已用本地两目标/跨作业场景复现。此次导出不含旧native_joint8两份原文，
不能仅凭原异常判定线上到底是缺一份，还是两份内容确实不同。

另一个已确认问题是node1/2不等node0汇总就进入pool4；本次这两个节点停在
wait_launch_ready，pool4目录仅launcher，无训练metrics/checkpoint。

修复保持当前阶段全rank双写，历史缺副本明确pending并排除比较表，内容冲突仍失败且附路径/SHA。
三个节点现在等待同一attempt的汇总成功或失败广播后才接续。
从`control_dino_pool4_s3407`的pilot、RESUME=0、新PAPER_ATTEMPT_ID恢复；命令见v18协议。
本地功能/故障测试通过不能替代新版本的真实OBS与910B作业验收。
本轮47项测试、37项subtests通过，包括实际shell接续、三节点汇总等待/失败广播、
历史单副本、当前缺副本、内容冲突与旧attempt拒绝；修改文件Ruff、Python编译、Bash语法和diff检查通过。

完整精度统计保存在本机资产目录
`D:/workspace/FVTR-Omega-assets/validation/paper-v18-review-20261111/analysis.json`。
