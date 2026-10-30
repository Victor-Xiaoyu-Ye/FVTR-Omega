# ScanNet++ v2：原生高分辨率双帧适应

2026-10-30，用户将本轮从MVS-Synth换为ScanNet++。本轮回答：已在DL3DV上训练的
FastViT+可学习恢复+Ω/DPT，在原生高分辨率室内场景上微调后，细节、深度和位姿能改善多少。
模型保持不变，不同时加入Scene Token、High-Res Memory或SP。MVS失败记录保留，实验暂停。

## 数据和固定设置

| 项目 | 设置 |
|---|---|
| 数据源 | `obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/dataset/wai_dataset/scannetppv2` |
| 候选范围 | 固定956场景索引；额外50个未索引场景缺渲染GT，不纳入 |
| 划分 | 固定场景哈希，860训练/96验证；内部微调划分，不是官方测试划分 |
| 监督 | 渲染mesh的metric z-depth、OpenCV c2w、相机内参；屏蔽匿名区域 |
| 内容尺寸 | 宽1752×高1168，保留原生像素，不裁剪、不上采样 |
| 网络输入 | 宽1792×高1216；左右各20、上下各24像素padding，K同步偏移 |
| 帧数 | 训练双帧；验证固定48个双帧窗口和嵌套的48个首帧窗口 |
| Token | 每帧19×28=532 patches，另有17个原Ω camera/register prefix |
| 模型 | 与HR2相同：FastViTHD、1536→1024 adapter、完整Ω、可学习×4恢复、完整DPT |
| 更新参数 | 964,859,065；六组LR沿用HR2，BN统计和未监督confidence冻结 |
| 训练预算 | 1000步、warmup50、BF16、activation checkpointing、每卡一个双帧场景、SP=1 |
| 验证 | step0、64、250、500、750、1000，固定窗口/可视化身份 |
| 拓扑 | 默认3节点×8NPU；准备阶段和新run可改变节点数，精确resume固定world size |

这是3:2原生内容，不能标成1920×1080。相同输入下stride16的密集网格为76×112=8512 patches，
当前压缩16倍；这不等于16倍推理提速。真实显存和容量由64步阶段验证，不因失败自动降分辨率。

已保存的证据仅为3场景12帧实读：RGB/GT均1752×1168，正深度83.1%–99.2%；
该比例尚未扣除匿名区，也不能代表956场景全库。完整可用规模以本次集群审计为准。

## 审计和采样

仅使用`rendered_depth`，不将`completed_depth`、MoGe/DA3等teacher输出当GT。
源metadata的历史OpenGL→OpenCV转换已经应用，不重复翻轴。`anon_mask`的0无效、255有效；
当前WAI以JPEG存mask，固定亮度>=128为有效，避免压缩噪声把近黑区域重新纳入。
有效监督为匿名mask与finite-positive深度的交集，padding始终无效。

三个节点按场景分片，默认每节点4个IO线程。检查全部候选RGB、匿名mask、EXR、相机及载荷SHA；
`is_bad`/`_is_interpolated`帧显式排除，每个质量排除记录原始ID、序号和原因。
原生有效覆盖不足10%的帧排除，不降低阈值；I/O、缺文件、解码、尺寸或相机错误仍使准备失败。
没有合格帧对的场景明确记录排除。至少保留预划分训练/验证场景的80%（688/77），否则不发布ready。

双帧基于原始序号间隔1–8和共视信息选择，删帧不会缩短原时间间隔。
共视矩阵可能保存计数，先按各自对角线归一化，要求
`min(Cij/Cii, Cji/Cjj)>=0.25`；不是直接拿原始数值与0.25比较。
参考repo使用双向平均，本轮取双向最小比例，确保两张图各自都有足够重叠。
在线reader仅从审计后的帧对确定性取样；源内容变化、坏数据不在训练中偷偷换帧/换场景。
训练按全局sample index确定性地均匀选场景，再均匀选该场景的合格帧对。
验证场景始终留在验证划分：从合格验证场景中确定性选择12个，每个4个不同首帧的窗口，
单帧嵌套取同窗口首帧，进行稀疏跨帧几何检查。其余验证场景不转入训练。
选择独立于模型效果，报告固定清单与选择规则，不能把48窗口指标说成全验证集指标。

全局manifest保留场景/帧ID、原始序号、训练对与逐场景记录的SHA；较大的相机/载荷记录按场景加载。
场景审计缓存、失败广播、输入快照、ready最后发布及双份回读沿用既有机制。
所有长CPU阶段在每节点每卡运行计算保活，模型启动前严格释放。

## 初始化和启动

HR2源run为`dl3dv_upsampling_v10_hr2_upsampling_20261028_hr2_01`，final6000；
完整checkpoint SHA256为`b441de5c52b064d613d567e2985019dfbf883d6ceb7918a76a9c5e366ba811e6`。
strict加载全部encoder/adapter/Ω/head/buffers，重新开始optimizer、scheduler和数据流。
首次每节点缓存一份源权重，后续从本run精确resume，不需要重复下载原HR2大文件。
现有FastViT/Ω依赖不变，无额外外网预训练模型。

三个节点运行相同main版本和命令；平台提供OUTPUT_URL和节点发现变量：

```bash
cd /cache/yexiaoyu/FVTR-Omega
git pull --ff-only
bash scripts/cluster/install.sh
CAMPAIGN_ID=scannetpp_20261030_01 \
INPUT_ATTEMPT_ID=scannetpp_audit_20261030_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_scannetpp_v11.sh
```

默认准备→64步→双写和全rank检查→精确恢复到1000步→完成检查→报告。
64步检查梯度、显存余量、吞吐、数据读取和完整发布，不要求人工批准。
1000步比较step0关键指标，退化超过10%或其他检查失败则非零退出；保留checkpoint和报告供诊断。

- 只准备数据和权重：增加`TASK_MODE=prepare`。
- 只到64步：增加`AUTO_CONTINUE=0`；之后同CAMPAIGN_ID用`START_STAGE=train`。
- 未通过64步时中断：同run用`START_STAGE=pilot RESUME=1`；没有合法断点时明确失败。
- 已通过64步后中断：同run用`START_STAGE=train`，从本run最新完整断点恢复。
- 输入审计失败重试：保持实验缓存，使用新的共享`INPUT_ATTEMPT_ID`，复用校验通过的场景。
- 仅重建报告：同CAMPAIGN_ID用`START_STAGE=review`，先检查完整训练回执，不重训。

不要复用MVS的CAMPAIGN_ID/RUN_NAME或将已有run以RESUME=0覆盖。新输入默认独立放在
`/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11`及双份`inputs/scannetpp_v11`。

## 结果和解释边界

默认run为`scannetpp_v11_native_scannetpp_20261030_01`，同时保存到本地/cache、
`$OUTPUT_URL/fvtr_omega/<RUN_NAME>/`和个人OBS的`fvtr_omega/runs/<RUN_NAME>/`。
`metrics.jsonl`、TensorBoard和dashboard记录深度AbsRel/δ1、位姿、归一化点误差、边缘误差、
loss/各组梯度、显存、数据等待与DI_throughput；DI不是推理时延。

固定样例0/8/16/24/32/40保存RGB、渲染GT、完整深度预测、有效区误差、全部视图NPZ及共同参考坐标PLY。
GT/预测共用颜色和场景尺度，不做ICP或独立缩放。`review/report.html`比较step0与最终结果，
包含同步旋转的GT/初始化/微调点云；`review/summary.json`可导入进展网站。
原始PLY保留，网页点云最多3000点用于交互显示。

模型监督和评估仍按首帧参考及全窗口共同尺度归一化，不能将结果声称为绝对米制预测。
这是内部微调前后对比，不证明上游Ω未训练过ScanNet++，不等于官方泛化、SOTA或推理速度结果。
本地CPU单元测试也不能代替集群OBS、全库完整性、910B/HCCL和真实容量验收。

本次本地全仓回归441项测试、311个子测试通过；另有准备/reader联合43项、8个子测试通过，
覆盖双节点准备、缓存复用和动态bundle完整性。Python编译、lint/格式、shell语法与diff检查通过；
报告PNG解码和JavaScript语法通过，真实浏览器交互未验收。
