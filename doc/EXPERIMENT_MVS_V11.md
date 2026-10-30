# MVS-Synth v11：原生1080P双帧微调与固定可视化

2026-10-29用户确认先做MVS-Synth。目的：在具有原生高分辨率合成GT的数据上，
观察现有FastViT+可学习恢复+Ω/DPT的细节和几何能否通过微调改善。
这是一版数据迁移实验，不是新结构消融、真实场景泛化或SOTA证明。

## 固定设置

| 项目 | 设置 |
|---|---|
| 数据 | 个人OBS `dataset/wai_dataset/mvs_synth`，固定0000–0119共120场景，每场景100帧 |
| 划分 | 场景ID确定性哈希，108训练/12验证；内部划分，不冒充官方测试集 |
| 有效内容 | 宽1920×高1080；禁止放大低分辨率图像 |
| 网络输入 | 宽1920×高1088，上下各4像素零padding；K同步偏移，padding不参与监督 |
| 视图 | 训练双帧，stride1–8；固定双帧和单帧各48个验证窗口 |
| 模型 | 完全沿用HR2：官方FastViTHD、1536→1024 adapter、完整Ω、可学习×4特征恢复、完整DPT |
| Token | 17×30=510 patches/帧 +17 camera/register prefix；不是新增Scene Token |
| 训练策略 | 964,859,065参数，六组LR沿用HR2；BN统计与未监督confidence冻结 |
| 预算 | 1000步、warmup50、BF16、activation checkpointing、每卡一场景、SP=1 |
| 验证/保存 | step0、64、250、500、750、1000；同窗口，双目的地发布 |
| 并行 | 默认3节点×8NPU；新实验节点数可改，精确resume固定world size |

HR2源run：`dl3dv_upsampling_v10_hr2_upsampling_20261028_hr2_01`，final6000。
源SHA256 `b441de5c52b064d613d567e2985019dfbf883d6ceb7918a76a9c5e366ba811e6`。
完整模型策略与源contract逐项一致，strict恢复encoder、adapter、Ω、head和所有buffers。
不使用只支持旧partial训练的stage导出器；优化器、调度器、RNG和数据流重新开始。
已有两份基座继续从本地依赖缓存读取，不需要新的外网模型权重。

监督是MVS源GT的metric z-depth和OpenCV c2w，按finite且positive过滤，不套DL3DV的98%裁剪。
当前模型loss/评价仍使用全窗口共同参考坐标与尺度归一化，因此数值不是绝对米制误差。
MVS来源不能自动当作上游Ω从未见过的数据；本轮只比较本项目微调前后。

## 集群启动

三节点都使用同一源码、环境和CAMPAIGN_ID；平台提供OUTPUT_URL与节点发现变量。
新增EXR读取依赖，先在每个节点安装requirements（安装脚本固定平台torch栈）：

```bash
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/install.sh
CAMPAIGN_ID=mvs_20261029_01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_mvs_synth_v11.sh
```

默认先准备输入和源权重，再做64步训练、验证、checkpoint双写与全节点检查。
通过后自动起新的torchrun，从64步完整恢复并训练到1000步；随后检查质量、全rank发布和
节点完成，再生成可视化。1000步如果相对step0的关键指标退化超过10%，仍保留已完成结果和
review用于诊断，作业非零退出，不自动扩展训练。真实OOM/无效梯度/IO错误不会自动降分辨率。

仅先看64步，可设`AUTO_CONTINUE=0`。之后保持同一RUN_NAME/CAMPAIGN_ID，用
`START_STAGE=train`继续；该入口先验证64步gate身份，禁止跳过检查。
训练中断后同样以`START_STAGE=train`从本run最新完整断点恢复；若尚未通过64步门槛，
用`START_STAGE=pilot RESUME=1`重跑门槛。不要把既有run用RESUME=0覆盖。

输入准备失败重试用新的共享`INPUT_ATTEMPT_ID`；通过内容校验的场景缓存保留，不重读整库。
`TASK_MODE=prepare`只完成输入与权重准备，不启动训练。

## 数据准备与恢复

`prepare_mvs_inputs.py`安全读取固定索引（禁止pickle执行全局函数），逐帧检查RGB/EXR实际尺寸、
相机、有限正深度比例、源内容SHA；每节点按场景序号取模分片，默认4个IO线程。
每帧有效比例至少10%，所有120场景需通过；异常场景明确报告并阻止ready，IO失败不假装排除。
2026-10-30修正审计与训练读取不一致：局部NaN/±Inf/非正深度按同一个finite-positive mask
屏蔽，不因一个非有限像素拒绝整帧。每帧记录六类像素计数、有效比例、正深度范围；不足10%的
帧仍阻断ready，收集同场景全部低有效帧，在节点报告`failures[].depth_failures`保存具体证据。
builder_version升为2；仅复用精确旧配方下已成功、全finite、覆盖完整且SHA/元数据一致的v1场景
回执，记录`audit_migration`来源并双写新回执，不称本次重读。失败场景无成功回执，重新全读。
固定验证避开相同相机帧对，增加稀疏跨帧z重投影和场景归一化检查。
这些检查不等于全部像素的RGB光度对应证明。

准备保存逐场景可恢复回执，源元数据/每个RGB与深度SHA进入清单；在线训练再检查内容身份。
双份bundle/ready验证成功后，才允许加载模型。输入准备可以换节点数继续；训练精确恢复不换world。
CPU准备和等待继续采用全节点每卡计算保活，模型启动前检查保活正常释放。

HR2完整源checkpoint约11.59GB，fresh准备在每节点本地缓存一份；所有大文件在集群/cache或本机D盘。
后续精确resume从MVS完整checkpoint恢复，初始化只需小身份回执，原HR2大文件不再必需。
若个人OBS源暂时不可读，可在首次准备时给`FULL_INIT_MIRROR_ROOT`提供同SHA副本。

### 2026-10-29审计失败后的重试

该次node0报告0012/0097、0030/0059触发旧的“非有限或有效比例不足”条件，训练尚未开始。
旧日志未包含统计，不能直接断定两帧是局部NaN还是大面积缺监督；本机读取对应OBS返回502。
三节点更新同一版main后，用新campaign/attempt隔离失败状态，原输入缓存路径保持不变：

```bash
cd /cache/yexiaoyu/FVTR-Omega
git pull --ff-only
CAMPAIGN_ID=mvs_20261030_01 INPUT_ATTEMPT_ID=mvs_audit_20261030_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash scripts/cluster/train_mvs_synth_v11.sh
```

若仍有低有效帧，不自动降低阈值或删除帧。详细诊断保存在每节点本地
`/cache/yexiaoyu/fvtr_omega/experiments/mvs_synth_v11/audit/node<N>.json`，
并随`preparation/<recipe_sha>/<attempt>/report<N>.json`双写到实验输入两目标。

## 输出和可视化

默认RUN_NAME=`mvs_synth_v11_1080p_mvs_20261029_01`。输出为：

- `/cache/yexiaoyu/fvtr_omega/runs/<RUN_NAME>/`
- `$OUTPUT_URL/fvtr_omega/<RUN_NAME>/`
- `obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/<RUN_NAME>/`

`metrics.jsonl`、TensorBoard和dashboard保存AbsRel/δ1、位姿、归一化点误差、边缘误差、
loss/梯度、显存、读数据时间和DI_throughput（tokens/s/npu）。DI不当作推理时延。

固定全局窗口索引为0/8/16/24/32/40，不根据效果挑选、不随world size变化。
每个样例保存到所属rank的`samples/step_XXXXXXXX/sample_XXXXXX/`：

- `comparison.png`：RGB / GT / 无mask完整预测 / 有效区AbsRel误差，GT与预测共用色域。
- `rgb_00.png`等完整网络输入图，`rgb_target_prediction.png`旧三列图。
- `geometry.npz`：全部视图深度、valid、预测/GT内外参。
- `target_scene.ply`、`predicted_scene.ply`：共享归一化参考坐标，GT-valid mask，像素步长8，无ICP。
- `sample.json`：场景/帧/参考身份、颜色范围、监督来源和分辨率。

主rank没有所有样例的本地文件，report生成器在完成验收后从双写目的地读取各rank的固定样例。
`review/report.html`是可直接打开的离线报告：step0对最终指标、六个同帧图像比较、同步旋转/缩放的
GT/初始化/微调点云，以及完整核心setting。显示点云最多3000点，仅为交互降采样；原PLY仍保留。
`review/summary.json`便于后续导入项目进展网站。

训练已完成但报告生成失败时，用原CAMPAIGN_ID和`START_STAGE=review`重建，先重新检查完成回执，
不会重训。也可以在D盘对完整导出运行：

```bash
python scripts/build_mvs_report.py --run-root <本地完整run目录> --output <D盘报告目录> --backend local
```

本地测试与小型假数据报告用于接口/排版验证，不能作为MVS模型效果。真实结果以集群run产物为准。

本地全量回归405项测试、293个子测试通过；Python编译、shell语法、图像解码及报告JavaScript
语法检查通过。浏览器策略阻止自动打开本地文件，因此页面实际渲染/交互尚未验证。OpenEXR最低
版本固定3.5，匹配已验证的内存EXR读取接口。集群完整数据、OBS和910B容量仍需本次作业验收。
