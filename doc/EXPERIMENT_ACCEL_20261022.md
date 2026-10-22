# 2026-10-22：联合适应与 token 压缩归因实验

本轮使用新 `SUITE_ID=accel_20261022_01`。旧作业 `accel_20261019_01` 已出现64步训练记录，但完整发布/恢复点未确认；按用户决定，不等待旧故障取证，本轮从已固定的v8 best重新开始联合微调。旧结果不覆盖，也不把这次启动称为从64步续训。

## 要回答的问题与执行顺序

| 顺序 | 实验 | 初始化 | Ω patch/view | 要回答的问题 |
|---|---|---|---:|---|
| 1 | `joint` | v8 best/step5750 | 28 | 解除Encoder和后端冻结后，当前模型的位姿与整体几何能恢复多少？ |
| 2 | `fastvit_s4` | Apple FastViTHD + Ω基座，adapter按固定seed初始化 | 28 | 相同训练预算下，FastViT压缩方案的质量与时延是多少？ |
| 3 | `dino_pool4` | 同一Ω基座，DINO输出后4×4平均池化 | 28 | 保留DINO表示时，压缩/空间网格路径造成多少退化？ |
| 4 | `dino_native` | 同一Ω基座，原生DINO | 448 | 同数据、同预算联合微调的原密度参照是什么？ |

joint是质量恢复实验，继承v8历史；后三组才是共同基座的归因控制。DINO池化同时改变后端网格、RoPE和Dense Head输入，不能将差异解释为纯粹删除attention计算的效果。FastViT与DINO的差异还包含预训练来源和adapter；这三组不是完整2×2因子实验。

## 固定条件

- 旧DL3DV：5718训练场景、648验证场景；在线读RGB与几何，已有清单/权重在节点本地校验缓存。没有新增数据或HF模型依赖。
- 输入256×448；2/4/8/16帧混合，同一步各rank一致；每rank一个场景，SP=1。3节点×8卡时每步24个窗口。
- 每组6000步、300步warmup、BF16和activation checkpointing。联合训练Encoder、完整Ω、Camera及Depth Head；BN统计和无监督confidence投影冻结。
- depth/camera/gradient/point权重保持1/1/.1/.5；所有模型使用相同监督与固定验证窗口。保留相机旋转/平移/FoV分项、相对旋转、共同坐标点误差。
- joint从v8 best固定SHA `706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355` 初始化，sample_offset=258000。三个fresh控制seed=3407、sample_offset=0，共享样本流与后端学习率。
- 当前不开High-Res Memory、Scene Token、FVTR改序、SP或cache。先取得迁移与压缩的实验结果，再选择需要解决的瓶颈。

实际配置以 `configs/dl3dv_joint_v9.yaml` 和三个 `configs/dl3dv_control_*.yaml` 为准，不复制新的训练数学配置。完整加载、保存和恢复规则见[实验v9](EXPERIMENT_V9.md)和[加速基线协议](ACCELERATION_BASELINE.md)。

## 启动单

三个节点在未运行训练的checkout中更新到相同main提交；平台提供 `OUTPUT_URL`、节点身份及主节点地址。先确认三个节点 `git rev-parse HEAD` 相同。

```bash
git -C /cache/yexiaoyu/FVTR-Omega fetch origin
git -C /cache/yexiaoyu/FVTR-Omega switch main
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main
git -C /cache/yexiaoyu/FVTR-Omega rev-parse HEAD

SUITE_ID=accel_20261022_01 \
SUITE_START_MODEL=joint SUITE_START_STAGE=pilot SUITE_RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_acceleration_suite.sh
```

每组依次执行64→1000→6000步，64/1000验收通过后自动恢复继续；当前组6000步且全rank双写验收通过后自动切换下一组。不会把三个节点拆成三个独立实验。节点数可用于新实验调整；同一run精确恢复时world size必须保持一致。

本启动单仅用于此次首次启动。中断后保留SUITE_ID及实际失败模型，按[恢复规则](ACCELERATION_BASELINE.md)设置显式阶段和resume；不要再次使用上述fresh命令覆盖已有训练。新作业不会读取旧v9未确认的断点；v8初始化和同份输入bundle继续复用。

### 本轮回执故障后的恢复

10月22日日志已定位个人OBS回执覆盖写后的 `receipt_readback` 不一致。修复使用隔离的元数据读取，保留完整双写和SHA；每节点在模型加载前自动探测两个输出目标的缺失→创建、同长度覆盖和不同长度覆盖。本地CPU回归不代表实际MoXing已经验证，集群日志必须出现 `publication_preflight` 的 `status=passed`。

在旧作业已退出后，三个节点更新到同一main。保留 `SUITE_ID=accel_20261022_01`，设置 `SUITE_RESUME=1`，不要再次用fresh命令。先按最后实际保存的阶段选择：不超过64步用 `pilot`；65–1000步用 `soak`；1000步门槛已经通过、正式训练中断才用 `train`。仅末尾发布堆栈不能确定保存步数；最终以恢复时全局固定且SHA校验通过的checkpoint为准。

若此次仍是首个64步pilot退出发布失败：

```bash
SUITE_ID=accel_20261022_01 \
SUITE_START_MODEL=joint SUITE_START_STAGE=pilot SUITE_RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_acceleration_suite.sh
```

这会恢复已有完整状态，补齐发布后重新检查64步门槛，再自动继续；没有有效完整断点时明确报错，不能自动从v8重新初始化冒充续训。元数据子进程只处理小文件，训练RGB/深度在线缓存和大权重读取路径保持原样；其额外I/O开销仍需由集群实测。

## 验收与效果预期

64步检查完整前反向、四种帧数、所有参数组有限非零梯度、显存和双份保存；1000步检查同窗口质量变化、数据等待与完整状态恢复。现有工程门槛失败会停止，不自动改学习率/帧数/精度。此前旧代码的发布故障根因未确认；当前main已包含有界最终发布重试与具体错误输出，不把它当作远端故障已解决的证明。

科学判断独立于工程门槛：

- joint应同时报告2帧和8帧相对旋转、平移、AbsRel/δ1、共同坐标point L1，对比其实际step0及v8；不能用FoV或总loss下降代替位姿改善。争取相对旋转有明确的两位数百分比改善，这是待验证目标，不是保证或自动晋级条件。
- 三个fresh控制报告同一步数下的质量和学习曲线；若DINO池化明显落后原密度，优先检验压缩路径；若同28 token下FastViT进一步落后，优先检验特征迁移。单一池化方式不代表所有压缩方法的极限。
- 深度接近Ω但相机仍明显落后，整体重建目标仍未达到。若joint改善小且出现平台，先分析训练/验证位姿、组梯度及三组对照，再选择几何蒸馏、相对位姿监督或高分辨率信息补偿；本轮不同时加入这些因素。
- 最终目标是在匹配协议的重建质量下测出推理加速；不承诺6000步达到Ω/DA3，不把原生448→28 patch的16倍压缩写成16倍速度提升。

初始Ω、v8、joint及三个控制组的质量/推理测量使用已有 `measure_reconstruction.sh`，统一固定2/8帧窗口、BF16、输出depth/camera/全图points、硬件占用、warmup和同步计时。训练入口自动做质量验证，但不自动执行独立推理基准；完成模型后按[测量命令](ACCELERATION_BASELINE.md)执行，SOURCE_RUN_NAME替换为本次后缀。报告P50/P90、峰值显存、NPU小时；DI只反映训练吞吐。

## 输出与预算

四个run分别为 `dl3dv_joint_v9_accel_20261022_01`、`dl3dv_control_fastvit_s4_accel_20261022_01`、`dl3dv_control_dino_pool4_accel_20261022_01`、`dl3dv_control_dino_native_accel_20261022_01`。

每个run双写 `OUTPUT_URL/fvtr_omega/<RUN_NAME>` 和个人 `fvtr_omega/runs/<RUN_NAME>`；保存metrics、TensorBoard、dashboard、逐窗口评估、场景预览、checkpoint和rank/launcher状态。准备和晋级阶段继续每节点每卡计算保活，训练前释放。

每组3×8卡6000步为144000个新窗口，四组共576000个窗口；这些不是互不重复的场景或帧。完整四组耗时不能用FastViT早期step耗时外推，尤其原生DINO的16帧和全部大断点发布应以本轮实测估算。磁盘预算随四组累计，每组启动继续执行资源检查；当前本地检查不能保证910B/HCCL/OBS不会出现环境故障。

现有资源估算要求rank0节点在各组启动时保有约130GiB（FastViT）/154GiB（DINO）可用空间，其他节点至少60GiB；配置的60GiB只是最低值。8卡、4worker、2次预取和16帧上限对应 `/dev/shm` 约需3.49GiB。上述是启动预算，不是实际峰值显存；DINO原密度的16帧NPU峰值仍由pilot实测。四组保留的历史断点会累计占盘。
