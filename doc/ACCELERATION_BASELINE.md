# 重建加速：联合适应、归因对照与推理比较

更新：2026-10-19。当前主线在main；旧HR/Scene Token/FVTR/SP/cache原型继续独立且关闭。本阶段只用已跑通的旧DL3DV **5718 train / 648 val**，不增加数据或reader。目标是在重建精度不输或优于Ω/DA3等强模型的条件下，通过FastViT、16倍或更多patch压缩和后续场景切分取得实测推理加速。当前实现与结果尚未证明达到这一目标。

## 执行顺序

1. **联合适应**：v8 best5750热启动v9，训练encoder/adapter/完整Ω/camera/depth，先回答现有压缩模型的质量能否恢复。按64→1000→6000分别检查，不自动晋级。
2. **归因对照**：三个fresh-base模型从共同预训练基座出发，固定数据、样本流、损失和调度，区分压缩路径的影响与跨encoder适应的影响。
3. **精度与推理成本**：对原Ω、v8/v9和控制组使用相同固定窗口及计时协议。先得到质量—时延曲线，再讨论HR、Scene Token、FVTR与SP分别解决哪个瓶颈。

v9继承v8训练历史，不能与fresh-base控制直接作单因素因果比较；两条实验线分别报告。三臂不是完整2×2设计，也不宣称能完全分离全部因素。

| 控制臂 | Encoder实际输出patch/view | Ω输入patch/view | 目的 |
|---|---:|---:|---|
| `dino_native` | 448 | 448 | 同数据联合微调的原生密度Ω |
| `dino_pool4` | 448 | 28 | 相同DINO表示，输出后4×4平均池化的压缩控制 |
| `fastvit_s4` | 28 | 28 | 同后端网格预算下的官方FastViT迁移 |

输入统一256×448。DINO池化臂仍执行完整448-token encoder，池化改变后端序列、RoPE空间网格和Dense Head输入密度，**不是只删attention计算**。FastViT与DINO比较还包括预训练来源、特征表示和adapter差异。各臂保留17个camera/register prefix；448→28是patch减少16倍，总序列465→45约10.33倍，均不是速度倍率。

三臂均无`initialization`，sample_offset=0、seed=3407、同2/4/8/16帧调度、每rank一场景、6000步/300warmup、相同几何损失。共享模块LR相同；DINO四组共1,143,810,073 trainable参数，FastViT五组共963,735,481。相同更新/窗口预算不等于相同训练耗时，需同时报告图像数及NPU小时。confidence无监督，保持冻结。

## 首个作业：v9联合微调

所有实际分配节点使用相同commit和命令；在空闲checkout更新代码，不对运行中的checkout执行pull。平台继续提供OUTPUT_URL及节点发现变量。

```bash
git -C /cache/yexiaoyu/FVTR-Omega fetch origin
git -C /cache/yexiaoyu/FVTR-Omega switch main
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

RUN_NAME=dl3dv_joint_v9_20261019 \
CAMPAIGN_ID=dl3dv_joint_v9_20261019_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_joint_v9.sh
```

真实脚本名是`train_joint_v9.sh`。默认64步后保存、双写、验收并退出。检查后用相同RUN_NAME/CAMPAIGN_ID加`START_STAGE=soak`到1000步；再检查后用`START_STAGE=train`到6000步。pilot中断时用`START_STAGE=pilot RESUME=1`，缺断点就报错，不静默重置。具体资源、恢复与门槛见[实验v9](EXPERIMENT_V9.md)。节点数可为其他实际分配值；精确resume固定world size，改变拓扑须新run。

## 后续归因控制

每次选择一个CONTROL，独立RUN_NAME/CAMPAIGN_ID；不要自动串跑三条6000步任务。先获得v9检查结果，再按资源启动对照。

```bash
CONTROL=dino_native \
RUN_NAME=dl3dv_control_dino_native_v1 \
CAMPAIGN_ID=control_dino_native_20261019_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_token_control.sh
```

另两臂替换为`dino_pool4`或`fastvit_s4`，并同步替换RUN_NAME/CAMPAIGN_ID。RUN_NAME必须以`dl3dv_control_<CONTROL>_`开头。同样默认64步，后续显式soak/train；native DINO尤其需要16帧反向和Adam状态分配的真实显存检查，不能按FastViT显存外推或静默降帧。

控制组复用v9输入bundle的manifest及固定2/8帧窗口，bundle附带的v8 stage文件不被加载。共享输入前缀首次构建不并发运行多个独立准备作业；ready发布完成后可复用。数据持续在线读取，两份官方预训练权重使用已有v1本地依赖，不额外下载DINO或LLM。

## 同口径质量与推理速度

使用`measure_reconstruction.sh`，所有模型保持相同实际分配拓扑。以下以3×8为例；各rank是独立SP1推理副本，记录每卡时延，不能把24卡吞吐当作单场景加速。

```bash
MEASURE_MODEL=omega RUN_NAME=measure_omega_v1 \
MEASURE_WARMUP=20 MEASURE_ITERATIONS=100 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/measure_reconstruction.sh

# 在v9对应阶段完成后测量；latest用于阶段末，final用于完整结束。
MEASURE_MODEL=v9 SOURCE_RUN_NAME=dl3dv_joint_v9_20261019 SOURCE_POINTER=latest \
RUN_NAME=measure_v9_latest_v1 \
MEASURE_WARMUP=20 MEASURE_ITERATIONS=100 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/measure_reconstruction.sh
```

`MEASURE_MODEL`还支持`v8`及三种CONTROL。已训练控制组必须指定其SOURCE_RUN_NAME；DINO不指定source只测预训练起点，不能误标为联合微调结果。可用`SOURCE_SHA256`进一步固定预期内容，`MEASURE_SOURCE_MIRROR_ROOT`提供同SHA第二读取源。checkpoint只严格加载model，核对配置/基座/step/contract，不恢复optimizer用于推理。

测量规则：

- 质量用原固定2帧2592窗口及8帧1296窗口；相同监督mask、尺度与loss/指标，不用模型各自confidence筛样本。深度AbsRel/δ1、相对旋转及共同坐标point L1共同报告；point L1不是表面F-score或米制误差。
- 每协议默认选3个固定窗口计时，`MEASURE_WINDOWS`可调；完整质量默认开启。`MEASURE_TIMING_ONLY=1`只测时间，不能形成完整质量比较。
- 只将RGB预先驻设备，GT保留CPU，FP32权重配合相同BF16 autocast；计时包含encoder、Ω、head、相机解码及默认**全图共同坐标point生成**。没有GT mask裁点。`MEASURE_OUTPUT_TASKS=depth_camera`是另一输出任务，不能混入默认完整重建表。
- 前后设备同步，分别记录首次前向和预热后的原始样本、P50/P90、每卡图像吞吐及峰值显存。脚本默认10次warmup/50次测量，上例显式20/100；首次前向不是进程启动耗时，warmup稳定性还要看真实设备结果。
- OBS读取、解码/resize、H2D、checkpoint加载、指标与发布均不计入该时延。该结果是**驻设备输入到几何输出**的推理时间，不是含数据传输的服务时延。准备保活在模型运行前释放，计时期间无后台发布争抢。
- 原始encoder patch、后端patch、prefix和总token分别报告；DI仍是训练指标，DINO池化DI按原始448计算，跨encoder的DI数字不能作推理速度排名。
- 速度属于当前PyTorch执行图；尚未加入FastViT部署融合/export优化，不当作最终端侧部署成绩。wrapper默认每节点8卡独立SP1副本，所有模型须使用相同实际占用拓扑。

结果双写`OUTPUT_URL/fvtr_omega/<RUN_NAME>`与个人OBS `fvtr_omega/runs/<RUN_NAME>`：`measurement.json`汇总质量、权重身份、环境和全rank计时；`timing.json`保存本rank明细；`evaluations/`与预览保存逐窗口证据。每次测量使用新的RUN_NAME，失败结果不当作完成报告。

将各次rank0的`measurement.json`保存到同一可读位置后比较：

```bash
python /cache/yexiaoyu/FVTR-Omega/scripts/compare_reconstruction.py \
  --input omega=/cache/yexiaoyu/fvtr_omega/runs/measure_omega_v1/measurement.json \
  --input v9=/cache/yexiaoyu/fvtr_omega/runs/measure_v9_latest_v1/measurement.json \
  --baseline omega --output /cache/yexiaoyu/fvtr_omega/comparisons/omega_v9_v1
```

输出`comparison.json`及`report.html`，协议/硬件/窗口/精度/输出任务不一致会拒绝比较。不能将不同best/final断点的质量与时延拼在同一模型行。DA3是后续强参照，当前尚未接入本测量入口，不引用他人不同设备数值作为本机速度。

## 本轮完成后的讨论

先读三组结果：DINO池化已掉精度，说明压缩/网格路径需要关注；同28-token下FastViT进一步落后，说明跨encoder适应仍有缺口；质量恢复而速度不足，则根据实测成本决定后端、解码或通信工作。三者是排查方向，不是预先确定因果。

HR用于检验更高输入分辨率下的质量—时延收益；Scene Token/FVTR用于探索低成本跨帧交互；SP用于将同一场景分配到多卡。这些原型先不启用，也不预先固定新的“创新模块”。先依据本轮比较讨论已有idea按什么顺序加入、分别解决什么问题。当前本地CPU检查不证明910B/HCCL性能、收敛或SOTA；本机未提交这轮训练/测量任务。
