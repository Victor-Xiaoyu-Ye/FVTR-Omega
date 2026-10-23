# 重建加速：联合适应、归因对照与推理比较

2026-10-23更新：用户已指定下一轮为两条同结构的可学习恢复/分辨率实验，
见 [v10协议](EXPERIMENT_UPSAMPLING_V10.md)。本文保留v9及三个归因控制的独立协议；
其旧run必须使用兼容科学源码，不在新架构提交上强行精确resume。

更新：2026-10-19。当前主线在main；旧HR/Scene Token/FVTR/SP/cache原型继续独立且关闭。本阶段只用已跑通的旧DL3DV **5718 train / 648 val**，不增加数据或reader。目标是在重建精度不输或优于Ω/DA3等强模型的条件下，通过FastViT、16倍或更多patch压缩和后续场景切分取得实测推理加速。当前实现与结果尚未证明达到这一目标。

2026-10-22新一轮的固定条件、四组顺序、启动单及效果判断见[本轮实验安排](EXPERIMENT_ACCEL_20261022.md)：使用 `accel_20261022_01` 从v8 best重新开始，不覆盖旧作业，也不依赖旧v9未确认的64步断点。

## 执行顺序

1. **联合适应**：v8 best5750热启动v9，训练encoder/adapter/完整Ω/camera/depth，先回答现有压缩模型的质量能否恢复。按64→1000→6000分别检查；用户已授权检查通过后自动继续。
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

## 一次启动：联合微调与三组对照

所有节点更新同一main提交后执行同一条命令，平台继续提供OUTPUT_URL及节点发现变量：

```bash
SUITE_ID=accel_20261019_01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_acceleration_suite.sh
```

顺序为`joint → fastvit_s4 → dino_pool4 → dino_native`，每组独立6000步，全部使用3×8卡。v9输出`dl3dv_joint_v9_<SUITE_ID>`；控制组输出`dl3dv_control_<CONTROL>_<SUITE_ID>`。每组先64步检查，自动完整恢复到1000步再检查，通过后自动恢复至6000步。64/1000时训练进程仍正常退出和重启以验证恢复，但平台作业不因等待人工操作而结束。任何训练或检查失败都停止后续组，不自动改LR、帧数或精度。

切换模型前核对两份输出的latest/final、实际总步数、全部rank的complete状态和发布回执，以及所有节点launcher成功退出，节点交换确认后才启动下一组。仅存在final.json不算完成，因为pilot也会写此别名。CPU准备、检查及节点等待仍用每卡计算保活，模型运行前释放。

初始化只依赖已有两份基座：FastViT使用`fastvithd_apple.safetensors`，DINO原生/池化两组都直接使用`vggt_omega_1b_416_reproduce.pt`内的encoder与后端。默认缓存`/cache/yexiaoyu/fvtr_omega/dependencies/v1/checkpoints/`；每节点检查SHA，缺失时从已有个人OBS `fvtr_omega/dependencies/v1/`补齐，无新增HF下载。v9额外使用已发布v8 best5750的固定SHA，集群准备阶段自动下载/导出。三组**微调后的**checkpoint是本轮训练产物，目前没有预先训练好的对应权重。

首次必须用唯一SUITE_ID；不要用新ID冒充续训。中断后修复原因，所有节点使用相同原ID、实际失败模型和阶段，例如：

```bash
SUITE_ID=accel_20261019_01 SUITE_START_MODEL=dino_pool4 \
SUITE_START_STAGE=soak NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_acceleration_suite.sh
```

`SUITE_START_STAGE=pilot SUITE_RESUME=1`恢复未完成的64步阶段；`soak`恢复至1000；`train`须已有1000检查后继续；已训练结束且只需重验发布时用`verify`。这些参数只影响首个选中模型，后面的模型仍从各自基座fresh启动。只运行三组控制可设`SUITE_START_MODEL=fastvit_s4`。不自动推断恢复点，也不静默覆盖旧run。

四组各自保留本地断点及两份远端输出，磁盘需求会累计；每组资源预检仍执行，不能把单组空间预算当全套预算。原生DINO最坏16帧反向峰值以真实pilot为准。训练内2帧/8帧验证自动运行；下文独立推理计时与离线对比入口仍需另外启动，不用训练DI代替推理性能。

若退出时出现`Publisher.close → Publication failed`，先读失败rank的`rank_status.json`和`publication_status.json`及此前完整异常。非rank0只发布worker产物，这个堆栈不能单独证明checkpoint损坏或训练已完成。新代码打印具体文件/目标/操作，并对最终I/O发布做有界重试；持续失败仍阻止晋级。保留原SUITE_ID和run，按已验证checkpoint步数选择恢复阶段；64步或之前选pilot+SUITE_RESUME=1，64–1000步选soak，通过1000检查后选train，不用RESUME=0覆盖已有run。纯I/O修复须所有节点统一更新后恢复，科学契约保持不变。

若只能查看平台作业日志，可以单独运行只读诊断入口，集群直接读取旧作业输出并将回执/错误上下文打印到控制台：

```bash
SOURCE_OUTPUT_ROOT=obs://yw-ads-model-training-gy1/model-dev/pixelgeek/video-gen-ar/2026/10/19/7e607430219341a18faf9d0f969c7f13/output/fvtr_omega \
SUITE_ID=accel_20261019_01 NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/diagnose_publication.sh
```

先更新到包含该入口的main。诊断先列出目录，再读取已列出的四组候选run、rank0/rank2状态、两份指针、发布回执与三个节点launcher日志；未列出的文件记录为`not_listed`，不逐一GET。若LIST本身失败，保留该错误并尝试直接读取，不能将其判定为文件缺失。仅在本地`/cache/yexiaoyu/fvtr_omega/diagnostics/`保存JSON，平台控制台记录诊断摘要。它不修改旧作业，不读取checkpoint载荷，不启动训练。日志读取有16MiB上限，超出时明确报告截断；打印窗口有限，无法替代未读取部分。元数据中的步数也不等于checkpoint已经重新做SHA验收。分配NPU的诊断仍经统一CPU监督器维持每卡计算，结束释放。

`publication_health.json`是Publisher的本地进程健康文件，不上传OBS；旧诊断对它发起的远端读取会产生无效404，现已移除。`rank_status.json`和`publication_status.json`属于发布产物：对其OBS路径的404只表示该对象当时未找到，不能推断集群本地目录、训练数据或checkpoint缺失。定位发布失败需读取实际回执的`errors`或launcher中的底层异常。

## 只运行v9或人工分阶段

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

独立入口每次选择一个CONTROL，使用独立RUN_NAME/CAMPAIGN_ID。默认保留人工分阶段模式；若需该组自动检查并续至6000步，增加`AUTO_CONTINUE=1`。上面的suite入口会自动依次运行三组，不需要分别提交三个作业。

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
