# v16：四帧测速完成，八帧 pilot 完成，续训进入输入复核

2026-11-09。本地导出来自中转站，复核脚本及数值在 assets 的
validation/quality-v16-pilot8-review-20261109/。未访问实时 OBS、未启动集群训练。

## 大量 404 的来源和停止位置

用户日志请求的是 scannetpp_quality_v16_8v/snapshots/490e34b7…/manifests/records/7c31bccde5.json：
这是生成的场景元数据快照，不是源 RGB/EXR。单独一个404只能说明该次请求时该key不可读。

当前准备链路有确定的冗余行为：shared.publish_snapshot(reuse_existing=True)原先对每个目标文件
先checksum，失败后才copy。首次发布时这些目标尚未上传，Storage.checksum仍按默认3次重试，
MoXing每次都会打印getObjectMetadata/404；随后正常上传并完整SHA读回。不能把这些预上传探测
自动当作数据损坏，也不能泛化为所有404均可忽略：ready之后的实际缺失/校验错误仍须处理。

这次已存在连续1–64步训练、八项完整48窗口验证及rank0同步成功回执。用户补充平台日志进一步明确：

1. Longrun gate passed on all nodes: step=64, world=24。
2. Existing soak gate verified; resuming the exact longrun contract。
3. 再次启动原路径train_baseline.sh，源码8bf9350。
4. 进入prepare_multiframe_inputs.py，复核旧四帧recipe v2及八帧recipe v3；
   最后给出的记录是All local dependencies SHA256 verified。

因此64步训练进程是正常pilot收尾，suite已经尝试自动接到2000步；现有日志没有实际退出栈或平台退出原因。
不能把停止归因于此前的404、显存或质量门槛，也不能声称2000步已经完成。
重复准备会重新读取双份完整元数据快照的SHA，并非重新审计全量源图像；这一段有显著IO耗时。

## 本次工程修正

- 发布前按snapshot做一次LIST，只对已有候选执行复用校验；缺失文件先上传，之后完整SHA校验。
- 完整副本不重传，损坏/缺失副本补写；LIST权限/网络错误仍作为失败，不将其解释成空目录。
- 两个目标独立尝试，ready仍在载荷全部通过后发布；不关闭root ERROR或训练读错误。
- 发布及双份复核每50对象输出完成数和耗时，发布还显示reused/copied。
- 模型、loss、数据内容/recipe/窗口、训练科学源码和恢复契约不变；不更改既有实验编号。

本地回归覆盖新快照无预上传GET、部分副本补齐、损坏修复、LIST失败、失败目标不发布ready、
另一目标仍被尝试，以及真实四/八帧三节点准备和源审计复用。CPU测试不是MoXing/910B实测。

## 四帧模型的独立推理测量

measure_quality_v16_joint4_quality_20261107_01已完成；24个rank的run/timing/complete/synced记录、
三个节点的完成门槛，以及每rank三个固定窗口×1/2/4v核对通过。模型是joint4 final1800，
SHA d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df。

| 视图数 | P50 ms | P90 ms | 最大allocated GiB |
|---|---:|---:|---:|
| 1 | 189.916 | 193.301 | 4.702 |
| 2 | 207.320 | 207.922 | 5.799 |
| 4 | 312.789 | 313.142 | 7.995 |

每协议72个rank-window；20次warmup、100次记录，共21600次计时forward。
表中P50/P90为72个分位数的中位数，非合并样本的分位数。Ascend910B1，SP=1独立副本，
resident RGB到depth/camera/全分辨率FP32点，不包含读盘/H2D/保存，不能乘24当单场景加速。
历史v14四帧303.153ms提供参考，但不同分配的历史时延不构成严格模块耗时消融。

## 八帧64步的早期结果

数据已进入八帧真实训练，SP=1，原生内容1168×1752、pad1216×1792。
全部64条训练记录连续有限；每个协议step0/64各48窗口、12场景，窗口身份及重算整体/边缘均值一致。
初始旧4v指标精确承接joint4 final；8v主窗口与旧4v锚点不是同一套，不能横比均值归因加帧。

| 同一固定协议 | AbsRel step0 | AbsRel step64 | 边缘step0 | 边缘step64 |
|---|---:|---:|---:|---:|
| 新8v主验证 | .058317 | .059360 | .164206 | .164596 |
| 保留旧4v锚点 | .065314 | .066517 | .154495 | .155141 |
| 保留旧2v锚点 | .075078 | .076863 | .157554 | .158641 |
| 保留旧1v锚点 | .094305 | .096640 | .163016 | .163838 |

新8v相对旋转 .526826°→.516316°略改善，深度及边缘暂时略退；64步仅完成50步LR warmup后不久，
不足以判断2000步效果或收敛。继续原预算，保留旧锚点以观察遗忘，不把工程门槛通过称为质量增益。

训练记录最大allocated **35.142 GiB**、reserved **63.851%**，低于85%保护。
step50–64中位step5.145秒、DI827.24 encoder-patch tokens/s/NPU。
这些是训练指标；八帧推理时延仍待训练后独立测量。
局部目录没有joint8的launcher/worker原件和checkpoint载荷，不能据此重验全部worker或远端模型字节。
全rank64步gate通过来自用户补充的平台日志。

## 已停止作业的接续

用户确认本次停在64步，且补充日志已有全节点64步gate通过。保留campaign，从train阶段精确resume：

~~~bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only

CAMPAIGN_ID=quality_20261106_01 \
START_PHASE=joint8 START_STAGE=train RESUME=1 \
INPUT_ATTEMPT_SUFFIX=02 \
MEASURE_ATTEMPT_ID=quality_20261107_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_quality_v16.sh
~~~

所有节点执行相同命令。只在原作业结束后更新代码，不在活动作业源码上pull。
02仅区分新一轮准备状态，复用同一数据快照和训练断点。不要RESUME=0或改CAMPAIGN_ID。
保留MEASURE_ATTEMPT_ID=quality_20261107_01，使最终课程报告找到已成功的joint4测速，
joint8则在该ID下生成自己的新测量目录。
latest/final的step64 SHA为f4090933a9c80c726f7a71908f65dea690a6857426e7b1baf125c129ba251822，
启动时继续由原有双读/校验与科学源码契约检查真实载荷，不绕过恢复检查。

若再次结束，应保留joint8的launcher/node0、node1、node2目录及平台终止原因。
最后一条“本地依赖SHA通过”不是整个输入准备完成；应看到双方快照verified及后续训练恢复。
