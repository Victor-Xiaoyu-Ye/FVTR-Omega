# 集群 protocol：低分辨率/SP=1

本项目参考 VggAE_Diffusion 的 ModelArts 工作方式，保留输入输出、恢复和分布式约定；不继承视频生成实验目标或其旧运行参数。

## 本地与持久路径

- Repo：建议 `/cache/yexiaoyu/FVTR-Omega`。
- 依赖：`/cache/yexiaoyu/fvtr_omega/dependencies/v1`。
- 临时运行目录：`/cache/yexiaoyu/fvtr_omega/runs/$RUN_NAME`。
- 个人 OBS 依赖：`.../y50046448/fvtr_omega/dependencies/v1/`。
- 持久结果：`.../y50046448/fvtr_omega/runs/$RUN_NAME/`。
- 平台结果：`$OUTPUT_URL/fvtr_omega/$RUN_NAME/`。

`/cache` 随任务释放，不能作为唯一副本。依赖根目录只有权重、manifest、来源和校验清单，不放原始训练数据。用户上传本地依赖包后，启动器逐文件校验并拉取到各节点本地；不需要集群访问 Hugging Face。

## 启动阶梯

1. 在目标镜像检查匹配的 torch、torch_npu、torchvision、CANN、MoXing。安装脚本将已安装的三个核心 Python 包版本写入临时 pip constraints，依赖冲突时失败，避免替换平台配套版本。
2. 单卡预训练接口 smoke：`python scripts/smoke_model.py --deps "$FVTR_DEPS" --device npu --bf16 --output smoke.json`。
3. 单卡真实在线数据：`NPROC_PER_NODE=1 STOP_AFTER=2` 启动 baseline，检查 loss、梯度、预览与两处输出。
4. 使用同一 RUN_NAME、`RESUME=1` 完成恢复验证。不要修改数据指纹、world size、分辨率、优化器或训练计划。
5. 使用新 RUN_NAME、`NPROC_PER_NODE=8` 验证 DDP；每个 rank 仍有完整场景，reference 是本样本第一个输入视图。
6. 确认以上步骤后再正式训练、扩大 manifest、增加帧数。SP 和高分辨率是之后的独立改动。

研究分支已提供这些独立模块，但所有默认开关关闭。未来用单独 CONFIG、RUN_NAME 和 `--set` 明确启用，见 [RESEARCH_BRANCH.md](RESEARCH_BRANCH.md)。旧依赖包中的代码 ZIP 固定为主分支 `23f2855`；不要误以为切换本地分支会更新已上传的代码。研究试验需另取对应分支 commit 的代码，权重与 manifest 可复用原依赖包。

`NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT` 可显式配置；默认读取 ModelArts `VC_WORKER_NUM/VC_TASK_INDEX/VC_WORKER_HOSTS`。不能把 torchrun world size 当 SP size，也不能默认每个 node 都是 rank 0。

## 写入与读取

模型状态先写本地临时文件，然后原子 rename。远端 checkpoint 名称不可变、带 step 与唯一 ID；latest/best/final JSON 指针最后发布。两处目标各自记录增量复制进度；一处失败仍尝试另一处，周期重试，最终失败退出码非零。

上传从同文件系统的稳定快照读取；不可变 checkpoint 优先使用硬链接。网络复制不持有训练日志/保存锁，已同步的文件按目标独立跳过。

恢复按当前输出→个人镜像尝试完整 pointer+checkpoint 对，核验 SHA256、step 和不可变训练契约。两处失败时拒绝从零启动。`DEPS_MIRROR_URL` 为依赖包提供可选备用路径；数据的 RGB/camera 根和 depth/mask 根是不同模态，不是副本。

checkpoint 含全模型、optimizer、scheduler、每 rank RNG、已消费微批次和指标历史；BF16 无 GradScaler，当前无 EMA。resume 恢复历史后继续记账，旧本地日志另存，避免把超出恢复 step 的记录混入当前曲线。

每 rank 状态/预览放独立目录；节点 launcher 日志和 NPU 日志独立发布，避免 rank 间覆盖。验证样本按全局 rank 分配；当前验证量为每 rank 两个固定样本。

显式启用 SP 后验证改为每组独立样本，每 rank 仅写自己的分片预览；`scene_placement.json` 记录分组、reference owner 与局部索引。两个 SP4 组的 reference 分别在全局 rank0/4；物理 NPU 设备由 LOCAL_RANK 与设备可见性映射决定。模型各 rank 初始同步，SP 反向后再平均参数梯度；不同时挂载 DDP reducer。任一 rank 的数据读取失败会在进入 attention 前传递给所有 rank，整个微批失败，不替换样本。

## 指标解释

`global_images_per_second` 是训练更新期间的全局图像吞吐，包括在线数据等待与前向/反向/优化器，不包含验证和 checkpoint 保存。它不是推理 FPS，也不是端侧延迟。另记录 data_seconds、OBS bytes、梯度、学习率、显存、验证耗时；最近一次本地完整断点保存/校验/同步耗时在 `checkpoint_timing.json`。`dashboard.html` 可与 samples 文件夹一起下载查看；TensorBoard 指向 `tb/`。

深度 AbsRel/δ1 对清理后的 DL3DV 伪深度计算，使用与相机平移一致的场景尺度；当前指标不能代替独立扫描真值上的重建评价。微调验证集也不能作为 zero-shot 结果。

## 当前边界

本机只具备 CPU 和 OBS SDK。CPU 单元/数值/恢复检查与本机 OBS 实读有证据；910B 算子兼容、HCCL、MoXing、吞吐和多节点故障处理须在集群实测。没有自动提交任何集群训练任务。
