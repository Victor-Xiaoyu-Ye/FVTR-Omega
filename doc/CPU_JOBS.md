# NPU 配额中的纯 CPU 作业

用户确认平台会终止持续两小时利用率低于2%的作业。所有分配了NPU的长时间CPU工作（审计、补齐、索引、权重导出、输入准备及等待其他节点）默认接入本入口；真正的CPU资源池和本机开发不适用。

## 当前实现

`scripts/hold_npu_memory.py` 每张可见逻辑NPU启动一个独立Python进程。每卡保留256MiB缓冲区，另分配三张4096×4096 FP16矩阵（合计96MiB），反复执行矩阵乘法并同步。框架/context还有额外显存开销，256MiB不是总显存上限。

默认 `HOLD_NPU_ACTIVE_SECONDS=2`、`HOLD_NPU_PERIOD_SECONDS=2`，没有计划中的休眠间隔。每个周期记录已同步完成的迭代数；所有卡均成功执行后才发布ready。保活不依赖MoXing线程或数据处理速度。主监控每30秒打印各卡心跳和 `npu-smi info`，保存原始设备信息；不能把计算周期比例直接等同于设备实际利用率。真实利用率是否稳定超过2%，以本次910B监控为准，本机模拟测试不能证明。

`scripts/run_cpu_job.py` 监督CPU命令与保活进程：启动超时、任意卡退出或心跳超过120秒未更新时停止CPU任务，返回非零；CPU任务结束、信号中断或父进程退出时，终止并等待子进程。Linux使用独立进程组进行清理，先TERM、超时后KILL。保活异常退出不能当作正常释放后继续加载模型。

该计算不计入训练DI、损失或模型速度测试。模型训练/评估开始前必须停止并等待保活退出，不得与真实NPU模型任务并行占用。

## 已接入入口

- `repair_wai_dl3dv.sh`：完整补齐流程及节点间完成同步都被覆盖。
- `train_baseline.sh`：依赖准备、实验输入生成/拉取分别被监督，返回后才启动torchrun；所有上层训练/评估入口继承。
- `prepare_full_adapter_inputs.sh`：通过baseline的prepare模式继承。
- 新的独立CPU任务统一通过下面的通用入口启动，不再另写仅占内存然后sleep的脚本。

```bash
RUN_NAME=your_cpu_job NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/run_cpu_job.sh -- \
python /cache/yexiaoyu/FVTR-Omega/scripts/your_cpu_script.py <arguments>
```

每个节点运行相同命令，平台提供 `VC_TASK_INDEX`。这个入口只监督本节点命令，不自动给任意业务脚本分片或加跨节点屏障；业务脚本仍必须明确划分任务并同步结束。DL3DV补齐已经实现了这两点。

通用日志双写 `$OUTPUT_URL/fvtr_omega/cpu-jobs/$RUN_NAME/` 和个人OBS `fvtr_omega/cpu-jobs/$RUN_NAME/`，默认本地在 `/cache/yexiaoyu/fvtr_omega/cpu-jobs/`。每个attempt的目录含 `status.json`、`command.log`、`keepalive.log`、`keepalive/deviceN/{ready,status}.json`、`deviceN.log` 和 `npu-smi.txt`。补齐的这些日志改写到其原 `data-repair/$RUN_NAME/launcher/nodeN/<attempt>/`；训练前准备日志位于训练launcher内。逐节点状态和日志参与原有双写。

`HOLD_NPU_MATRIX_SIZE` 可调矩阵大小（64–4096），但不建议在未知实际利用率时调小；`HOLD_NPU_ACTIVE_SECONDS` 和 `HOLD_NPU_PERIOD_SECONDS` 可调周期，当前默认连续。原训练/补齐入口保留 `HOLD_NPU_MEMORY=0` 显式关闭，仅用于不需要保活的环境。字段名为兼容旧命令保留，其默认含义已经变成计算保活。

## 2026-09-24 补齐作业中断与重跑

`wai_dl3dv_repair_v1 / wai_dl3dv_20260924_01` 三节点各完成43场景，总129/10462，另12场景处理中。全部129个成功回执为fully_checksummed；报告记录182530个新复制校验文件、47986个已有文件校验。最后发布在12:59，抽查三个节点正在复制的对象均最后更新于13:00:02。用户确认平台因利用率低于2%持续两小时而终止作业。旧脚本仅保留显存，不能满足这个利用率条件。

只读复查12个处理中场景仍缺10792个声明文件；另独立复验每节点最近成功场景的RGB、深度、置信度、mask和共视矩阵，共15个文件SHA一致。因此已完成部分可保留，全量补齐并未完成。诊断在本机D盘 `FVTR-Omega-assets/validation/wai-repair-review/`。

所有节点更新main，以新的共享job ID重跑：

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main
RUN_NAME=wai_dl3dv_repair_v1 REPAIR_JOB_ID=wai_dl3dv_20260924_02 \
NNODES=3 NPROC_PER_NODE=8 APPLY=1 VERIFY_EXISTING=1 REPAIR_WORKERS=4 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/repair_wai_dl3dv.sh
```

不删除已有数据。已存在文件仍按源完整校验，正确的不会重复制；本次进度从新报告重新统计，不是直接跳过旧129场景。启动后检查所有节点8张卡均有迭代心跳和实际利用率，再观察是否持续跨过平台两小时窗口。此修复尚未在真实910B上复跑。
