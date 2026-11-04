# NPU 配额中的纯 CPU 作业

用户确认平台会终止持续两小时利用率低于2%的作业。所有分配了NPU的长时间CPU工作（审计、补齐、索引、权重导出、输入准备及等待其他节点）默认接入本入口；真正的CPU资源池和本机开发不适用。

## 当前实现

`scripts/hold_npu_memory.py` 每张可见逻辑NPU启动一个独立Python进程。每卡保留256MiB缓冲区，另分配三张4096×4096 FP16矩阵（合计96MiB），反复执行矩阵乘法并同步。框架/context还有额外显存开销，256MiB不是总显存上限。

默认 `HOLD_NPU_ACTIVE_SECONDS=2`、`HOLD_NPU_PERIOD_SECONDS=2`，没有计划中的休眠间隔。每个周期记录已同步完成的迭代数；所有卡均成功执行后才发布ready。保活不依赖MoXing线程或数据处理速度。主监控每30秒输出一行摘要，例如 `NPU keepalive: active=8/8, heartbeat_age_max=0.3s, mode=gemm`。完整各卡心跳保存在 `keepalive/status.json`，完整设备表每30秒更新至 `keepalive/npu-smi.txt`，随CPU阶段日志双写；正常时不再把整表或workers长JSON打印到控制台，查询失败仍输出错误详情。心跳检查和保活计算频率不变。不能把计算周期比例直接等同于设备实际利用率；真实利用率是否稳定超过2%，以本次910B监控为准，本机模拟测试不能证明。

`scripts/run_cpu_job.py` 监督CPU命令与保活进程：启动超时、任意卡退出或心跳超过120秒未更新时停止CPU任务，返回非零。CPU任务结束、信号中断或父进程退出时，由 `io/keepalive_release.py` 执行有界回收。正常释放不发送进程组TERM：外层写holder的 `stop.request.json`，holder为每张卡写独立停止请求；worker停止计算、释放张量并正常退出。

所有worker共享120秒协作退出预算，超时后才TERM等待10秒、KILL等待5秒；外层给holder180秒，覆盖设备回收和 `npu-smi` 查询余量。正常路径必须同时取得所有进程退出码0和对应PID的 `status.json: released`；仅有状态文件或强杀后资源消失都不能放行模型。失败清理仍尝试全部子进程，进程恰好退出的竞态不得跳过其他卡。CPU任务原始异常/非零码保留，额外清理失败单独记录；CPU任务成功而释放失败则整体失败。

`keepalive/release.json`逐卡记录PID、退出码、强制清理动作、最后状态和错误；`keepalive/holder_release.json`记录外层回收。日志随既有双写发布。该协议覆盖全部调用统一CPU入口的准备、门槛和完成检查，不改变模型、采样或训练恢复契约。真实CANN进程退出仍须在910B验证。

该计算不计入训练DI、损失或模型速度测试。模型训练/评估开始前必须停止并等待保活退出，不得与真实NPU模型任务并行占用。

## 2026-10-28：完成验收之后的释放失败

`upsampling_20261027_01` 的LR多帧、HR单帧已完成6000步并通过24rank产物验收。用户随后补充worker-1在 `Run completed on all nodes` 后出现 `NPU workers did not release cleanly`，平台作业已停止；其他节点的HR2只有准备日志。这说明完成检查的CPU子命令成功，但其保活收尾失败，不是HR1权重未保存，也不是HR2训练完成。

旧实现外层向整个进程组TERM、内层再次TERM，且内外仅15/20秒预算，存在重复通知及外层抢先强杀的风险；旧日志没有逐卡退出码，不能确定本次到底是超时、信号竞态还是运行时退出异常。本次修复改为上述协作协议并增加诊断，保留失败时禁止模型启动的约束。

完成检查的跨节点exchange发生在各节点保活释放前，因此某节点释放失败时其他节点可能已开始下一组准备；`complete.json`证明模型结果验收，不证明整个suite包装器正常收尾。修复后仅补HR2，三节点更新同一main版本并使用同一新ID：

```bash
SUITE_ID=upsampling_20261028_hr2_01 \
SUITE_START_ARM=hr2 SUITE_START_STAGE=pilot SUITE_RESUME=0 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_upsampling_suite.sh
```

新run复用已审计输入和固定v8初始化，不重复前三组，不删除旧目录。当前没有可验证HR2断点，所以不设置resume；如果之后发现真实有效断点，应另行核对其阶段和契约。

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
