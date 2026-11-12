## 当前重启：startup-v2

11月12日最新压缩日志中，八个节点约124分钟未进入训练，关键准备文件
SHA对应db16551之前的实现。最后保活与npu-smi显示64卡仍有79–89% AICore
使用率；导出没有平台终止原因，不能据此认定是保活未运行。
可以确认的代码问题是：固定锚点重复构造、reader再次组合搜索、CPU任务收尾
发布缺少时间边界，以及进入torchrun前缺少逐节点准备就绪汇合。

本轮仍从 `/cache/yexiaoyu/FVTR-Omega` 拉取main，使用原入口；使用下面的新
campaign，因为reader实现指纹变更。旧run、输入快照、几何缓存、父权重均保留。
不重跑已经通过的state_04设备检查，不改变16帧/分辨率/损失/优化器。

启动顺序：八节点源码一致 → 复用父权重及64卡容量证据 → 已封存输入直接
复用（没有完整ready才按8节点×4 CPU进程补齐缺项） → 各节点依赖与ckpt就绪
且配置一致 → 真实64步pilot → 自动续训4096步 → 完整质量与SP1/SP8独立测速。
训练reader直接消费固定窗口列表，不再每个worker重复beam search。

CPU阶段每30秒报告正在执行的命令；单命令上限5400秒，节点就绪等待900秒，
最终CPU日志发布上限300秒且保活覆盖至发布结束。限时只约束启动，不中断正常
训练预算。超时保留缓存与具体失败报告，不伪造就绪或自动跳过数据。

```bash
git -C /cache/yexiaoyu/FVTR-Omega pull --ff-only origin main

CAMPAIGN_ID=main16_20261112_startup_04 \
CAPACITY_ATTEMPT_ID=main16_20261112_startup_04 \
MAIN16_REUSE_RUN=scannetpp_main16_v17_main16_20261110_01 \
MAIN16_REUSE_CAPACITY_ATTEMPT=main16_20261111_state_04 \
MAIN16_INPUT_RECOVERY=1 INPUT_ATTEMPT_SUFFIX=recovery_04 \
MAIN16_TARGET_STEPS=4096 INPUT_WORKERS=4 INPUT_WAIT_SECONDS=5400 \
RESUME=0 START_STAGE=pilot NNODES=8 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_main16_v17.sh
```

八节点必须看到相同revision以及 `[main16-startup-v2]`，不同节点由平台注入
不同NODE_RANK/VC_TASK_INDEX，不要统一手动设为0。首次source握手会发现旧checkout。
后续重启使用新attempt；不要删除缓存，不要改训练采样来掩盖准备失败。
预计训练时长只能参考原容量回执；本地验证不能证明本次OBS/910B已经通过。

本轮本地验证包含169项旧流程/恢复/reader/启动回归（另15项subtests）、
28项封存与原16帧准备、18项节点同步、reader禁止重规划及精确源码迁移专项。
真实导出的64份设备回执能够复用并生成4096步预算；运行时字段使用旧回执模拟，
不作为本机NPU实测。CPU进程和发布超时另有真实子进程测试。

以下保留此前恢复背景和证据；启动以本节为准。

# V17 八节点恢复：复用设备验收与已审计数据

2026-11-12。保持 `/cache/yexiaoyu/FVTR-Omega` 和
`scripts/cluster/train_main16_v17.sh` 入口。旧作业停止后再更新各节点代码。

## 准备阶段 CPU 重复计算修正（11月12日）

用户最新进程信息显示准备子进程运行约99分钟、CPU时间约93分钟，占用接近一个CPU核，
不是只剩保活进程。没有取得远端调用栈，不能据此断言具体卡在哪一行；代码核查发现：
4/8帧锚点会重建所有候选窗口，快照回读之后会再次执行逐记录语义校验，
16帧的全部场景窗口又在每个节点串行构造，原workers只作用于后续几何审计。

本次仅修改准备与编排，重启作业生效；不在正在运行的worker中热替换代码。

- 恢复入口直接读取已审阅、固定完整bundle SHA的4帧/8帧快照；保留全部载荷SHA及双副本验证，
  不再枚举窗口或重新读取原始像素。父manifest/bundle及协议必须匹配，缺固定ready时显式失败。
- 16帧完整窗口列表由各节点只计算自身`scenes[node_rank::nodes]`，节点内4个spawn CPU进程。
  调用原`windows_for_policy`，不改beam、顺序、固定验证锚点或几何阈值。
  每场景完成即双写`window-plan-cache/<plan_sha>/<scene_id>.json`；身份绑定父bundle、
  父manifest、record SHA、policy及规范化算法源码SHA。下次同身份可直接复用，节点数不进入缓存身份。
- 各节点交换自己负责的完整scene SHA集合，读取全量计划后才构造与原流程相同的recipe。
  完成回执与失败回执分开，失败读最新副本；超时只终止本模块创建的CPU子进程。
- 派生记录逐字节校验后，与已验证父记录+精确窗口列表比较；manifest顶层、描述符、排序也核对。
  几何chunk/隔离证据/固定锚点/覆盖率继续验证。发布与回读可以复用同进程语义结果，
  但每次仍重新核验全部本地payload SHA；不能仅凭ready或旧回执跳过文件完整性。
- 新日志显示锚点复用、各节点窗口计算/缓存数量、交换等待节点以及语义校验进度。
  旧v4几何chunks继续导入，仅处理尚未完成部分；旧模型、loss、训练reader和SP代码保持。

此优化针对准备阶段。训练reader自身检查没有改变，不能称为所有CPU计算都已移除。
本地正确性测试不提供集群启动分钟数保证，首次新窗口缓存仍需计算和OBS读写。
已通过的旧64rank SP/容量检查可以按原协议复用；真实64步pilot仍执行。

下方命令保留campaign和缓存，使用新的capacity/input attempt避免本次失败状态复用。
当前日志尚未开始训练，所以仍为`RESUME=0 START_STAGE=pilot`。

## 运行时版本采集修正（同日）

恢复启动在runtime/allocator比较阶段中断，尚未准备新输入或开始训练。
用户提供的当前环境包元数据为`2.7.1`、三个allocator变量均未设置；旧容量回执为`2.7.1+cpu`、
同样三个变量未设置。旧回执使用`torch.__version__`，原复用脚本却使用包元数据版本，混用口径会拒绝。
修复统一读取`str(torch.__version__)`，保留完整build后缀，真实版本/allocator差异仍拒绝。
用户当次打印的是`torch.version`模块，不能用它声称已核实当前运行时版本；启动器会采集正确字段。
失败现在在stdout的`capacity_reuse_runtime_mismatch`及双份failure回执中保存逐字段新旧值与rank。
测试用旧采集器构造回执，显式模拟元数据/运行时版本不同，避免两侧共享同一个新helper而漏测。
本次容量复用与main16启动流程共70项本地测试通过，包括8进程一致通过/任一节点环境不符时全部拒绝，
以及失败诊断的双份保存。没有进行新的NPU容量或真实训练验收。

当时的runtime修正仅更换capacity attempt；现在准备CPU修正还更换input attempt，见下方最新命令。
campaign、父权重和缓存保持。
`MAIN16_REUSE_CAPACITY_ATTEMPT`仍指向真正通过的旧`state_04`，不是本次重试编号；无需删除失败记录。

## 已有证据

本地导出 `scannetpp_main16_v17_main16_20261110_01` 截至11月12日10:38：
64个rank的 `main16_20261111_state_04` SP v5检查及原生16帧SP8容量检查全部通过，
每rank完成3次完整更新。容量测试包含合成输入及保存恢复，不是正式训练结果。
峰值allocated32.277GiB，reserved38.385GiB（设备总量的62.971%）。
输入审计处理878/951场景，其中6个记录failed；节点4/5完成，其余仍在准备。
旧代码会收集完所有场景后才报告失败，不能靠继续等待自动开始训练。

## 恢复范围

- 新campaign保留旧run及其预算；不覆盖旧输入快照、不删除原数据、不恢复旧优化器。
- 明确指定旧run和capacity attempt，读取全部8×8原始设备回执。
  复核SP v5、两步两臂、父权重、模型、训练策略、分辨率、拓扑、源码清单及运行环境。
  仅允许列出的数据准备/编排变化和两项经过审查的reader精确SHA迁移；模型、训练数学或设备门禁变化必须重新验收。
  旧证据及复用来源写入新run；复用不是声称在新作业重新运行了容量测试。
- 数据启用独立v5恢复配方，目录为 `scannetpp_main16_v17_recovery_v1`。
  从旧 `scannetpp_main16_v17` 的本地/OBS缓存读取v4证据，完整核验原身份和几何统计后导入。
  成功chunk无需再读取原生深度或重新计算重投影；未完成部分继续检查。
- 优先处理已记录失败的6个场景。只有完整的双向几何失败诊断、原frame/record SHA、
  原协议和统计均匹配，才将非固定16帧验证锚点场景明确隔离。
  这是新数据版本的质量过滤，不是修复GT，也不是“原951场景全部通过”。
  隔离原因、失败边、实际检查范围、完整源记录及诊断随快照保存。
- 文件缺失、传输、解码、形状、SHA、损坏缓存及未知异常不作为质量排除。
  fatal错误立即写诊断、广播节点失败并取消本节点未开始的场景任务。
  固定16帧验证锚点出错仍停止；旧1/2/4/8验证快照保持不变。
  训练/验证覆盖率门槛保持，最终合格场景数量以新audit为准。
- 复用设备检查后仍执行真实数据64步pilot，验收通过才自动续训。
  双写、checkpoint、原始指标、DI_throughput、质量报告及独立SP1/SP8测量保持。

## 启动

每个节点使用同一commit、相同campaign和attempt后缀。先停止旧作业；不要在旧作业运行期间git pull。
平台分配仍为8节点×8卡；NODE_RANK、MASTER_ADDR等沿用原平台环境。

启动命令统一使用本文顶部startup-v2版本；旧的runtime/prep attempt只保留为历史记录。

4096是明确的首轮更新预算，不是已知收敛步数，也不因24小时到期截断。
实际每次更新覆盖32逻辑场景、512图像，查看深度、相对位姿、边缘及固定旧锚点的验证曲线判断收敛。
计划保存best与可恢复断点；若训练后仍明显改善，应新建明确的继续训练阶段，不能偷偷改已封存调度。

若旧本地缓存还在，默认读取 `/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_main16_v17`；
缓存目录变化可设置 `MAIN16_REUSE_INPUT_CACHE`。旧owner OBS是持久复用来源。
若需要指定旧平台输入镜像，可设置 `MAIN16_REUSE_INPUT_ROOT` 为其完整
`.../fvtr_omega/inputs/scannetpp_main16_v17` 路径；不需要重新上传输入压缩包。

任何新fatal错误先看控制台 `dataset_audit_failed` 及本地 `audit_failure.json`，
对应完整诊断同时写入新输入根的本次preparation/audit-failures目录。
不能为了让脚本运行而覆盖旧ready、删除失败证据、改宽几何门槛或跳过真实64步pilot。

## 验证边界

11月12日准备CPU修正：149项相关本地测试最终通过（启动/容量70、恢复及原16帧21、
锚点/准备校验/CLI/共享准备47、窗口缓存11）。包含真实spawn、超时子进程清理、
任一节点后续校验失败时全员拒绝、跨节点数缓存复用及原配方/窗口一致性。
完整恢复fixture同时通过旧reader验证和禁止调用旧窗口构造的快速验证；旧输入根SHA保持。
真实旧导出64份报告/8份回执再次离线read_reuse通过，运行时仍用导出值模拟。
Python编译、新模块Ruff、相关旧文件错误检查、Bash语法与diff检查通过。
本次源码未改动模型、科学data、parallel、训练或配置；不是新的910B/OBS验收。

已通过本地验证：

- 真实旧导出的全部64rank回执，经新复用检查及显式4096预算计算通过；运行环境比较使用导出值模拟，
  启动时仍由各节点核对真实Torch版本及allocator环境，不将本次离线读取称为新的设备验收。
- Bash阶段衔接、来源/源码/拓扑反例、8个Python进程的双写同步及任一节点失败时拒绝放行。
- 新恢复13项：完整8节点迁移/发布/重新读取、部分chunk补齐、隔离证据与来源篡改拒绝、固定验证场景保护、
  I/O/SHA/形状错误分类；完整模拟用例使用180秒本地等待预算，未改变生产审计阈值。
- 原16帧8项回归、旧4/8帧及共享准备21项回归、CLI入口5项、即时失败发布与诊断路径保持。
- Python编译、Ruff错误检查、Bash语法及git diff检查。

本地验证覆盖缓存复用、错误证据拒绝、明确隔离、固定锚点保护、双写失败传播、
容量来源/源码/拓扑反例和真实Bash阶段衔接。它不能代替当前集群OBS访问和910B实际训练验收。
旧设备通过证据是本轮可复用事实；新数据快照是否成功发布、4096步是否完成及质量收益仍待集群结果。
真实6个failed场景的完整诊断未在本地导出中；新作业优先读取并分类，不能预先声称它们均可隔离或已修复。
