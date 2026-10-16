# WAI DL3DV 标注内容审计

本入口读取个人 WAI 副本，输出逐帧诊断；不修改原始数据、生成新标签、改变训练 split 或启动训练。当前 v8/v9 仍使用旧 DL3DV 格式。

## 报告回读失败修复（2026-10-16）

集群在启动阶段第二次写入节点 `summary.json` 时出现 `Audit pointer readback mismatch`，当时尚未创建场景线程池；最后的 failed summary 写入同一路径，也失败了。错误说明指针回读字节与本次提交不一致，不能据此认定原始标签损坏。持久缓存旧指针可以完整复现该现象，但当前日志未包含实际回读内容，尚不能排除重复启动同一 job/rank 等写冲突。

审计 launcher 在任何 Python/MoXing 导入前设置 `USE_MEMARTS=0`、`USE_MEMARTS_PROXY=0`；两个 Python 入口也设置相同策略，并检查所安装 `file_io._USE_MEMARTS` 实际为 `False`。这是启动时的能力检查，不在工作线程运行中修改 MoXing 的私有全局状态。已提前初始化缓存、或镜像不再提供该标志时，会在扫描前明确失败，不能静默继续。该策略作用于整个审计/汇总进程，原始载荷的单次读取也绕过该缓存；训练入口没有修改。

每个审计与汇总进程在读取固定数据索引前，向两份报告根目录的独立 `io-probes/<uuid>.json` 写一个小探针：确认缺失、创建第一版、覆盖第二版，并逐次校验两份 SHA 和回读内容。探针也能拒绝“MemArts 已关但独立 metadata 负缓存仍在”的情况。它证明的是本进程、本次探针路径上的行为，不能替代真实集群的跨进程可见性验证，也不免除后续每次发布的 SHA 校验。指针不一致现在输出相对路径、重试次数和 expected/observed SHA/字节数，不输出报告正文或凭据。

更新全部节点到同一 `feature/wai-label-audit` 提交，先跑 33 场景 pilot。保持原 `RUN_NAME` 和配方，只换新的共享 `AUDIT_JOB_ID`：

```bash
cd /cache/yexiaoyu/FVTR-Omega
git fetch origin
git switch feature/wai-label-audit
git pull --ff-only origin feature/wai-label-audit

RUN_NAME=wai_dl3dv_labels_v1 AUDIT_JOB_ID=wai_labels_pilot_20261016_02 \
AUDIT_SCOPE=pilot AUDIT_MAX_SCENES=33 \
NNODES=3 NPROC_PER_NODE=8 AUDIT_WORKERS=4 \
bash scripts/cluster/audit_wai_dl3dv.sh
```

预期每个审计/汇总进程先出现 `audit_storage_policy` 与 `audit_publication_preflight_passed`，之后节点报告持续更新，最后三节点核对同一全局结果。不同节点的汇总进程实际读取其他节点报告，是本次必须观察的集群验收项；再以新 job ID 冷启动确认已完成块复用。通过后再换 job ID 做 full。无需删除已有本地/OBS 记录、重新补齐数据或修改 `input_revision`；契约哈希与 pointer-v1 格式未变。不要同时运行两个写同一 `RUN_NAME` 的独立作业。

本次142项CPU测试通过，新增11项覆盖旧缓存回读、负缓存、状态轮询、远端真实损坏、模式检查与启动探针；91个Python文件编译及12个shell语法检查通过。验证采用模拟持久缓存及真实本地文件系统，未运行集群 MoXing/NPU。MoXing 2.3.11 未提供本地安装环境，私有标志及真实跨进程缓存行为仍由上述启动检查/pilot 验证；如果能力检查失败，需要根据该镜像实际接口调整，不能跳过检查。

## 已确认的问题（2026-10-12）

2026-09-24 启动的第二次补齐于 10-01 结束：10462 场景全部处理，10031 个声明载荷完整并校验，431 个源元数据本身缺少监督字段。补齐成功只说明文件复制正确。

对 `3K_966fe4180d491d6d2825e19a08dcd1d90864b4ab781ebab070fc5811e14adf27` 的全部 324 帧深度检查发现一个 32 帧异常段：`frame_00146–00177` 中，23 帧全 NaN，另外 9 帧深度中位数约为 5.96e-8–1.79e-7，而相邻正常帧中位数为 6.27 / 2.96。NaN 区间边界与全部 9 个尺度异常帧均与源目录 SHA 一致，属于已有标签内容问题，不能靠重复复制修复。

9 个尺度异常帧经过参考 reader 的 confidence/mask 过滤后，有效点数均为零；它们的 MoGe2 深度仍能读出有限值，但与 MVS 标签尺度不同，不能自动替换。逐帧报告同时记录原始深度统计、参考过滤假设下的有效比例，以及场景内尺度突变诊断；尺度突变是待复核标记，不据此自动重缩放标签。

该场景全部模态逐帧检查后，参考过滤假设下共有39帧有效点为零（含上述32帧），58帧有效比例低于1%。内容候选仅表示通过本审计最低检查，不表示通过未来训练窗口的有效率阈值。

另按 1K–11K 分组，各取 5 场景、每场景 5 帧，共 55 场景 / 275 帧；原始深度均为有限正值、confidence 均有限，读取无失败。但应用参考confidence/mask过滤后，仍有2帧有效点为零、8帧低于1%。这是确定性分层诊断，不能据此估计整个数据集的损坏率。原始统计在本机 `D:/workspace/FVTR-Omega-assets/validation/wai-label-audit-20261012/`。

## 几何边界

抽样 RGB/mask 约 470×260，深度 640×480；confidence 还可能有第三种尺寸。参考 Spatial4R reader 先以 `confidence>0.25` 生成 mask，再 nearest 缩放至深度尺寸，与 MoGe2 的有效 mask 相交；最后将 depth 调整到 RGB 纵横比，并同步调整 RGB/K。MoGe mask 的 true 表示保留，深度解释为 camera Z。

这个 reader 假设各模态覆盖相同完整视域。现有 `_applied_transform(s)` 只有 4×4 相机/世界轴变换，不能证明像素 crop/padding 的来源；本地未找到标签生成脚本。审计会保留所有原始尺寸，并明确 `alignment_verified=false`、`training_ready=false`。原始数值有效以及参考映射假设下的有效比例，都不能代替跨视角几何验收。

## 集群先运行小范围审计

使用 `feature/wai-label-audit` 分支，所有节点代码一致。平台镜像提供原有运行包；额外 EXR 解析依赖单独安装一次，避免升级训练环境的 NumPy/Torch：

```bash
cd /cache/yexiaoyu/FVTR-Omega
git fetch origin
git switch feature/wai-label-audit
python -m pip install --no-deps -r requirements-audit.txt

RUN_NAME=wai_dl3dv_labels_v1 AUDIT_JOB_ID=wai_labels_pilot_20261012_01 \
AUDIT_SCOPE=pilot AUDIT_MAX_SCENES=33 \
NNODES=3 NPROC_PER_NODE=8 AUDIT_WORKERS=4 \
bash scripts/cluster/audit_wai_dl3dv.sh
```

同一命令由平台在各节点运行，`VC_TASK_INDEX` 或 `NODE_RANK` 指定节点身份。pilot 在整个固定索引中等距选 33 个场景，检查这些场景的**全部帧**。没有下载模型或整套数据；payload 读取后只保留统计和 SHA。ARM64 集群上的 OpenEXR 安装、解码及真实 MoXing 双写仍需这次 pilot 验证，本机 Windows 测试不能代替。

确认 pilot 全节点结束、全局报告覆盖完整后，再设置 `AUDIT_SCOPE=full`，换一个共享 `AUDIT_JOB_ID`，保持 `RUN_NAME` 不变，扫描全部 10462 场景。`NNODES` 可改；进度按场景/元数据/策略保存，不依赖先前节点归属。每次重启都使用新 job ID，禁止两个独立作业同时写同一个 RUN_NAME。

每个节点的全部卡在审计和等待汇总期间都经 `run_cpu_job.sh` 计算保活；结束后停止并释放。不生成训练 `DI_throughput`，保活计算不算模型吞吐。节点完成本地分片后等待同作业其余节点，默认最多7200秒（`AUDIT_WAIT_SECONDS`）；两份报告根目录都应能被同作业各节点读到。已确认的节点失败会立即传播，节点被平台直接杀死且无失败回执时由等待超时报错。

## 结果与恢复

双写到：

- 当前作业：`$OUTPUT_URL/fvtr_omega/data-audit/$RUN_NAME/`
- 持久副本：`obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/data-audit/$RUN_NAME/`

报告置于 `contracts/<contract_sha>/`，按 scene、原始 frame_name/index、元数据指纹记录；每 32 帧提交一次恢复进度。先写内容寻址对象，再发布 SHA 指针。恢复从两个目标读取并核对 SHA；坏副本可从另一份恢复。新作业会将已有进度补写到当前输出。任何最终双写失败不能生成全局成功。

审计期间输入必须保持稳定。已完成帧复用的是此前读取内容的 SHA 和诊断，不会在每次恢复重新下载全部 payload；如果后来替换了 RGB/EXR，即使 scene_meta 没变，也必须更新 `configs/wai_dl3dv_audit.json` 的 `input_revision`，使契约失效并重新审计。仅换 job ID 不会强制重读已完成帧。可用 `AUDIT_RECIPE` 指定另一个明确版本的配方。

数值/标注缺陷进入拒绝原因列表；传输异常独立记录为 I/O error。首次I/O失败后提交当前块、停止本次扫描，未测帧明确为pending，下一次恢复再测；不会继续用整库请求重复撞同一网络故障，也不能把网络失败永久当作坏标签剔除。节点 summary 说明本节点覆盖范围，全局汇总严格核对所有节点的场景分片、数量和契约。审计完成可以包含明确的数据拒绝；它不代表所有帧可训练。全局汇总检查的是节点报告及其固定对象引用，原始payload的SHA由逐帧读取阶段计算，不会在汇总时重读全部原始文件。

下一步基于逐帧报告形成显式候选列表，再验收像素映射、跨视角几何与采样协议。431 个缺监督场景需要单独的补标方案；不会自动改用另一来源的伪深度。

## 本地验证范围

131项CPU测试通过，覆盖旧训练回归和新增23项内容审计/汇总测试：合成EXR解码、异常深度/相机、缺标签与网络错误区分、I/O提前退出、32帧恢复、坏副本回退、冷启动新输出副本补写、1/2/3节点分片及空分片、成功需要双份回执与失败传播。89个Python文件编译、12个shell语法、新增文件lint/format及diff检查通过。

真实OBS输入另跑了异常324帧和一个缺监督的395帧场景，产出719帧诊断记录；换本地输出目录后719条全部复用，逐场景/块对象链在两个本地D盘副本独立核对SHA。该检查没有向OBS写报告，不等同于集群MoXing双写或NPU保活验收。
