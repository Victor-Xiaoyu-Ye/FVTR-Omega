# v13 轻量前向诊断

最新状态：Pyramid实机诊断已完成并复核，见[结果与后续决策](RESULT_RECOVERY_PROBE_V13.md)。
六窗口显示空间特征即时依赖很弱、残差近空间常量；不能简化为“末层bias主导”。v14四帧继续推进。

2026-11-04：用户要求先做一次短诊断，并明确本机不能访问OBS，改为交付集群脚本。
这是诊断工具，不是新的训练阶段，不自动接续训练或选择最终模型。

## 运行

更新main后，在平台作业入口运行（节点数/卡数必须与实际分配一致）：

```bash
DIAG_ID=recovery_probe_20261104_01 \
RECOVERY_ARM=pyramid \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/diagnose_recovery_v13.sh
```

新开任务只需单节点单卡，届时用`NNODES=1 NPROC_PER_NODE=1`；
上述3×8命令兼容已有配置，不要求为诊断新申请三节点。多节点仍由平台在每个节点执行同一入口。
默认只跑pyramid；若需要late，同一命令设置`RECOVERY_ARM=late`，输出run名自动区分。
重复同臂诊断须换`DIAG_ID`，不覆盖旧结果、不恢复优化器、不重写源checkpoint。
平台提供`OUTPUT_URL`，凭据仍走原有MoXing环境；脚本不含凭据。

权重固定于`scannetpp_recovery_v13_{pyramid|late}_recovery_20261103_01/final.json`：
先检查SHA，完整严格加载；不能用父权重或随机初始化替代。
默认复用对应旧`measure_recovery_v13_<arm>_recovery_20261103_01/.checkpoint-cache`；
可用`INFERENCE_CACHE`指定另一个已有缓存。没有缓存才下载一次约11.6GB完整checkpoint。
本次实际耗时取决于缓存、首次图编译、数据IO和发布，不保证冷启动也只需几分钟。

依赖仍用`/cache/yexiaoyu/fvtr_omega/dependencies/v1`，原生数据输入快照缓存仍为
`/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11`。准备只接受已发布快照：
缺缓存时读取已有ready/snapshot，校验bundle、manifest、固定窗口及场景记录；
没有ready直接报错，绝不启动全库审计。数据与权重都只读。
原平台输出镜像如仍可访问，可用`SOURCE_OUTPUT_ROOT`指定旧的`.../output/fvtr_omega`根；
缺省第二读取候选为当前平台输出，个人OBS为主读取候选。

## 对照内容

固定原生双帧窗口0/8/16/24/32/40；分辨率H1216×W1792，共42次完整前向。
只在S2/S3残差分支内部临时注册hook，不改变encoder tokens、attention、camera或confidence路径。

| mode | 操作 | 解释 |
|---|---|---|
| normal | 原模型 | 共同基线 |
| repeat | 原模型再次前向 | 量化数值重复性噪声，避免把噪声当贡献 |
| skip_off | 两级残差输出置零 | 检验旁路即时依赖 |
| zero_input | 旁路第一层输入置零 | 卷积偏置仍保留，不能等同skip_off |
| spatial_shuffle | 每级S2/S3空间位置确定性打乱 | 每级所有通道/帧共用排列，不改tokens；检验空间对应依赖，非独立训练消融 |
| bias_only | 只保留最后1×1投影的bias | 测末层偏置能解释多少输出 |
| feature_only | 最后投影输出减去其bias | 上游bias仍在，不宣称纯图像条件项 |

每窗口每mode保存深度AbsRel、边缘AbsRel、log梯度、位姿/点误差、相对normal的log深度变化，
分支residual/bias/非末层bias项/空间变化RMS；保存skip权重统计与SHA，退出后验证未变。
camera、intrinsics、confidence对normal必须保持allclose(rtol1e-5,atol1e-6)，否则报错。
测试覆盖两种融合位置、DenseHead真实分帧路径、exception后hook清理与CPU RNG不变。

图像是每窗口首帧的RGB/GT/七种预测，共用GT色域。指标计算两帧、排除无效GT与padding。
轻量报告不重复导出全分辨率NPZ/PLY（已有v13点云报告保留）；点误差仍实际计算。
这是机制探针，不作推理测速或训练DI结论，也不把六窗口等权边缘指标和48窗口像素加权主表混用。

## 输出与接续

run名：`diagnose_recovery_v13_pyramid_recovery_probe_20261104_01`。
两个独立目的地：

- `$OUTPUT_URL/fvtr_omega/<run>/`
- `obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/fvtr_omega/runs/<run>/`

本地：`/cache/yexiaoyu/fvtr_omega/runs/<run>/`。
核心文件：`diagnostic.json`（完整身份、权重、六窗口每mode结果）、`report.html`、
`samples/sample_XXXXXX/*.png`；非0rank的图和逐窗口JSON位于`workers/rankN/`。
下载整个run目录保持相对路径，report可直接打开。launcher/stdout及rank_status/publication_status沿用原流程。
只有有窗口的rank加载模型，所有rank参与失败同步和最终双写；准备阶段所有分配卡计算保活，
进入实际模型前停止并join。模型前向阶段没有keepalive混跑。

一次诊断后判断：若bias-only≈normal而shuffle/zero输入也几乎不影响结果，优先检查条件特征路径；
若存在超出repeat噪声的局部作用，则保留融合候选、再选辅助监督/Memory。
没有明确线索也不连续扫loss/LR，不阻塞真实共视4帧窗口与容量准备。

本地验证：诊断、旧测量入口、v13模型与工作流定向31项/30子测试通过；
收尾补充“拒绝重名run时不覆盖已有状态”后，完整CLI模拟双写用例再次通过。
lint/格式、Python编译、两个shell语法与diff检查通过；训练科学源码指纹保持原值。
上述为提交前本地验证记录；Pyramid真实910B诊断现已完成，Late尚未提供同类结果。
