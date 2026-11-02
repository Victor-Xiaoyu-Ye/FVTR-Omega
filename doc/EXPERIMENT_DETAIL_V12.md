# ScanNet++ 边缘细化：同预算四组归因实验

2026-11-02。用户授权在当前结果基础上推进质量，再扩展高分辨率多帧与SP。
本轮在main实施四组双帧对照；先用结果选择细节方案，不自动扩到多帧或启用SP。

## 共同起点和实验矩阵

全部从 `scannetpp_v11_native_scannetpp_20261030_01` 的final1000整模初始化：
SHA256 `fcdd69bdf8a9906d4a2ac414edcb876f03053e798cbfcda108dd86ce400e2cbc`，
源contract `7c3824d05d36af2b8ba739e3c5f7edb79e0cce3a3d3328d29a3d7ebcada7ced8`。
权重在集群按SHA从个人OBS拉入/cache，缓存可复用；不需要新HF模型或本机上传。

| ARM | 原有监督 | 新边缘/多尺度监督 | S2/S3局部旁路 | 新增步数 |
|---|---|---|---|---|
| control | 保留 | 无 | 无 | 1000 |
| loss | 保留 | 有 | 无 | 1000 |
| skip | 保留 | 无 | 有 | 1000 |
| combined | 保留 | 有 | 有 | 1000 |

各组独立热启动，不相互继承；fresh optimizer/scheduler/RNG，warmup50。
六组原学习率/梯度裁剪/精度/BN策略均沿用v11；新增旁路组LR=1e-5。
训练采样统一seed3408，区别于v11的3407，避免原样重复之前1000步的窗口序列。
sample_offset=0；这是新实验微调，只有本组64→1000才是完整精确resume。
原生1168×1752，padding至1216×1792；固定双帧，每rank一个场景。
默认3节点×8卡；新run允许更改节点数，但同suite保持相同world，精确resume不得改变world。
SP=1，532 patch/view + 17原Ω prefix，不新增全局token、Scene Token、Memory或attention改序。

复用v11已审计输入快照与48个2v/嵌套1v验证窗口，不重定义数据划分：
- manifest SHA：`bf1f6ef8cf74e46532a9661495202a784fcb76224786ed6ae1e71dde5247d668`
- 2v窗口 SHA：`7e4235abf5f91d045aa9ba2ee15eb518a71455d0f557f730990d906d7b9afca8`
- 1v窗口 SHA：`bf139e7805ca20c078fe8d832086ddb7160698b722d15c466b1b5920e02c65fe`
任一不一致在模型训练前报错；匿名区域、padding、原序号和共视配对规则保持。

## 损失和局部恢复路径

原loss权重depth/camera/gradient/point=1/1/.1/.5不变。
新损失仅loss/combined启用，由`detail_losses.py`实现：
- GT相邻有效像素的log-depth差>=.05定义边界；无效孔洞和padding不作为边缘。
- `edge_depth_weight=.1`：每图边缘和内部各自求log-depth L1均值，再等权平均。
  空组不参与分母，不把少量边界淹没在全部像素中。
- `gradient_weight=.2`：1/2/4/8尺度log-depth梯度残差，同样分边缘/内部平衡，
  对两方向及四尺度取平均。降采样块必须全有效才参与，避免跨孔洞污染。
- 单独记录raw边缘深度项、平衡梯度项、加权总项及边缘比例至JSONL/TB/验证。
这些系数是首轮待验证设置，不从参考repo不同归约尺度的7.5/10等权重直接复制。
法线、RGB辅助、Memory query尚未加入，避免同时改变过多因素。

S2(/16,C384)、S3(/32,C768)分别1×1投影到256通道，depthwise3×3/GELU/1×1恢复，
对齐DPT融合特征的H/16×W/16网格，残差加至深度路径，然后原可学习×4恢复与原投影×4。
借鉴参考repo高分辨率旁路思想；不将浅层密集特征送入全局attention。
新增432,128参数；最后投影零初始化，初始深度/位姿应与control一致。
构造旁路时保留原CPU RNG状态，避免仅增加模块就改变原网络后续随机流。
confidence仍用原融合特征，其未监督投影保持冻结。
普通推理加载仍strict；新实验初始化只允许完整的`backend.depth_skip.*`新键，
旧参数/持久buffer缺失、形状/dtype错误或其他模型策略改变均拒绝。
以后从已训练旁路的同架构checkpoint初始化时，严格保留其旁路权重，不重新置零。
新训练契约为fvtr-training-v10；旧run不可用新科学代码冒充精确续训。

## 启动与恢复

所有节点先更新到同一main，在平台已有环境中使用：

```bash
SUITE_ID=detail_20261102_01 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_detail_suite.sh
```

自动control→loss→skip→combined；每组64步门槛通过后精确续到1000。
全rank双写、完成确认后才换组；失败不静默重启、不降低分辨率、不跳过门槛。
启动前prepare/publish/readback及组间CPU处理沿用全节点全卡计算保活。
每组1000步质量门槛检查相对其step0是否退化>10%；保留失败最终权重和报告。

中断恢复示例（必须按已核实的所在组和阶段填写）：

```bash
SUITE_ID=detail_20261102_01 \
SUITE_START_ARM=skip SUITE_START_STAGE=pilot SUITE_RESUME=1 \
NNODES=3 NPROC_PER_NODE=8 \
bash /cache/yexiaoyu/FVTR-Omega/scripts/cluster/train_detail_suite.sh
```

已通过64步门槛则START_STAGE=train；训练完成仅补报告可用review；
verify仅验证完成与进入后续组。不存在断点的fresh组用RESUME=0和新run身份。
不要复用其他suite的输出目录或删除旧输出以绕过fresh guard。

## 结果、归因和下一阶段

每组`scannetpp_detail_v12_<arm>_<SUITE_ID>`保存step0/64/250/500/750/1000：
深度AbsRel/δ1、相对位姿、共同坐标点误差、边缘AbsRel/梯度误差、峰值显存、DI吞吐，
六个固定样例的GT/预测/误差PNG、数值NPZ、同坐标PLY与交互报告`review/report.html`。
保存完整checkpoint、初始化审计和每rank状态，继续当前OUTPUT_URL与个人OBS双写。

全部完成后自动生成 `suites/detail_v12_<SUITE_ID>/report.html` 和comparison.json，
核对共同权重/数据/科学源码/训练预算及初始预测；附各组完整可视化报告。
只比较共同深度/几何指标，不把加入额外项后的总loss跨组比较。
以control最终结果为基准，筛选目标为边缘AbsRel降低>=10%、整体AbsRel退化<=2%、
相对旋转和三维点误差退化<=5%；这些是研究验收目标，非承诺收益或统计显著性。
还须检查薄物体、遮挡处和点云，不能仅据全局指标自动宣布锐度恢复。

下一阶段固定胜出结构和source SHA，再按4→8→16帧逐级容量检查/训练。
当前ScanNet++输入只审计了配对，尚无4/8/16帧窗口；必须先构造/审计共视链，
固定scene/frame/reference身份、节点分片准备和独立输入快照，不能简单把views改为16。
普通DDP数据分片已有；Scene Parallel另验参考帧owner、场景分组、全场景归一化、
梯度与gather顺序一致性。SP1容量不够时先完成这些验证再扩展，禁止自动复制帧或降分辨率。
真正推理时延另用同步预热的measurement；本轮DI不能当推理加速倍数。

本地CPU测试不代表真实910B/HCCL/OBS验收；集群64步阶段承担设备实测。
