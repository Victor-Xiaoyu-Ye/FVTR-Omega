# 参考仓库细节恢复经验与实现陷阱

审计日期2026-11-03，来源为本机`D:/workspace/Spatial4R-yanxu-spatial4r_vanilla`快照；该目录无Git历史。以下区分既有实验记录、当前源码行为和对本项目的假设。

## 已有实验并未证明边缘彻底解决

`to_human/FINAL_REPORT_FASTVIT_AUTORESEARCH.md`的十候选受控实验没有同时通过depth/edge/pose与统计门槛；细植被、路缘、桌面物体、遮挡仍平滑。
ADS采样2x→1x缓解其跨域权衡，但不能直接套用到本项目单ScanNet++训练。
`doc/FASTVITHD_S4_HR_REFINE.md`记录了新head的profiling与1-step smoke；模块存在与短测通过不等于质量消融成功。

## 这次核查并复现的实现问题

参考`losses/edge_loss.py`先转`[B,1,H,W]`再调用`geometry.apply_log_to_norm`，而后者对最后一维取范数。
因此沿W耦合同一行像素，不是逐像素深度log变换。固定16宽、深度2，channels-last得到log1p(2)=1.098612，参考调用得到.549306。
有效区域预测与GT完全相同、只将无效列GT从2改100，参考edge depth L1从0变1.363019。本项目detail loss同例为0。

参考Sobel只以中心有效性约束输出，不要求整个3×3邻域有效；smoothness只剔除完全没有有效像素的样本，不逐像素剔除无效位置。
CPU原函数探针证明：无效GT可影响Sobel残差；无效预测位置可收到smoothness梯度。
这些是该损失函数的可复现行为，未证明是参考整网质量问题的唯一原因，更不是本项目v12模糊根因。
本项目未使用该参考loss；不要把修复外部函数包装为本项目模型收益。

`da3_loss.py`在synthetic/teacher限制内计算edge项，normal/gradient也受该mask限制；部分配方的Sobel梯度权重本来是0。
复制配置时必须检查实际有效样本、权重与字段，不能只看loss名称。ScanNet++ alias默认非synthetic，实际是否有teacher/override需按run核验。

原函数提取/CPU复现与SHA位于`D:/workspace/FVTR-Omega-assets/validation/reference-detail-audit-20261103/{probe.py,probe.json}`。
本项目新增`tests/test_detail_invariants.py`固定逐像素、孔洞、无效值、梯度与多尺度不污染的回归要求；不改变已完成实验的loss定义。

## 值得逐步吸收的设计

1. S2/S3分别进入DPT不同层级再融合；我们v12只是融合后添加残差，二者不能视为同一设计。
2. coarse depth独立监督防止绕过S4多帧主干；gate/dropout限制浅层支路主导。这些控制应单独增量，避免一次改变位置、容量和loss。
3. 输出coarse/refined差值、gate与分支强度，检查训练后关闭旁路的真实影响。非零梯度不足以证明分支贡献。
4. MemoryDepthQueryLoss只在训练期监督压缩memory，不能将它称作推理期稠密细化decoder。缺tokens/字段可静默为0，迁移时应显式检测。
5. hard query基于有效GT边界，避免孔洞边界；RGB纹理与深度边界分开，不构造无GT依据的几何突变。
6. 保留深度与相机路径隔离及主干能力检查，避免只改善单帧depth、破坏多帧pose。

用户指定PathB启动脚本实际`hr_skip_enabled=false`、`encoder_skip_enabled=true`，将S2/S3接入DPT L0/L1；文档的memory-attention skip是另一路。迁移以实际配置和前向为准。
参考profiling中相同518/8view条件的Backbone+DPT时间97.14→135.31ms，提示head开销不可忽略；不是本项目或最终端侧测量。

落地顺序及状态统一维护在[项目总路线](PROJECT_ROADMAP.md)，避免每次复盘重新从同一个局部问题起步。
