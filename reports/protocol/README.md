# NEU 原版五种子复核入口

[原始复评与统计](五种子实测.md) · [单页图](seed_readout.png) · [打印版](seed_readout.pdf) · [正式预设](R0五种子比较预设.md) · [旧结果敏感性](../sensitivity/r0_mean_reference.md)

s44 和 s45 的细长 AP 接近，两次高分来自不同类别。两次都保留在 R0 参照中。以下只作分解，不重判旧配置。

s44 相对 s42、s43 的均值，细长组变化 +2.063 个百分点，其中夹杂贡献 +1.685，划痕 +0.565。全类得分偏低主要来自麻点，贡献 -0.610。s45 的细长组变化 +2.276 个百分点，划痕和夹杂分别贡献 +1.368 和 +0.780。

## 两个高分种子的类别贡献

每列为该类 AP 相对 s42、s43 平均值的变化乘以固定权重，单位为百分点。只比较双方的 best.pt。细长按 64 个原图长短边之比至少为 4 的目标分摊，全类按六类等权分摊。零真值的类别在细长组没有权重。

|类别|细长真值|s44 细长贡献|s45 细长贡献|s44 全类贡献|s45 全类贡献|
|---|---:|---:|---:|---:|---:|
|龟裂|4|-0.187|+0.124|-0.153|-0.203|
|斑块|0|—|—|-0.009|+0.268|
|夹杂|24|+1.685|+0.780|+0.176|+0.466|
|麻点|1|-0.001|+0.004|-0.610|+0.234|
|氧化铁皮压入|1|+0.000|+0.000|-0.008|+0.031|
|划痕|34|+0.565|+1.368|+0.264|+0.319|
|合计|64|+2.063|+2.276|-0.339|+1.115|

[按类明细，含末轮](seed_components.csv) · [删去任一种子后的基线均值与标准差](r0_leave_one.csv) · [逐次权重摘要](r0_readouts.csv)

## 后续读法

NEU 原版按五个种子等权，后续候选独立取至少三个种子。主结果按全类选出的最佳权重比较，另报末轮。细长均值须至少达到 52.804792%，全类均值至少达到 50.811175%。程序读取未舍入值，参数量与未融合 640 GFLOPs 分别至少降低 25%。

5,000 次重复在模型间共用相同来源抽样，两组训练种子分别重采样。差异的联合区间直接从每次的差值取得。先评估实用幅度，再检查细长差异区间是否排除零。总体区间若有负值，保留下降风险说明。删一种子只作诊断。

## 本机复核

在项目根目录运行以下核验。需要原训练产物和现有 Python 环境，无需重新训练。

~~~powershell
.\.venv\python.exe -B -m scripts.sensitivity.last verify
.\.venv\python.exe -B -m scripts.sensitivity.baseline verify
.\.venv\python.exe -B -m scripts.sensitivity.r0_mean verify
.\.venv\python.exe -B -m scripts.sensitivity.self_check
.\.venv\python.exe -B -m scripts.sensitivity.composition verify
~~~

可追溯到[新增基线训练入口](../../scripts/r0_extra.py)、[联合抽样](../../scripts/sensitivity/joint.py)、[新候选比较](../../scripts/sensitivity/decision.py)和[类别分解](../../scripts/sensitivity/composition.py)。以上均为本地 NEU 验证结果，未执行测试集评估。
