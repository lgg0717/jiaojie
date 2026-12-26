# 公开版之后的证据核查

公开的两次提交保持不动。[第九阶段](https://github.com/lgg0717/student-paper1/commit/9f68e5020599c6eae787a1c0e1676e862219ccd7)对应短轴特征投影，[第二次](https://github.com/lgg0717/student-paper1/commit/f8d189f1df0cd8a803b86c061c5a6a60ac6c2897)保留了短边超额代价累积及其 NEU 停止决定。下列补充工作在本地进行。各次均使用既有开发划分，没有访问测试集。早先方法的停止记录不因补充分析改变。

## 已经可以判断的两件事

**第一，公开版的三种子提升真实存在于本次 NEU 验证记录中。** 细长 AP50–95 从 51.405% 到 52.379%，配对均差 +0.975 个百分点，六类宏平均 mAP50–95 从 50.602% 到 51.143%，差 +0.541。三种子两项分别为正。按同图配对的 5,000 次重采区间分别为 [−0.97, +2.84] 和 [−0.22, +1.36]，不能据此声称统计显著。细长夹杂贡献 +0.938 点，划痕贡献 +0.014 点。1,863,714 个参数、未融合 640 运算量 4.788992 GFLOPs，分别节省约 28.07%、26.38%。这些是单次前向的规模指标。母模型已经训练 100 轮、按验证集选权，还需再做 60 轮学生恢复和教师前向，训练成本高于原版。

**第二，现有证据无法把提升归给短向公式。** 按[追加核查条件](追加核查.md)，先复现原组 180 个训练轮次的验证结果，再从同一优化序列中读取原生 EMA、轮内等权和长边代价。合计 720 次逐轮验证读数，三条轨迹的优化步数没有增加。按各方法同一全类规则各自选轮后做独立复评。原版比较混合了母模型选权、结构分解、P4 量程、额外训练以及读出方式等因素。下表才是固定上述共同因素后的比较。正号表示短向超额代价较高，单位均为百分点。

|同轨迹参照|细长差|同轮权重差|选轮差|总体差|
|---|---:|---:|---:|---:|
|原生 EMA|+1.358|+0.352|+1.006|+0.272|
|轮内等权|+0.337|+0.011|+0.326|+0.128|
|长边代价|−0.021|−0.021|0.000|−0.057|

同轮差和选轮差按两条对称路径平均，[交叉复评](neu/选轮分解.md)另重建了 7 个状态，含一次原始结果重现。两者相加等于未舍入的实际差值。该分解描述已经观察到的结果，不能当成对选轮策略的因果推断。短向与长向每轮归一权重的总变差距离仅 2.346%。三次都在相同轮选权，1,920 项逐标注与 IoU 门槛中有 1,918 项判断一致。唯一出现差异的图为 scratches_162.jpg，上面两条划痕各有一种读数通过 0.80，其中一项为 0.800007。全部定位命中仅一增一减，按类分档的正确数差为零，剩余差异对应置信排序。**未进入这一方法的 GC10 训练。** 没有从若干对照中重选候选。

[复核主表](neu/同轨迹复核.md) · [权重构成](neu/权重核对.md) · [逐标注命中](neu/逐标注命中.md) · [原始命中串](neu/instance_pairs.csv) · [定位示例](neu/two_scratches.png)

## 对评审意见的取舍

- 采用量程诊断和必要性审查。GC10 的收益集中在跨幅工艺标记上，必须保留全十类主口径，同时展示去焊缝结果。现有普通扩展也能改善这些框，不能宣称 Span 的短边阈值优于其它扩展。[既有结论](../研究结论.md)与[量程结构实测](量程控制的结构代价.md)分别回答精度现象与 32 档的结构代价。后者没有训练精度结论。
- 采用一致的单图部署复核，区分固定方形导出、矩形开发复评、GPU 与 CPU 耗时。降低参数和运算量不等于加速。
- 优先把算力用于可证伪的细长缺陷机制。旧短向方案缺乏双库独立优势，暂不为旧版扩几十次新训练，也不把不同训练预算的比较称为同成本归因。
- 已把换轴短边监督作为另一项独立假设，使用[预先冻结的协议](../dualaxis/研究预设.md)和[边界重算](../axischeck/边界复核.md)。本页的同轨迹分析与新训练完全分开。

## 可用的英文结论

On the NEU development split, a compact detector recovered from a selected full-width checkpoint improved elongated-object AP by 0.975 percentage points and overall mAP by 0.541 points over the original detector across three paired seeds. The source-paired intervals included zero. We replayed four parameter readouts from each optimization trajectory. The excess-cost readout exceeded within-epoch uniform averaging by 0.337 points, of which only 0.011 remained in the symmetric matched-epoch comparison. The corresponding difference against longitudinal weighting was −0.021 points. Thus the observed improvement of the full pipeline does not establish a specific benefit of the short-axis weighting rule.

多次使用同一批验证图开发，配对区间无法校正方法探索、模型选择和验证集反复使用的影响。结论仅覆盖本地验证环境。
