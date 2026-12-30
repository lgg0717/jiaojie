# 面向细长钢材缺陷的短轴窄条净重叠收益解码

本仓库保存应用方法论文、实现与汇总证据。D3 在轻量化 YOLO11n 学生 S 的非极大值抑制前，根据短轴两侧窄条预计带来的交并比变化，选择保留或微调候选框，并调整排序。NEU-DET 和 GC10-DET 使用同一结构和公式，分别训练。R0 为原版 YOLO11n。

**截至 2026 年 12 月 25 日，论文采用已有冻结结果，实验已结束。** [阅读论文](reports/steel_v3/independent/应用方法论文.md) · [可编辑 Word 稿](reports/steel_v3/independent/细长钢材缺陷检测应用方法论文.docx) · [目标与接续](docs/目标与接续.md) · [实验台账](reports/实验台账.md)

## 当前电脑交接基线

为下一台电脑继续工作，当前冻结的性能主线是 direct 直接边界回归。NEU 的细长 AP50–95、全类 mAP50–95 和去主导类细长 AP50–95 分别为 52.9610、41.7097 和 43.5883。GC10 对应为 39.1405、27.1178 和 2.7998。仓库现已包含 NEU train/val、GC10 train/valid 图像与标签，以及 `weights/yolo11n.pt`。完整交接包见 [handoff/direct_baseline](handoff/direct_baseline/README.md)，最新候选审计见 [阶段结论](reports/steel_v7/阶段结论.md)。

上面的 D3 结果保留为历史论文记录。最新冻结复评没有找到可同时满足两库门槛的候选，所以继续研究时应先从 direct 基线恢复。

## 两套开发验证的主要结果

细长指原图标注框长短比至少为 4。表中 AP50–95 和 mAP50–95 为百分数，差值为百分点。括号内为来源与训练编号联合重采的 95% 区间。

|数据集|R0 细长 AP|S 细长 AP|D3 细长 AP|D3 − R0|D3 − S|全类 mAP，R0 → D3|
|---|---:|---:|---:|---:|---:|---:|
|NEU|51.679|52.043|55.263|+3.584 [0.860, 6.275]|+3.221 [0.423, 5.849]|50.811 → 51.157|
|GC10|26.116|37.007|40.116|+14.000 [8.275, 19.228]|+3.109 [0.089, 5.547]|33.319 → 35.556|

两库达到预设的开发门槛。参数等价量和估算运算量各下降约 26%。本机 640 方图、批量 1、混合精度下，D3 比 R0 每图慢约 0.42 至 0.43 ms。训练还需教师、学生恢复、折外候选与局部头拟合。

- **贡献边界**　完整系统相对 S 有增益。与同容量直接边界回归相比，D3 的细长 AP 分别低 0.259 和 0.435 点，两区间均跨零。解析分式的独立优势未获证实。
- **样本构成**　两库验证集均被反复用于开发。焊缝线贡献 GC10 细长增量的 90.4%。去焊缝后余 23 框，差值 +3.850 点 [−1.925, 8.678]。
- **[Severstal 补充评估](reports/steel_v3/independent/外部结果.md)**　冻结 GC10 权重，在 6,666 张公开正图上做跨数据源二值定位。全体 AP 差值 +0.2217 点 [0.0137, 0.4972]。细长 AP 从 0.3226% 升至 0.5275%，差值 +0.2049 点 [−0.0487, 0.5568]。四窗方案存在截断，未使用竞赛隐藏测试集或无缺陷负图。

## 复核入口

- [模型实现](models/steel_v3/gain.py) · [监督构造](scripts/steel_v3/gain_data.py) · [局部头拟合](scripts/steel_v3/gain_fit.py) · [实验预设](reports/steel_v3/gain/预设.md)
- [NEU 裁决](reports/steel_v3/gain/neu/formal.json) · [GC10 裁决](reports/steel_v3/gain/gc10/formal.json) · [开发与消融区间](reports/steel_v3/independent/dev_intervals.csv) · [延迟](reports/steel_v3/independent/dev_speed.csv)
- [定位与重放](reports/steel_v3/independent/定位与重放.md) · [去主导类贡献](reports/steel_v3/independent/去主导类贡献.md) · [外部汇总](reports/steel_v3/independent/summary.json) · [外部评估时间线](reports/steel_v3/independent/核验口径.md)

用 Python 3.11 或更高版本，在仓库根目录执行以下命令即可核对论文关键数字、表格来源、文稿和提交文件。只读取已保存的汇总，不运行模型。

```sh
python -B -m scripts.handoff.paper_check
```

仓库不含数据集、权重、逐框标注导出、虚拟环境、打包产物及原始训练目录。历史文件中的本机路径、画廊和完整归档只适用于原工作区。仅凭此仓库不能从头复现全部训练。原交接快照与论文阶段的关系见[接续说明](docs/目标与接续.md)。
