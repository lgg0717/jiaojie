# 三种外部检测器的开发验证

[横向对照结果](横向对照结果.md) · [主表与辅助读出](overview.csv) · [逐类均值](class_means.csv) · [差值图](comparison.png) · [计时](timing.csv)

[方案](横向对照预设.md) · [启动前记录](protocol.json) · [模型适配](../../../models/steel_v3/external_light.py) · [实验脚本](../../../scripts/steel_v3/horizontal/)

本项目只使用本地 NEU train/val 和 GC10 train/valid。模型权重、逐帧记录、作者仓库和原始训练日志放在本机 runs/steel_v3/horizontal/。本目录存放协议和可汇总资料。旧论文、历史测试分区及独立跨卷材测试均不在本次运行范围。

## 来源与适配

- [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) 和 [YOLO26n](https://docs.ultralytics.com/models/yolo26/) 使用本机 Ultralytics 8.4.192，直接由官方 YAML 建模，原始起点取自 [Ultralytics 官方发布](https://github.com/ultralytics/assets/releases/tag/v8.4.0)。[权重来源复核](release_check.json)已逐一核对发布页面列出的 SHA-256，YOLOv8n、YOLO26n、YOLO11n 三个本地起点均与官方一致。
- [LightSDD](https://github.com/chaoszzz-zyx/LightSDD/tree/5ef6597bf700062d17bd5aef511ee2224608ac2b) 固定该提交的 [训练入口](https://github.com/chaoszzz-zyx/LightSDD/blob/5ef6597bf700062d17bd5aef511ee2224608ac2b/train.py) 及模型配置。适配器根据预设的源码 SHA-256 和类名清单，从作者仓库读取原始类定义，不导入与本模型无关的可选算子。原版 C3k2 的构造参数顺序与本地框架有差异，故保留作者版本。在本次检出的配置中，PKI 前两层最后一个参数 0.25 落在 c3k 参数位置。保留作者解析器的实际位置传参，未自行改作扩张率。
- 对三类网络使用 R0 的同名同形权重迁移函数。LightSDD 没有在作者默认脚本中启用预训练，本轮按统一预算使用与 R0 相同的 YOLO11n 起点，专有部件不能迁移。模型的预训练覆盖率、前训练来源与完整学习成本不同。共同配方只回答在这个条件下各方法表现如何，不能代表各自最佳配方。
- 训练日志中的 fitness 为引擎的全类 mAP50–95，用于选轮。正式表格复用 D3 原有的逐图匹配、忽略、加权和积分方法。训练内验证日志与统一复评数值不应直接混排。最佳轮从训练 CSV 五位小数确定，若舍入后并列，记录第一个并列轮，正式复评以训练器实际写出的权重为准。

## 在本机复核

PowerShell 从 yolov11.2 项目根目录执行。本机运行需保留原项目依赖、训练及模型快照。使用 Python 的 -B 选项和启用断言的解释器。签名文件只创建一次。审查已完成的结果用下面的只读命令。

```powershell
.\.venv\python.exe -B -m scripts.steel_v3.horizontal.audit
.\.venv\python.exe -B -m scripts.steel_v3.horizontal.verify
```

训练进度可查看 runs/steel_v3/horizontal/logs，以及 train 下各次尝试的 results.csv。某一项对应的 completed/*.json 写入后才能计为完整训练。出现 interruption.json 时先检查异常原因；实际停止点以 CSV 为准。模型处理顺序按协议固定。后续命令的作用如下，普通核验不需要重复训练或计时。

|模块（均以 scripts.steel_v3.horizontal. 开头）|作用|
|---|---|
|base|在全新目录登记源文件、原始权重、超参数与开发分区，不运行训练。|
|queue|逐一核验完成记录，只对缺少完整记录的任务进行新的独立尝试。|
|audit train|核实每轮日志、参数和权重，输出训练与成本表。|
|evaluate neu 和 evaluate gc10|按统一画幅重新生成各模型逐图结果，单独记录历史路径偏差。|
|compare|输出按编号、按类、均值、对比区间、删一敏感性及偏差。|
|timing|独占 GPU 时交错测量，报告延迟及同配置精度。|
|fusion_check|用相同权重分别在 CPU 和 GPU 上融合，再在 GPU 推理，核对历史与统一复评的逐图差异。|
|overview|从逐类表复算均值，生成总表、逐类均值及差值图。|
|audit seal|记录最终摘要，之后 audit 无参数即可只读核验。|
|verify|只读核对历史参数、模型权重、复评记录、计时、层融合诊断、汇总文件和本地链接。|

重建时请另建工作副本，保留作者代码和权重位置及版本。不要在现有记录上改写原始文件。训练、参数量、FPS 和 AP 跨设备跨配方不能直接复用。
