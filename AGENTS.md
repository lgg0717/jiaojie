# yolov11.2 工作约定

先读 README.md、docs/目标与接续.md 和 reports/实验台账.md。按需读 reports/结果索引.md 与 reports/protocol/R0五种子比较预设.md。当前状态为用户要求暂停。移交不意味着恢复训练、运行候选、提交 Git 或对外发布。用户明确要求恢复时再继续。

- 这里是独立工作根目录。新代码放 models/、scripts/，配置放 configs/，记录放 reports/，训练输出写本项目 runs/。不要回旧 yolov11 或 student 写结果。无须扫描 .venv、data、runs、archive 的全量内容。
- 只用本地 NEU 的 train/val 和 GC10 的 train/valid。禁止测试集与 CR7。evidence/ 与 weights/ 只读。历史 args.yaml 是核验档案，禁止把它当新任务的配置。不得改写旧训练、签名、判停或汇总。
- 研究目标是细长改善、全类不降、两项轻量指标均达标。NEU 沿用五种子独立均值和来源与种子联合区间，删一仅诊断。GC10 未补到五个，不能套用 NEU 的标准差。未有充分的 NEU 改善前不要启动 GC10。
- 验证集上已多次开发。区分实训、同轨迹不同读出、训练图诊断、结构估计、验证结论与独立测试。对失败如实记账。不要按结果挑选种子或调整已锁公式。不要承诺论文录用、首创或加速。
- 首选本地 .venv\python.exe -B。交接自检为 python -B -m scripts.handoff.verify，完整只读核验加 --full。手动重新核验不带 --receipt。
