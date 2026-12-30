# Direct 基线交接包

该目录保存当前项目在冻结协议下的 direct 方法，作为下一台电脑继续工作的起点。direct 是直接边界回归路线，也是目前两库复评中保留的主性能基线。

## 冻结范围

- NEU 只使用 `train/val`
- GC10 只使用 `train/valid`
- 训练协议沿用 `configs/protocol/r0_five_seed.yaml`
- 包含 NEU train/val、GC10 train/valid 的图像与标签，以及 `weights/yolo11n.pt`
- 不包含测试集、CR7、新母卷、`.cache`、运行缓存或虚拟环境
- 候选方法的失败记录保留在 `reports/steel_v7/阶段结论.md`

## Direct 指标

| 数据库 | 细长 AP50–95 | 全类 mAP50–95 | 去主导类细长 AP50–95 |
|---|---:|---:|---:|
| NEU | 52.96103699 | 41.70966910 | 43.58831089 |
| GC10 | 39.14053374 | 27.11778203 | 2.79982471 |

这些数值来自 `reports/steel_v7/snapshots/final3/results.json` 中的冻结 direct 基线，单位为百分点。

## 关键入口

- 模型定义 `models/direct.py` 和 `models/steel.py`
- 数据与指标脚本 `scripts/metrics.py`、`scripts/steel_v2/common.py`
- 历史 direct/D3 对照 `reports/steel_v3/gain/`
- 最新候选审计 `reports/steel_v7/阶段结论.md`
- 最新复评收据 `reports/steel_v7/snapshots/final3/复评.md`
- 仓库约定 `AGENTS.md`
- 逐文件输入清单 `handoff/direct_baseline/DATA_MANIFEST.json`
- 复现步骤 `handoff/direct_baseline/REPRODUCE.md`
- 环境锁定 `handoff/direct_baseline/environment.lock.txt`
- PyTorch CUDA 安装 `handoff/direct_baseline/torch-cu128-requirements.txt`

## 下一台电脑

1. 克隆仓库后在本目录根部建立 `.venv`。
2. 按 `AGENTS.md` 准备本地 NEU 与 GC10 数据，数据目录不提交到 Git。
3. 先运行 `python -B -m scripts.handoff.verify` 做交接自检。
4. 需要复现实验时只从冻结协议和 direct 入口开始，不把候选失败结果当成新主方法。

输入文件可用 `python -B scripts/handoff/verify_data.py --strict-extra` 逐文件核验。本次完整源文件自检仍有一个仓库既有问题。`python -B -m scripts.handoff.verify --full` 在 `.gitignore` 散列与活动清单不一致处停止。该文件未被修改，问题已记录在最新阶段结论中。
