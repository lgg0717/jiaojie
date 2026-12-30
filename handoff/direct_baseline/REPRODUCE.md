# Direct 复现步骤

仓库已经包含复现所需的 NEU 和 GC10 图像与标签，以及 direct 初始化权重 `weights/yolo11n.pt`。数据只包含 NEU 的 `train/val` 和 GC10 的 `train/valid`，没有测试集或 CR7。

## 1. 克隆和环境

```powershell
git clone https://github.com/lgg0717/jiaojie.git
cd jiaojie
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r handoff/direct_baseline/torch-cu128-requirements.txt
.\.venv\Scripts\python.exe -m pip install -r handoff/direct_baseline/environment.lock.txt
```

`environment.lock.txt` 记录了当前电脑的 Python、Ultralytics 和完整 pip 包版本。`torch-cu128-requirements.txt` 使用公开 PyTorch wheel 索引，避免依赖原电脑的本地路径。GPU 运行需要安装与显卡驱动匹配的 CUDA PyTorch 构建。没有 NVIDIA GPU 时可把第一条命令换成对应平台的 PyTorch 安装命令，协议和数据核验仍然适用。

## 2. 输入核验

```powershell
.\.venv\Scripts\python.exe -B scripts/handoff/verify_data.py --strict-extra
.\.venv\Scripts\python.exe -B -m scripts.handoff.verify
```

第一条命令会逐文件核对 7,020 个图像/标签文件和 `weights/yolo11n.pt` 的大小与 SHA-256。第二条命令核对仓库源文件和冻结清单。

## 3. 冻结协议

训练和评估入口继续使用 `configs/steel.yaml`、`configs/protocol/r0_five_seed.yaml` 以及 `models/direct.py`。不要使用 `data` 之外的外部数据，也不要把验证集改成测试集。当前冻结指标和来源见 `handoff/direct_baseline/metrics.json` 与 `reports/steel_v7/snapshots/final3/results.json`。

训练运行输出仍建议写入本地 `runs/`，不纳入版本库。相同代码、数据、初始权重和协议可以重新训练 direct。GPU、驱动和 PyTorch 构建不同可能造成最后小数位差异，复现时应以协议和逐文件核验为准。
