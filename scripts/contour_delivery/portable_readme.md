# 钢材表面缺陷检测 · 本地推理包

包含两库各三个全类别最佳检测器、对应的四侧剖面网络、位置与质量树、推理源码和可选的 CPU 计算核源码。权重为数值数组。本包不含原图、标签、训练教师、优化器、Python 环境和编译好的二进制库。保留本地科研使用。

**默认用 42 演示。** 42、43、44 三份模型各自独立运行，论文报告三次指标的算术均值，程序不会集成三个模型。两个数据集使用各自独立训练的模型，类别顺序见各份 manifest.json。

## 最短调用

在解压后的 steel_inference 目录内运行。使用已经具备环境清单所列依赖的 Python。原图输入为 uint8、三通道 BGR。NEU 图像高 200、宽 200，GC10 图像高 1,000、宽 2,048。模型前处理采用这两种固定分辨率。

```python
from models.contour_runtime import Detector
import cv2
import numpy as np

m = Detector("runs/contour_packages/neu_s42_best", device="cpu")
im = cv2.imdecode(np.fromfile("input.jpg", np.uint8), cv2.IMREAD_COLOR)
boxes = m.predict([im], threshold=0.25)[0]
for left, top, right, bottom, score, cls in boxes:
    print(m.names[int(cls)], score, left, top, right, bottom)
```

每批 1 至 8 张。输出为每张图的 N × 6 数组，前四列是原图像素坐标，按有效区域裁剪，随后为分值与从 0 开始的类别编号。分值用于排序，未经概率校准评估。代码中的 0.25 用于演示。正式复评采用 0.001 的原始候选下限、完整排序以及检测器坐标。用 0.25 筛选可能丢失原有命中。

## 交互演示

将合法的本地开发图按对应名称放入 data/neu/images/train、data/neu/images/val、data/gc10/images/train 或 data/gc10/images/valid。输入为小写 .jpg 文件，文件不随包分发。以下命令按固定随机顺序选取图片，支持 `--image 文件名.jpg` 指定单张图。打开运行后打印的 index.html 即可调节阈值、显示或隐藏预测框。原始检测保存在同目录 detections.json。

```powershell
python -B -m scripts.contour_delivery.demo neu --part val --count 4 --device cpu
python -B -m scripts.contour_delivery.demo gc10 --part valid --count 4 --device cuda:0
```

## 可选的本机优化

默认实现只使用 Python 依赖。可在具备本地 x64 g++ 的环境中运行 `python -B -m scripts.contour_delivery.compile_cpu`，然后从 `models.contour_fast.runtime` 导入 `FastDetector`，调用参数与 Detector 一致。已有 CUDA 时可以传入 `graph_batch=1` 固定捕获单图前向。单实例需要串行调用。不附带任何预编译 DLL，请在自己的运行环境核对数值。优化方法包含本机 OpenCV 的插值行为，换平台或版本可能导致数值差异。

## 追溯

环境版本见 environment.json。文件摘要见 SHA256.json。若希望在无数据环境先检查包内的数值文件和模型结构，可在根目录运行 `python -B check.py`，完成六份权重的 CPU 加载及空白数组前向。该检查不评估检测成绩。

这些模型经过开发验证，尚无独立测试结论。GC10 的焊缝线是工艺标记。真实缺陷、非重复来源和生产条件下的风险需另行评估。
