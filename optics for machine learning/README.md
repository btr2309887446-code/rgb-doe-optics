# optics for machine learning

分段干涉训练从随机相位开始，通过模拟相机测量更新三片 DOE。单帧带噪分类在项目原测试集为 94.78%，外部书写者为 92.44%。[光路、训练对照与盲评报告](optical_adjoint/分段光路相位训练报告.md)

**新增非线性研究：** [元件与完整学习过程](nonlinear/光学元件与完整学习过程.md) · [非线性模拟结果](nonlinear/非线性模拟结果报告.md) · [非线性图表总览](nonlinear/非线性结果浏览.html)。独立复现使用 `run_nonlinear.ps1`。以下保留第一轮线性基线。

研究将超表面／DOE 用作机器学习计算与反馈学习器件。先读 [数学推导](数学可行性与实验方案.md)，再读 [模拟结果](模拟结果报告.md)，或双击 [结果浏览.html](结果浏览.html) 查看离线图表。

当前结果：模式强度反馈平均 85.65%；有限孔径强度反馈细网格 42.22%；均为十分类模拟，不是硬件实验或速度测量。原目录既有研究文件未修改。

在本目录执行：

```powershell
./run_reproduce.ps1
```

当前使用现有 Python 3.13、CPU PyTorch，依赖见 `requirements.txt` 和 `results/environment.json`。完整运行覆盖本文件夹同名结果；保留既有结果时请先复制文件夹。

单独运行：

```powershell
python src/optical_ml.py --stage checks
python src/optical_ml.py --stage modal
python src/optical_ml.py --stage spsa
python src/optical_ml.py --stage wave
python src/optical_ml.py --stage wave_spsa
python src/optical_ml.py --stage diagnostics
python src/make_report.py
python src/audit.py
```

诊断阶段需要先存在数字梯度与反馈模型。完整运行无需下载数据。报告生成与审计不重新训练。保存模型含 `theta` 和 `test_powers`，其中模式相位为弧度；波动参数为连续余弦基系数，不可直接充当纳米结构加工图。

复现前向传播：

```python
from pathlib import Path
import numpy as np
import torch
from src.optical_ml import Wave, data
root = Path('.')
x, y, split, _ = data()
model = Wave(sub=8, padding=3)
model.theta.data.copy_(torch.tensor(np.load(root/'results/wave_spsa_seed0/model.npz')['theta']))
with torch.no_grad():
    detector_power = model(x[split['test'][:4]])
    predicted = detector_power.argmax(1)
print(predicted)
```
