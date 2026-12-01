# 固定光路的傅里叶功率谱测试

在本项目的 `fourier_benchmark` 目录运行以下命令。结果写入 `run`。归档处方与优化器从上一级项目的 `output/宽带计算汇报_20261201` 只读导入。单独复制本目录时自动使用 `baseline` 中逐字节相同的三份文件。环境版本见 `run/environment.json`。本次使用 Python 3.13、NumPy、SciPy、CUDA PyTorch 和 Matplotlib。GPU 大网格占用以 `run/manifest.csv` 的实测为准。

```powershell
# 仅首次准备外部直接积分代码时执行
git clone https://github.com/ebezzam/waveprop.git vendor/waveprop
git -C vendor/waveprop checkout --detach 84c3e7dd50c7193e4c069a7581740ecbf33a3167
```

```powershell
python -B prepare.py
python -B protocol.py
python -B design_checks.py
python -B figures.py
python -B sweep.py fresnel
python -B sweep.py main
python -B sweep.py candidates
python -B verify.py fresnel main
python -B verify.py fresnel candidates
python -B verify.py asm main
python -B verify.py asm candidates
python -B report.py
python -B audit.py
```

初次运行按上述顺序进行，各命令应以退出码 0 结束。中断后重跑相应 `sweep.py` 或 `verify.py` 命令即可。计算按处方、波长、方法和网格原子保存，六张相机图全部写完后才接受该断点。`report.py` 会读取预期断点、核验元数据、导出指标并记录哈希。修改协议、源码或模型后应在新的输出目录重算，避免沿用旧断点。`python -B audit.py` 逐项复查最终的哈希和主工况覆盖数。

`metrics.csv` 的生产网格和复核网格分行记录。主扫描筛选 `design=archive, method=asm, grid=production`，应得到 882 行。各文件共同使用 `protocol.json` 中的输入顺序。数组单位为每个像素接收到的输入功率分数。逐输入的参考值见 `run/reference.npy`。

```python
import csv
from pathlib import Path
import numpy as np
root = Path('run')
with (root/'metrics.csv').open(encoding='utf-8-sig') as f:
    row = next(r for r in csv.DictReader(f) if r['method']=='asm' and r['input']=='dual')
i = int(row['array_index'])
reference = np.load(root/'reference.npy')[i]
with np.load(root/row['raw_file']) as raw:
    measured = raw['power'][i].astype(float)
print(np.linalg.norm(measured-reference)/np.linalg.norm(reference), row['l2'])
```

## 下载 2026-12-01 的原始数据

[数据发布页](https://github.com/btr2309887446-code/rgb-doe-optics/releases/tag/fourier-benchmark-20261201) 的 ZIP 按测试阶段分组，各包可以独立解压。代码、报告、指标和图片随本分支提供。从项目根目录执行以下 PowerShell 命令可下载全部数组、核对各包的 SHA-256 并恢复指标表所引用的相对路径。

```powershell
$archives = Import-Csv fourier_benchmark/archives-sha256.csv
gh release download fourier-benchmark-20261201 --repo btr2309887446-code/rgb-doe-optics --pattern '*.zip' --dir fourier-downloads
if ($LASTEXITCODE) { throw '下载未完成' }
foreach ($part in $archives) {
    $file = Join-Path fourier-downloads $part.archive
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $part.sha256) { throw "校验失败：$file" }
    Expand-Archive -LiteralPath $file -DestinationPath . -Force
}
```

`arrays-manifest.csv` 逐文件列出相对路径、字节数、SHA-256 和所属下载包。红端联合优化结果见[最终测试报告](red_joint/测试报告.md)，两个波段的首轮测试见[归档报告](run/测试报告.md)。
