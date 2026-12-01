# 保留元件数的精度复验

从项目根目录运行，使用 `fourier_benchmark/run/environment.json` 所列 Python/CUDA 环境和第一阶段归档。

```powershell
python -B -u fourier_benchmark/accuracy/memory_safe.py
# 单独重建审计报告：python -B fourier_benchmark/accuracy/report.py
```

`results/protocol.json` 固定设计波长、输入、搜索预算和门槛。架构保持原窄带 8 个、全可见光 12 个实体薄元件。N0/N2 和 V1/V2 分别在同一 3 × 3 搜索网上选优，N1 直接复验解析补偿。训练仅使用四种原输入。新双频输入的常数见 `protocol.py`；训练程序必须完成全部候选冻结，才会生成盲测指标。两种盲测亦在原处方上逐波长计算，以取得同题基线。

`results/power/` 中的 NPZ 按处方、程序指纹、波长、网格和输入集区分。`power` 是相机各像素功率占入射功率的分数；`trace` 记录全带第 10、11 面后的相对功率。原始图按批原子保存，中断后使用相同命令继续。候选的全扫描为六个既有输入加两个新输入，原六个输入的生产工况共 2,154 项，新输入 718 项。加密、扩窗和设计工况另计。

`initial_N1/` 保留首次启动的协议和数据。在任何候选搜索或盲测评分之前，将全可见光的焦度变量从首片更正为第二段中继出射镜。44 个已算的 N1 波长点维持完全相同的处方、采样和传播程序，经处方/指纹核对后重存入正式实验。更正对 N1 无影响。各轮输出独立于 `fourier_benchmark/run/`。

`results/metrics.csv` 和 `checks.csv` 在候选完成时更新。完整性以 `complete.json` 和报告脚本的覆盖及原始图审计为准。角谱用原程序相同的周期 FFT 计算，各自独立改变采样和窗宽进行稳定性复核。一个“未稳定”判断保留该组测量，不当作达标。

附加诊断：运行 `python -B fourier_benchmark/accuracy/extra_narrow.py`，对 N1/N2 在首次未稳定的窄带工况继续加密到每 PB 像素 6 点，输出 results/补充加密.md 和 extra_narrow.csv。预登记复核结果保持不变。
