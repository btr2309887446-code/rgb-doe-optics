"""Render the evidence, including negative controls, without modifying any trained model."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE/"results"
B=R/"blind"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def pct(x):
    return f"{100*x:.2f}%"


def graph():
    fig=plt.figure(figsize=(8.4,6.2),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[1,1])
    for col,k in enumerate([8,24]):
        ax=fig.add_subplot(gs[0,col])
        t=np.load(R/f"fresh_{k}_true_0"/"theta.npy")[1]
        axis=(np.arange(256)+.5)/256
        basis=np.cos(np.pi*np.arange(k)[:,None]*axis)
        phase=np.angle(np.exp(1j*(basis.T@t@basis)))
        img=ax.imshow(phase,cmap="twilight_shifted",vmin=-np.pi,vmax=np.pi,extent=(-128,128,-128,128),origin="lower")
        ax.set_title(f"DOE 2, {k} × {k} coefficients")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        fig.colorbar(img,ax=ax,label="Wrapped phase (rad)",ticks=[-3,0,3])
    import zipfile,io
    with zipfile.ZipFile(R/"uci_optdigits.zip") as z:
        y=np.loadtxt(io.BytesIO(z.read("optdigits.tra")),delimiter=",",usecols=(64,),dtype=int)
    ax=fig.add_subplot(gs[1,:])
    for key,label,color in [("fresh_8_true","8 × 8","#8a572f"),("fresh_24_true","24 × 24","#165c83"),("fresh_24_shuffle","24 × 24, shuffled labels","#757575")]:
        ms=[]
        for s in range(3):
            with np.load(B/f"external_{key}_{s}.npz") as a:
                scores=a["expected_scores"]
            true=scores[np.arange(len(y)),y].copy()
            scores[np.arange(len(y)),y]=-np.inf
            ms.append(true-scores.max(1))
        vals=np.sort(np.concatenate(ms))
        ax.plot(vals,np.arange(1,len(vals)+1)*100/len(vals),label=label,color=color)
    ax.axvline(0,color="black",linestyle="--",linewidth=1)
    ax.set_xlabel("True-class contrast minus largest competing contrast")
    ax.set_ylabel("Cumulative fraction (%)")
    ax.set_title("External writers, 3,823 images per seed")
    ax.legend(loc="lower right")
    fig.savefig(HERE/"phase_and_margin.png",dpi=160)
    plt.close(fig)


def report():
    audit=read(B/"audit.json")
    lock=read(B/"locked.json")
    sample=read(R/"sampling.json")
    spsa=read(R/"feedback_phase_test.json")
    directions=read(R/"directions.json")
    confirm=read(R/"confirmation.json")
    phase=read(R/"phase_lock.json")
    rate=lambda rows:np.mean([r["test"]["noisy"] for r in rows])
    ext=audit["external"]["selected"]
    current=audit["project"]["selected"]
    lines=["# DOE 超过 90% 的验证与标签泄漏核查",
        f"三片 DOE、两片饱和吸收膜、固定二十区差分读出，单模型带噪测试准确率按三个种子等权平均。项目原划分 {pct(current['noisy'])}，外部书写者 {pct(ext['noisy'])}。推理只需要光强及固定的归一化差分。训练使用数字模型的相位梯度，成绩来自角谱仿真。",
        "## 成绩来自哪一项改变",
        "在每片 256 μm 方孔径上使用二维余弦相位基。每轴从 8 项改为 24 项后，最高余弦阶数从 7 提到 23，最短轴向相位基周期从约 73.1 μm 缩到 22.3 μm。三片屏的参数量从 192 到 1,728。薄屏乘以 exp(iφ)，在本平面保持光强，后续传播的干涉改变各探测区的功率分布。可饱和吸收片按原有强度依赖曲线调制透射。对每一类仍读取 (n₊−n₋)/(n₊+n₋+1)，推理取十个分数的最大者。",
        "数字训练以正确类的差分分数做交叉熵，同时惩罚探测损耗。正向采样泊松光子数，反向采用直通梯度估计。用于有监督优化的是训练标签。验证标签用于每十轮在预先设定的检查点中选择参数。各档均训练 180 轮，Adam 初始学习率 0.008，余弦退火至 0.0005，批大小 48。",
        "初次筛选的三个相位宽度共用此前数字训练的 8×8 解，新增系数初始化为零。验证集带噪准确率依次为 "+ "、".join(f"{k}×{k} {pct(v)}" for k,v in phase["means"].items())+"。根据验证集先锁定宽度，再对原测试集评分。下表另含全新随机初始化的等预算对照。",
        "| 训练与初始化 | 原 360 张 | 外部 3,823 张 | 外部无读出噪声 | 外部正确类分数领先量中位数 |",
        "|---|---:|---:|---:|---:|"]
    for f,label in [("fresh_8_true","8×8 随机初相位"),("fresh_24_true","24×24 随机初相位"),("selected","24×24 由已有数字模型初始化"),("fresh_24_shuffle","24×24 随机初相位，独立打乱训练及验证标签")]:
        a,b=audit["project"][f],audit["external"][f]
        lines.append(f"| {label} | {pct(a['noisy'])} | {pct(b['noisy'])} | {pct(b['ideal'])} | {b['median_margin']:+.3f} |")
    lines.extend(["","领先量取正确类分数减去最高错误类分数，在无读出噪声时大于零即判对。图上方是从随机相位训练后的第二片 DOE（种子 0），下方是全部外部样本和三个种子的领先量。",
        "![两种相位带宽与外部样本分类余量](phase_and_margin.png)",
        "## 保留探测反馈限制时的成绩",
        "初始相位和优化器影响达到的解。在选定的 24×24 架构上，普通 SPSA 每步以 4 个正负扰动方向更新全部 1,728 个系数。各模型 3,000 步、24 张/批，共 576,000 次训练曝光，选模曝光另计。",
        "| 初值与训练 | 原测试集带噪均值 |",
        "|---|---:|",
        f"| 随机初值，只用探测器反馈 | {pct(rate([v for v in spsa if v['start']=='cold']))} |",
        f"| 已数字设计的相位，再用探测器反馈 | {pct(rate([v for v in spsa if v['start']=='digital']))} |",
        ""])
    pair=audit["external"]["paired_expected"][0]
    lines.insert(lines.index("## 保留探测反馈限制时的成绩"),
                 f"在 3,823 张外部图像上逐张对照（种子 0、期望光强），由 8×8 换成 24×24 后，"
                 f"{pair['corrected']} 张从错判变成正确，{pair['regressed']} 张从正确变成错判。"
                 "两组都从同一低阶随机相位开始，高阶系数初值为零，训练批次顺序、轮数、学习率、光子预算与选模规则相同。")
    d=next(v for v in directions if v["mode"]=="initial" and v["k"]==24)
    lines.extend([f"冻结初相位，在 6 个训练小批次各取 20 次四方向估计。与同一批次可微模型梯度的平均余弦为 {d['mean']['noisy']:.3f}（带计数噪声），{d['mean']['ideal']:.3f}（无计数噪声）。该诊断支持本配置下扰动估计方向噪声较大的解释，不能推出其他反馈算法的极限。",
        "## 数据、盲推理和抽样不确定性",
        "用原始 UCI CSV 重建数据。scikit-learn 的 1,797 张整表与 UCI 官方 tes 逐像素逐标签相同。训练/验证/原测试为 1,149/288/360。额外评估使用官方 tra 的 3,823 张，这部分来自另外 30 位书写者，原 1,797 张来自 13 位。新增模型均未在这 3,823 张上拟合或选参数。四个集合间检查了像素相同以及仅相差全局亮度倍数的重复图像，六对交集均为零。[UCI 数据说明](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)",
        "独立审计分三次进程调用。prepare 导出仅含 64 像素列的输入并锁定 12 份权重的 SHA-256；predict 独立建立角谱传播核、吸收、探测区与计数模型，只接收图像和锁定的系数，保存逐图预测及其摘要；score 核对预测摘要，再读取标签评分。原测试集在早期项目已用过。此为可检查的本机流程，哈希记录用于复核文件，不能替代第三方预注册或实物实验。",
        f"原测试集三种子成绩为 {', '.join(pct(v) for v in current['per_seed'])}，外部为 {', '.join(pct(v) for v in ext['per_seed'])}。独立实现对原测试端口功率的最大绝对复算误差为 {audit['selected_flux_replay_max_error']:.2e}。锁定模型的外部按图像 bootstrap 95% 区间为 {pct(ext['ci95'][0])} 至 {pct(ext['ci95'][1])}。每张图的 30 次泊松读出及三个种子先求平均，区间以图像为抽样单位，未估计书写者间聚类的不确定性。",
        "## 相位像素与采样复核",
        "| 相位模型 | 计算网格 | 原测试集带噪均值 |",
        "|---|---|---:|"])
    for pitch,sub in [(0,4),(0,8),(4,8),(8,8),(0,16)]:
        rows=[v for v in sample if v["pitch_um"]==pitch and v["sub"]==sub]
        text="连续相位" if not pitch else f"{pitch} μm 方像素、256 级相位"
        lines.append(f"| {text} | {32*sub}×{32*sub}（{len(rows)} 个种子）| {pct(np.mean([v['noisy'] for v in rows]))} |")
    lines.extend(["","有限像素按像素中心取相位、就近量化、面内分段常数。各像素填充率取 100%，没有加入驱动串扰、像素间隙、相位标定误差、装调偏差和材料实测误差。",
        "## 输出端改造对照",
        f"冻结旧版反馈训练的 DOE，对全输出面分箱后用电子逻辑回归识别，原测试集 {pct(confirm['hybrid']['project']['noisy'])}、外部 {pct(confirm['hybrid']['external']['noisy'])}。它使用可学习的电子分类器，上文的 24×24 相位结果使用固定差分公式。",
        "另测了把功率分送到十个类端口的理想无源读出。把电子权重直接平移、缩放成非负分光权重时，端口强度差很小，散粒噪声会淹没差分。直接针对光子计数训练分光权重后，原测试准确率提高，但仍未达到 90%。完整指标分别保存在 routers_test.json 和 feedback_test.json。",
        "## 复现与原始记录",
        "在 accuracy90 目录运行 run_validation.ps1，依赖上轮 readout_optimization 的已保存初始模型。confirm.py 首次从 UCI 下载归档并核验 SHA-256。主实验使用单个模型对每图的一次曝光给出预测；报告的平均是对多个种子和噪声重复的统计，没有对同一图做投票再报准确率。",
        "[冻结权重及输入清单](results/blind/locked.json) · [逐文件预测摘要](results/blind/predictions_sealed.json) · [盲评分与对照数据](results/blind/audit.json) · [验证选模原始记录](results/phase_lock.json) · [反馈训练记录](results/feedback_phase_lock.json)"])
    # Keep tables contiguous, separate prose blocks.
    out=""
    for line in lines:
        out+=line+("\n" if line.startswith("|") else "\n\n")
    (HERE/"90%准确率核验.md").write_text(out,encoding="utf8")
    graph()

if __name__=="__main__":
    report()

