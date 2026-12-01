"""Generate the report from independent replay checks and per-seed records."""
from audit import run_audit
from readouts import HERE, OUT, load_json, np, prediction


def pct(x):
    return f"{100*x:.2f}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"]*len(header)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def report():
    audit = run_audit()
    gate = load_json(OUT/"digital_decision.json")
    lock = load_json(OUT/"locked_decision.json")
    tests = load_json(OUT/"test.json")
    archive = load_json(OUT/"archive_baseline.json")
    primary = [t for t in tests if t["grid"]==128]
    runs = {}
    for path in sorted(OUT.glob("*_*/metrics.json")):
        row = load_json(path)
        runs.setdefault(f"{row['group']}_{row['method']}",[]).append(row)

    def mean(group, key):
        return np.mean([r["validation"][key] for r in runs[group]])

    winner, baseline = lock["winner"],lock["baseline"]
    ten = gate["ten"]+"_adam"
    delta = 100*(mean("C_adam","noisy")-mean(ten,"noisy"))
    ratio = mean("C_adam","efficiency")/mean(ten,"efficiency")
    final_ratio = mean(winner,"efficiency")/mean(baseline,"efficiency")
    test_mean = np.mean([t["noisy"] for t in primary])
    outcome = "达到" if lock["passed"] else "未达到"
    blocks = ["# DOE 十分类读出与分组反馈实验",
        f"在三片相位 DOE 和两片可饱和吸收器的有限孔径模型中，按验证集选定 {winner}。"
        f"带散粒噪声的平均验证准确率为 {pct(lock['accuracy'])}，同预算十区对照 {baseline} 为 "
        f"{pct(lock['baseline_accuracy'])}，差值 {100*lock['gain']:+.2f} 个百分点。"
        f"入选方案的探测效率为对照的 {pct(final_ratio)}，{outcome}预设联合门槛。"
        f"锁定方案后，三个种子在原有 360 张测试图上的带噪平均准确率为 {pct(test_mean)}。",
        "## 实验条件",
        "沿用 Optdigits 固定分层划分（训练 1,149，验证 288，测试 360），种子为 0、1、2。"
        "采用 532 nm 标量角谱传播，三段各 3 mm，方孔径边长 256 μm，192 个可训练相位系数。"
        "主臂输入 64 μW，积分 10 μs，输出计数尺度约 171,402 光子/单位输入。"
        "训练使用 64×64 孔径网格，验证和测试复算用 128×128，FFT 各边零填充至三倍。"
        "每个种子对固定图像独立模拟 30 次泊松读出，再对种子等权平均。三个种子共享同一组图像。",
        "## 冻结归档模型的读出对照",
        table(["相位参数","最亮区域","固定增益","电子逻辑回归"],[
            [label,*[pct(np.mean([r[k] if k!='calibrated' else r[k]['ideal'] for r in archive if r['weights']==w]))
            for k in ['raw','calibrated','logistic']]] for w,label in [('theta','已训练'),('initial_theta','原始随机初值')]]),
        "此表使用期望光强和验证集。各端口增益由训练集拟合，判断为 argmax(gₖPₖ)。"
        "逻辑回归用标准化后的十区功率占比，C=1，仅作光电混合读出对照。",
        "## 数字训练筛选",
        "A 沿用原端口交叉熵。B 对十个功率占比乘 10 后做 softmax 交叉熵。A、B 均在训练结束后标定增益。"
        "C 把每个 32×32 μm 区域沿 x 平分，取本区左半和另一行同列右半配对，"
        "对 (n₊−n₋)/(n₊+n₋+1) 乘 10 后做 softmax 交叉熵。三组探测总面积相同，损失均含 −0.1 log η。"
        "Adam 每种子训练 100 轮，学习率 0.025，批大小 48，每 5 轮比较验证损失并保留最低点。",
        f"C 相对最佳十区 {ten} 的带噪验证差值为 {delta:+.2f} 个百分点，效率比 {pct(ratio)}。"
        f"预设差分入选门槛为 +3 个百分点且效率比至少 80%，据此选择 {gate['chosen']} 进入反馈训练。",
        "## 逐组验证结果",
        "SPSA 只读取带散粒噪声的端口功率。普通版一次扰动全部参数，分组版逐步循环三层，"
        "每层单独累计动量和更新次数。两种方法都从原始随机相位开始，每 100 步按带噪验证损失选检查点。"
        "反馈模型的增益标定每张训练图使用一次带噪读数，数字模型的增益标定使用期望光强。",
        table(["组别","种子 0 带噪","种子 1 带噪","种子 2 带噪","平均带噪","平均无噪声","平均探测效率"],[
            [k,*[pct(r['validation']['noisy']) for r in rows],pct(mean(k,'noisy')),pct(mean(k,'ideal')),pct(mean(k,'efficiency'))]
            for k,rows in runs.items()]),
        "最终验收要求验证准确率至少 60%、相对同预算十区对照提高至少 5 个百分点、效率保留至少 80%。"
        "在满足效率条件的反馈方案中按带噪验证准确率选优。所有门槛均在查看测试结果之前使用。",
        "## 测试集与网格敏感性",
        table(["种子","孔径网格","期望光强准确率","带噪准确率","读出间标准差（百分点）","探测效率"],[
            [t["seed"],t["grid"],pct(t["ideal"]),pct(t["noisy"]),f"{100*t['noise_sd']:.2f}",pct(t["efficiency"])] for t in tests]),
        "下表为 128 网格、期望光强下的测试混淆矩阵，行为真值，列为预测。"
        "逐种子带噪混淆矩阵（30 次计数之和）及 256 网格矩阵见 [测试指标](results/test.json)。"]
    active = gate["chosen"]
    ordinary = active + "_spsa"
    grouped = active + "_grouped"
    change = 100*(mean(grouped,"noisy") - mean(ordinary,"noisy"))
    attribution = f"固定 {active} 读出，分层扰动相对全部参数同时扰动的平均准确率差为 {change:+.2f} 个百分点。"
    if active == "C":
        readout_change = 100*(mean(ordinary,"noisy") - mean(baseline,"noisy"))
        attribution = (f"固定普通 SPSA，C 差分读出相对带增益的十区对照改变 {readout_change:+.2f} 个百分点。"
                       + attribution)
    blocks.insert(blocks.index("## 测试集与网格敏感性"),attribution)
    folder=OUT/f"{winner}_0"
    p4=np.load(folder/"test_powers_128.npy")
    p8=np.load(folder/"test_powers_256.npy")
    norm4=p4/p4.sum(-1,keepdims=True)
    norm8=p8/p8.sum(-1,keepdims=True)
    gain=np.load(folder/"model.npz")["gain"]
    g=winner.split("_")[0]
    changed=int(np.sum(prediction(g,p4,gain)!=prediction(g,p8,gain)))
    blocks.append(f"种子 0 从 128 细化到 256 后，期望光强预测改变 {changed}/360；逐样本归一化端口功率 L1 差的均值为 {np.abs(norm4-norm8).sum(1).mean():.5f}。")
    for t in primary:
        blocks.extend([f"### 种子 {t['seed']}",table(["真值＼预测",*map(str,range(10))],
                  [[i,*row] for i,row in enumerate(t['confusion'])])])
    blocks.extend(["## 计算与曝光预算",
        "每次反馈训练使用 3,000 步、每步 4 对正负扰动、每种设置 24 张图像，即 24,000 种训练设置和 "
        "576,000 次训练曝光。下表按单种子列出各类读数，数字训练无需实体曝光。"
        "验证和测试的 30 次评价读出由保存的期望功率模拟；数字模型的标定栏是使用的训练图数。",
        table(["组别","训练曝光","训练网格选模曝光","增益标定样本","细网格验证等效读出","种子 0/1/2 选模步数"],[
            [k,rows[0]["training_exposures"],rows[0]["checkpoint_val_exposures"],rows[0]["calibration_exposures"],
             rows[0]["fine_val_exposures"]," / ".join(str(r["selected"]) for r in rows)] for k,rows in runs.items()]),
        "最终测试每个种子每种网格等效 10,800 次读出。薄膜参数沿用归档的名义透射模型。"
        "原测试集曾在此前实验中使用，本轮在锁定决策后进行测试。",
        "## 方法来源与复现",
        "差分探测参考 [Li 等的衍射分类器](https://arxiv.org/abs/1906.03417)，分组扰动参考 [Hashiguchi 等的原位训练](https://doi.org/10.1587/nolta.2026NHP0017)。本实验固定左右半区跨行配对，并按 DOE 层划分参数组。",
        "在当前目录运行 ./run_experiment.ps1。已有完整种子可复用，中断的种子从初始参数重跑。"
        "只复核保存结果和再生成报告可运行 python report.py。归档 ZIP 从仓库根目录直接读取。",
        f"独立前向复核覆盖 {audit['runs']} 次训练，并复核测试网格。原传播实现与本轮批量传播在抽查端口上的"
        f"最大归一化功率绝对差为 {audit['max_power_error']:.2e}。"
        "同时核对了初始参数、选模、混淆矩阵、曝光预算以及最终决策。"
        "每个种子的参数、增益、验证端口功率和选模历史见 [结果目录](results/)。"
        "运行环境、配置和源文件摘要见 [配置](results/config.json)。"])
    (HERE/"实验报告.md").write_text("\n\n".join(blocks)+"\n",encoding="utf8")
    print(audit)


if __name__=="__main__":
    report()

