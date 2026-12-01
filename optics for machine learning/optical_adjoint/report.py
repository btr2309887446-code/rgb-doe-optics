"""Build the Chinese lab report from sealed results and check data and exposure accounting."""
import io
import zipfile
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from bench import OUT,HERE,load_json,save_json
from blind import AUDIT,BLIND,digest,ARCHIVE_SHA
from figures import layout,results


def percent(x):
    return f"{100*x:.2f}%"


def audit():
    lock=load_json(AUDIT/"lock.json")
    final=load_json(AUDIT/"final_lock.json")
    seal=load_json(AUDIT/"seal.json")
    assert final["base_lock"]==seal["lock_sha"]==digest(AUDIT/"lock.json")
    assert seal["final_sha"]==digest(AUDIT/"final_lock.json")
    for model in final["models"].values():
        assert digest(OUT/model["path"])==model["sha"]
    for f,h in seal["files"].items():
        assert digest(AUDIT/f)==h
    archive=BLIND.parent/"uci_optdigits.zip"
    assert digest(archive)==ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        data=[np.loadtxt(io.BytesIO(z.read("optdigits."+s)),dtype=np.uint8,delimiter=",") for s in ["tes","tra"]]
    old,ext=data
    sk=load_digits()
    np.testing.assert_array_equal(old,np.c_[sk.data,sk.target])
    ids=np.arange(len(old))
    tr,te=train_test_split(ids,test_size=.2,stratify=old[:,-1],random_state=42)
    tr,va=train_test_split(tr,test_size=.2,stratify=old[tr,-1],random_state=43)
    np.testing.assert_array_equal(te,np.load(BLIND/"project_ids.npy"))
    blocks=[old[tr,:64],old[va,:64],old[te,:64],ext[:,:64]]
    for name,block in zip(["project","external"],blocks[-2:]):
        np.testing.assert_array_equal(block,np.load(BLIND/f"{name}_images.npy"))
    seen=set()
    for a in blocks:
        canonical=set(map(bytes,(a//np.gcd.reduce(a,axis=1)[:,None]).astype("uint8")))
        assert not (seen & canonical)
        seen.update(canonical)
    accounts={}
    for h in OUT.glob("*/history.json"):
        row=load_json(h)
        c=row["training_ledger"]
        samples=1149*row["epoch"]
        assert c==dict(main=25*samples,reverse=12*samples,reference=36*samples,frames=37*samples)
        assert row["validation_ledger"]["frames"]==len(row["history"])*30*288
        accounts[h.parent.name]=dict(**c,updates=24*row["epoch"],main_joule=c["main"]*6.4e-10,
                reverse_joule=c["reverse"]*6.4e-10,reference_joule=c["reference"]*6.4e-10,
                validation_frames=row["validation_ledger"]["frames"],simulation_seconds=row["elapsed_seconds"])
    save_json(OUT/"accounts.json",accounts)
    import platform, torch, scipy, sklearn
    save_json(OUT/"environment.json",dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                report_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",numpy=np.__version__,
                training_host_gpu_observed="NVIDIA GeForce RTX 5060 Ti",scipy=scipy.__version__,sklearn=sklearn.__version__,dependencies={str(p.relative_to(HERE.parent)):digest(p)
                for p in [HERE.parent/"src"/"optical_ml.py",HERE.parent/"src"/"nonlinear_ml.py",
                HERE.parent/"readout_optimization"/"readouts.py",HERE.parent/"accuracy90"/"blind_audit.py"]}))
    return accounts


def main():
    acc=audit()
    layout()
    results()
    scores=load_json(AUDIT/"score.json")
    cal=load_json(OUT/"calibration.json")
    inst=load_json(OUT/"instrument.json")
    lr=load_json(OUT/"pilot.json")["lr"]
    def hist(mode,seed=0):
        return load_json(OUT/f"{mode}_{seed}_{lr:g}"/"history.json")
    def summary(name,which):
        return percent(scores[name][which]["accuracy"])
    a=[]
    p=a.append
    p("# 用分段光路测量相位更新方向")
    p(f"从随机相位出发，三片 DOE、两片饱和吸收膜、固定差分读出。粗网格训练和 2 µm 细网格对照完成后，按验证成绩保留权重。项目 360 张为 {summary('project','fine_paired')}，另 30 位书写者的 3,823 张为 {summary('external','fine_paired')}。结果来自带光子计数噪声的角谱仿真。")
    p("## 一次分类曝光的准确率")
    table=["| 训练方法 | 项目原测试 | 外部书写者 | 外部三个种子分别 |","|---|---:|---:|---|"]
    for key,title in [("budget","干涉更新，575,757 帧"),("paired","4 µm 采样，验证选模"),("shuffled","4 µm 采样，反向场错配"),
                      ("fine_paired","追加 2 µm 采样，验证选模"),("fine_shuffled","相同追加预算，反向场错配")]:
        table.append(f"| {title} | {summary('project',key)} | {summary('external',key)} | "+ "、".join(map(percent,scores["external"][key]["per_seed"]))+" |")
    p("\n".join(table))
    kept=[hist("fine_paired",s)["best_epoch"] for s in range(3)]
    p("细网格阶段选中的轮数（种子 0/1/2）为 "+" / ".join(map(str,kept))+"。第 0 轮表示沿用粗训得到的相位。")
    ci=[scores[k]["fine_paired"]["ci_by_image"] for k in ["project","external"]]
    p("按图像重抽样的 95% 区间依次为 "+" 和 ".join(f"{percent(lo)}–{percent(hi)}" for lo,hi in ci)+"。每个模型、每张图独立采样 30 次，每次均单帧判定，再对次数和三个种子等权平均。区间反映图像抽样，未估计跨书写者或硬件批次的不确定性。")
    old=load_json(HERE.parent/"accuracy90"/"results"/"feedback_phase_test.json")
    spsa=np.mean([r["test"]["noisy"] for r in old if r["start"]=="cold"])
    p(f"旧版从随机初值做四方向 SPSA，用 576,000 次曝光在原测试集达到 {percent(spsa)}。本次在同一划分、最接近且不超过预算的完整更新点达到 {summary('project','budget')}，余 243 帧。旧方法只观测总损失变化，干涉方法多用了参考光、多个成像平面及反向注入，曝光数相近但设备和光能不同。旧版采用数字梯度的结果单列在 [原始报告](../accuracy90/90%准确率核验.md)。")
    p("## 光路与电子控制器各做了什么")
    p("![光路与采集顺序](optical_path.png)")
    p("532 nm，方孔径 256 µm，三段各 3 mm。DOE 为 64×64 个宽 4 µm、填充率 100% 的相位像素，每片由 24×24 个余弦系数驱动。初始仅低八阶系数取随机数。三片共更新 1,728 个系数。粗、细网格都对同一块 4 µm 像素保持常相位。输入为 8×8 灰度的平方根，归一总光功率。")
    p("1. 写入输入和三片相位。用可切换的共轭面中继依次成像三片 DOE 后方、两片薄膜前方和输出面。各平面用 50:50 合束器与已知平面参考光叠加，采集参考相位为 0、π/2、π、3π/2 的四帧。对相对两帧做差，分别得到场的实部和虚部。再独立曝光一次，得到固定 20 区的光子计数。")
    p("2. 每类用 (n₊−n₋)/(n₊+n₋+1) 读分。训练使用十倍差分分数的交叉熵，附加 −0.1 log η 的收光效率项。由训练标签、计数和测得的输出复场生成复误差 q。归一化后以相位共轭方式送入末段，在返回端测四帧，复原方向并恢复已知增益。逐段重复，反向束绕开吸收膜，电子端根据同平面测得的场和标定曲线计算薄膜的局部导数。")
    p("3. 在每片 DOE 上，将正向出射场 A 和反向得到的误差 q 配对。局部相位梯度为 −2 Im(q* A)，星号表示复共轭。相位偏一点会让场沿 iA 改变，和 q 的重叠给出损失的一阶改变量。将每个像素的贡献相加并投影到余弦基，用 Adam 沿下降方向更新。推理仅需一次输入、一次固定 ROI 强度曝光与取最大差分分数。")
    p("电子处理恢复复场、准备误差光、计算薄膜局部导数、更新系数。跨平面信息由仿真光路正向或互易返回传递。控制器没有调用传播算子、自动微分或加载以前数字训练的相位。薄膜幅透射 a(r) 随局部归一场强 r=|u|² 变化，反向局部计算为 a q + 2a′u Re(u* q)。在模拟的 80 个照度点分别做入射、透射光度测量，各累加 32 帧，拟合透射曲线的三个参数为 %.6f、%.6f、%.2f W/m²。该标定使用给定的薄膜模型，未测真实材料。"%tuple(cal["film"]))
    p("## 用实测损失变化核查方向")
    ct=["| 光路 | 无噪相对误差 | 带噪方向余弦 | 单步损失下降 |","|---|---:|---:|---:|"]
    for label,ideal,noisy in zip(["单片线性","三片线性","三片与两层吸收膜"],cal["checks"][:3],[r for r in cal["checks"] if r["noise"] and not r["wrong_pair"]][-3:]):
        ct.append(f"| {label} | {percent(ideal['relative_error'])} | {noisy['cosine']:.3f} | {percent(noisy['lower_fraction'])} |")
    p("\n".join(ct))
    p("在训练图上，先固定 32 个单位扰动方向。每个方向分别用正、负扰动重新曝光，按实际读出的损失作中心差分，与干涉法的方向导数比较。含散粒噪声的差分基准在每个扰动点平均 2,048 次曝光；用于训练的干涉帧各只拍一次。无噪探针步长 0.0025，带噪探针 0.0125。")
    p("![测得的梯度与独立损失差分](gradient_vs_difference.png)")
    f=load_json(OUT/"fine_direction.json")["rows"]
    p(f"另取互不重叠的十批训练图。正确配对的平均梯度余弦 {np.mean(inst['batches']['paired']['cosine']):.3f}，错配 {np.mean(inst['batches']['shuffled']['cosine']):.3f}，参照为无噪全梯度。固定归一相位步长 0.08，平均损失下降量分别为 {np.mean(inst['batches']['paired']['loss_decrease']):.3f} 和 {np.mean(inst['batches']['shuffled']['loss_decrease']):.3f}。错配保留公共场结构和监督信号，仍能学到部分分类；等预算完整训练给出了对应成绩。在 2 µm 网格另测 32 个方向，无噪相对误差 {percent(f[0]['relative_error'])}、带噪余弦 {f[1]['cosine']:.3f}。非对称场坐标、π/2 符号、3.7 倍输入增益和互易重叠均做了独立检查。[仪器检查记录](results/instrument.json)")
    p("## 训练选择和曝光")
    p(f"前 30 轮只用种子 0 在 0.004 和 0.008 间选初始学习率，按验证成绩选择 {lr:g}。批量 48，末批 45。粗网格每 10 轮验证，最多 180 轮，连续 30 轮无新高停止。各错配模型使用同种子的同一数据顺序、随机初值和总轮数，每层循环移动一位返回场及其增益。细网格从各自验证最佳相位继续，所有模型用 0.0005 再跑 20 轮，每五轮验证，可保留起点。所有测试均在独立的 128×128 传播计算中进行。")
    tab=["| 种子 | 首次验证 ≥90% 的轮数 / 训练曝光 | 粗训最佳 / 停止轮 | 细训选中轮 | 两阶段实际训练曝光 | 验证曝光 | 两阶段仿真用时 |","|---|---:|---:|---:|---:|---:|---:|"]
    for seed in range(3):
        h=hist("paired",seed)
        fine=hist("fine_paired",seed)
        first=next((r for r in h["history"] if r["accuracy"]>=.9),None)
        reached=f"{first['epoch']:.4g} / {first['frames']:,}" if first else "未达到"
        tab.append(f"| {seed} | {reached} | {h['best_epoch']} / {h['epoch']} | {fine['best_epoch']} | {h['training_ledger']['frames']+fine['training_ledger']['frames']:,} | {h['validation_ledger']['frames']+fine['validation_ledger']['frames']:,} | {h['elapsed_seconds']+fine['elapsed_seconds']:.1f} s |")
    p("\n".join(tab))
    p("![正确配对和错配的验证成绩随累计训练曝光变化](accuracy_vs_frames.png)")
    p("实线是粗网格训练，虚线从验证选中的粗网格相位出发，横轴计入了寻找检查点的全部训练曝光。验证使用 288 张图，每个检查点 8,640 帧。两组模型都允许按验证成绩选模。")
    p("每样本顺序轮转共 37 次相机触发。前向重放 25 次，反向误差束 12 次，参考臂开启 36 次。每个样本配置三个逆向复场、九组四相参考设置；每次优化更新写三幅 DOE 相位图。名义 64 µW、10 µs，对应每次开启每臂 0.64 nJ，合计主光 16.00 nJ、反向 7.68 nJ、参考 23.04 nJ，即每训练样本 46.72 nJ 源端光能。干涉通道透过率 0.01，分类通道 0.0001。单样本纯积分时间 370 µs；若每帧另需 1 ms 进行切换和读出，单样本为 37.37 ms。实际中继切换、SLM 刷新和稳定时间均未测量。")
    cframes=sum(r["ledger"]["frames"] for r in cal["checks"] if r["noise"])
    p(f"所有训练组（含学习率试验、错配、扰动和细训）累计 {sum(r['frames'] for r in acc.values()):,} 次训练曝光，验证另用 {sum(r['validation_frames'] for r in acc.values()):,} 帧。主方向校准的含噪检查另用 {cframes:,} 个曝光当量，主要来自高精度差分基准；薄膜拟合按一轮标定计 5,120 帧。干涉法批量测梯度的日常训练成本与这些研发校验成本分列。[逐模型、逐光束账本](results/accounts.json)")
    p("## 扰动与网格核查")
    st=["| 种子 0 粗训条件 | 第 30 轮带噪验证 | 十批初始梯度平均余弦 |","|---|---:|---:|"]
    for name,label in [("paired","名义条件"),("drift","每步参考相位抖动 0.15 rad RMS"),("shift","反向像面横移 0.25 像素"),("read","干涉像素 / 分类通道加性读噪 5 个计数 RMS")]:
        h=hist(name)
        ep=next(r for r in h["history"] if r["epoch"]==30)
        st.append(f"| {label} | {percent(ep['accuracy'])} | {np.mean(inst['batches'][name]['cosine']):.3f} |")
    p("\n".join(st))
    p("每种扰动从同一随机初值独立训练，验证统一用名义分类相机，隔离扰动对训练方向的影响。0.25 像素平移按复场线性插值近似。")
    grid=load_json(OUT/"grid_convergence.json")
    p("锁定细训参数，在验证集保持同一相位像素和探测区几何，仅细分传播网格。128、192、256 网格的无噪准确率依次为 "+"、".join(percent(np.mean([r['accuracy'][str(n)] for r in grid])) for n in [128,192,256])+"。这些差异刻画数值采样敏感度。")
    p("## 防止标签和数字梯度混入")
    p("训练图 1,149 张，验证 288 张，原测试 360 张，同属 UCI 官方 tes 的 13 位书写者。另用官方 tra 的 30 位不同书写者共 3,823 张做外部评估。重新从原始归档逐行核对了标签与像素，四个集合间在忽略整图亮度倍数后两两零重复。学习率、检查点与细网格训练规则均在读取这轮测试成绩前确定。旧项目已用过这两个测试集合，独立性指本轮参数训练和选模隔离，以及外部组书写者独立。[UCI 数据说明](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)")
    p("先记录各模型权重的 SHA-256；独立进程只读取图像和冻结相位，用另一份传播实现输出每一次单帧预测并封存。评分进程再从核对过的 UCI 归档取标签。推理只有固定探测区域、差分公式和最大分数，没有拟合电子分类头。[参数清单](results/blind/final_lock.json) · [预测封存](results/blind/seal.json) · [分种子盲评](results/blind/score.json)")
    p("## 从仿真到光台")
    p("先用已知非对称复场标定物像方向和参考波相位，以弱照度到饱和附近的透射扫描获得每片薄膜的实际响应。用可切换中继逐面重放同一输入，测完一个面再切换；在共轭面用复振幅调制器产生归一的反向误差，按测得光功率校准注入增益。搭建顺序为单段线性、三段线性、加入两片膜。每级先重复方向差分校准，再开始更新 DOE。连续参考锁相、像面配准、复振幅编码器的效率、传感器满阱和 SLM 相位标定仍需台架测量。本实验假定可切换无额外损失的理想中继，未计墙插电耗。")
    p("Zhou 等直接讨论自由空间衍射网络中用互易与相位共轭测量正反向场，是本实现的主要依据。Pai 等在集成光子网络上实验测得干涉梯度。Spall 等用泵浦探测处理吸收体非线性；本项目选用分段测量与薄膜局部导数，器件要求不同。[Zhou 等，Photonics Research](https://doi.org/10.1364/PRJ.389553) · [Pai 等，Science](https://doi.org/10.1126/science.ade8450) · [Spall 等，作者论文](https://arxiv.org/abs/2308.05226)")
    p("复现入口为 [run.ps1](run.ps1)，沿用仓库的 PyTorch、scikit-learn 环境、已有原始 UCI 归档和已核验的图像数组。训练目录中保存随机数状态、Adam 状态及检查点，粗训可在同类设备上从最近的十轮检查点继续。原目录保存了本轮封存清单，完全重训应将本目录的 results 备份到另一位置后在空结果目录运行。")
    (HERE/"分段光路相位训练报告.md").write_text("\n\n".join(a)+"\n",encoding="utf8")


if __name__=="__main__":
    main()



