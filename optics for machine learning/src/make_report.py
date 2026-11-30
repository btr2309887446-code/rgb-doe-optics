"""Build offline Chinese results, figures and provenance from saved experiments."""
from pathlib import Path
import json, hashlib, html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from optical_ml import Modal, Wave, torch, evaluate, data, save_json

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; FIG=R/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})

def read(name): return json.loads((R/name).read_text(encoding='utf-8'))
def metric(name): return read(name+'/metrics.json')
def figsave(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)
def pct(x): return f'{100*x:.2f}%'

def main():
    adam=[metric(f'modal_adam_seed{s}') for s in range(3)]
    spsa=[metric(f'modal_spsa_seed{s}') for s in range(3)]
    wave=metric('wave_adam_seed0'); ws=metric('wave_spsa_seed0')
    ref=read('wave_refinement.json'); sref=read('wave_spsa_refinement.json')
    wl=read('wave_wavelength.json'); robust=read('modal_robustness.json')
    base=read('electronic_baseline.json'); checks=read('checks.json')
    x,y,split,_=data()
    initial={}
    for name,model in [('modal',Modal()),('wave',Wave())]:
        initial[name]=evaluate(model,x[split['test']],y[split['test']])[0]
    a=np.array([r['test']['accuracy'] for r in adam]); s=np.array([r['test']['accuracy'] for r in spsa])
    summary=dict(modal_adam_mean=float(a.mean()),modal_adam_std=float(a.std()),
                 modal_spsa_mean=float(s.mean()),modal_spsa_std=float(s.std()),
                 wave_adam_coarse=wave['test']['accuracy'],wave_adam_refined=ref[-1]['accuracy'],
                 wave_spsa_coarse=ws['test']['accuracy'],wave_spsa_refined=sref[-1]['accuracy'],
                 initial=initial,electronic_accuracy=base['test_accuracy'])
    save_json(R/'summary.json',summary)

    fig,ax=plt.subplots(1,3,figsize=(15,4.2),layout='constrained')
    for k,group in enumerate([adam,spsa]):
        for seed,r in enumerate(group):
            h=r['history']; ax[k].plot([v['step'] for v in h],[v['val']['accuracy']*100 for v in h],label=f'Seed {seed}')
        ax[k].set(xlabel='Epoch' if k==0 else 'SPSA update',ylabel='Validation accuracy (%)',ylim=(0,100))
        ax[k].set_title(['Ideal modes: digital gradient','Ideal modes: intensity feedback'][k]); ax[k].legend()
    h=ws['history']; ax[2].plot([v['step'] for v in h],[v['train']['accuracy']*100 for v in h],label='Training')
    ax[2].plot([v['step'] for v in h],[v['val']['accuracy']*100 for v in h],label='Validation')
    ax[2].set(xlabel='SPSA update',ylabel='Accuracy (%)',ylim=(0,100),title='Finite-aperture ASM: intensity feedback'); ax[2].legend()
    figsave(fig,'learning_curves')

    labels=['Electronic\nlogistic','Modal\ninitial','Modal\ndigital','Modal\nfeedback','ASM\ninitial','ASM digital\nfine grid','ASM feedback\nfine grid']
    vals=[base['test_accuracy'],initial['modal']['accuracy'],a.mean(),s.mean(),initial['wave']['accuracy'],ref[-1]['accuracy'],sref[-1]['accuracy']]
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    bars=ax.bar(labels,np.array(vals)*100,color=['#8491a2','#c9cdd3','#1e5d98','#15a38a','#c9cdd3','#1e5d98','#15a38a'])
    ax.errorbar([2,3],[a.mean()*100,s.mean()*100],yerr=[a.std()*100,s.std()*100],fmt='none',color='black',capsize=4)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v*100+2,f'{v*100:.1f}%',ha='center')
    ax.set(ylim=(0,106),ylabel='Held-out test accuracy (%)',title='360 held-out digits | identical amplitude features | bars are not speed measurements')
    figsave(fig,'test_accuracy')

    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,r,title in zip(axes,[adam[0],spsa[0],ws],['Modal digital, seed 0','Modal feedback, seed 0','ASM feedback, training grid']):
        im=ax.imshow(r['test']['confusion'],vmin=0,vmax=37,cmap='Blues')
        ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted class',ylabel='True class',title=title)
    fig.colorbar(im,ax=axes,label='Count',shrink=.8)
    figsave(fig,'confusion')

    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,kind,label in zip(axes,['phase_levels','static_phase_error_rad','input_photons'],['Number of phase levels','Static phase error SD (rad)','Mean input photons']):
        rows=[r for r in robust if r['kind']==kind]
        ax.errorbar([r['value'] for r in rows],[r['accuracy']*100 for r in rows],yerr=[r.get('std',0)*100 for r in rows],marker='o',capsize=3)
        if kind!='static_phase_error_rad': ax.set_xscale('log')
        ax.set(xlabel=label,ylabel='Test accuracy (%)',title='Modal digital, seed 0',ylim=(0,100))
    figsave(fig,'robustness')

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    rows=[r for r in ref if r['padding']==3]
    axes[0].plot([r['subpixels'] for r in rows],[r['accuracy']*100 for r in rows],'o-',label='Digital gradient')
    rows=[r for r in sref if r['padding']==3]
    axes[0].plot([r['subpixels'] for r in rows],[r['accuracy']*100 for r in rows],'s-',label='Intensity feedback')
    axes[0].set(xlabel='Samples per original grid pitch',ylabel='Test accuracy (%)',title='Same physical screens, padding = 3',xticks=[1,2,4,8]);axes[0].legend()
    axes[1].plot([r['wavelength_nm'] for r in wl],[r['accuracy']*100 for r in wl],'o-')
    axes[1].set(xlabel='Wavelength (nm)',ylabel='Test accuracy (%)',title='Fixed OPD, no dispersion correction')
    figsave(fig,'physical_checks')

    # Display every first held-out sample of a class, without selecting successes.
    chosen=[next(i for i in split['test'] if y[i]==c) for c in range(10)]
    model=Wave(sub=4,padding=3)
    model.theta.data.copy_(torch.tensor(np.load(R/'wave_adam_seed0/model.npz')['theta']))
    with torch.no_grad():
        fields=model.fields(x[chosen]).abs().square().numpy()
        powers=model(x[chosen]).numpy()
    fig,axes=plt.subplots(3,10,figsize=(15,5),layout='constrained')
    vmax=fields.max()
    for j,idx in enumerate(chosen):
        axes[0,j].imshow(x[idx].numpy()**2,cmap='gray',vmin=0,vmax=float(x[chosen].square().max()))
        axes[0,j].set_title(f'True {int(y[idx])}')
        axes[1,j].imshow(fields[j],cmap='magma',vmin=0,vmax=vmax,extent=[-128,128,-128,128])
        axes[1,j].set_title(f'Pred {powers[j].argmax()}')
        axes[2,j].bar(range(10),powers[j],color='#1e5d98');axes[2,j].set_ylim(0,powers.max()*1.05)
        axes[2,j].set_xticks([0,5,9])
        for row in [0,1]: axes[row,j].set_xticks([]);axes[row,j].set_yticks([])
    axes[0,0].set_ylabel('Input intensity');axes[1,0].set_ylabel('Output intensity');axes[2,0].set_ylabel('Detector power')
    figsave(fig,'wave_examples')
    phases=model.phases().detach().numpy()
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for j,ax in enumerate(axes):
        im=ax.imshow(np.angle(np.exp(1j*phases[j])),cmap='twilight',vmin=-np.pi,vmax=np.pi,extent=[-128,128,-128,128])
        ax.set(title=f'ASM phase plane {j+1}',xlabel='x (um)',ylabel='y (um)')
    fig.colorbar(im,ax=axes,label='Wrapped phase (rad)')
    figsave(fig,'phase_planes')

    def changes(prefix,a,b):
        pa=np.load(R/f'{prefix}power_sub{a[0]}_pad{a[1]}.npy')
        pb=np.load(R/f'{prefix}power_sub{b[0]}_pad{b[1]}.npy')
        return dict(mean_raw_L1=float(abs(pa-pb).sum(1).mean()),
            mean_normalized_L1=float(abs(pa/pa.sum(1,keepdims=True)-pb/pb.sum(1,keepdims=True)).sum(1).mean()),
            prediction_disagreements=int((pa.argmax(1)!=pb.argmax(1)).sum()))
    convergence=dict(adam_sub4_to8=changes('wave_',(4,3),(8,3)),
                     adam_padding3_to4=changes('wave_',(4,3),(4,4)),
                     feedback_sub4_to8=changes('wave_spsa_',(4,3),(8,3)))
    save_json(R/'convergence_summary.json',convergence)
    rows=[]
    for name,group in [('模式 数字梯度',adam),('模式 强度反馈',spsa),('波动 数字梯度',[wave]),('波动 强度反馈',[ws])]:
        for r in group:
            rows.append(f"| {name} | {r['seed']} | {pct(r['history'][0]['val']['accuracy'])} | {pct(r['test']['accuracy'])} | {pct(r['test']['detector_efficiency'])} | {r.get('selected_epoch',r.get('selected_step'))} |")
    table='\n'.join(rows)
    ref_table='\n'.join(f"| {r['subpixels']} | {r['padding']} | {r['grid']}² | {pct(r['accuracy'])} | {pct(r['detector_efficiency'])} |" for r in ref)
    ws_table='\n'.join(f"| {r['subpixels']} | {r['padding']} | {pct(r['accuracy'])} | {pct(r['detector_efficiency'])} |" for r in sref)
    speed=dict(vacuum_speed_m_per_s=299792458,asm_length_m=.009,asm_propagation_ps=.009/299792458*1e12,
               input_photons=100000,wavelength_nm=532,input_energy_J=100000*6.62607015e-34*299792458/(532e-9),
               hypothetical_modal_training_seconds=40000*.001+1920000*.001,
               hypothetical_wave_training_seconds=ws['train_pattern_settings']*.001+ws['train_sample_exposures']*.001,
               caveat='1 ms per phase setting and 1 ms per sample are assumptions, not hardware measurements; validation/control omitted')
    save_json(R/'timing_assumptions.json',speed)
    text=f'''# 超表面 DOE 光学机器学习模拟结果

2026-11-30。**数学上可行的是受器件约束的光学计算和实验闭环学习；本次数值实验没有证明通用机器学习可全部以光传播时延完成，也没有测量硬件加速。** 推导与实验方案见 [数学可行性与实验方案](数学可行性与实验方案.md)。

## 主要结果

相同的 360 张独立测试图像上，理想模式光路只凭带噪强度读数训练，三次随机初始化平均正确率为 **{pct(s.mean())}**，标准差 {s.std()*100:.2f} 个百分点。数字梯度参照为 {pct(a.mean())}。在另建的有限孔径角谱光路中，强度反馈训练经过最细网格复算达到 **{pct(sref[-1]['accuracy'])}**；数字梯度参照为 {pct(ref[-1]['accuracy'])}。这说明光学前向运算与反馈学习在模型中成立，同时也暴露了有限器件能力和训练效率的限制。

电子逻辑回归使用相同 64 个振幅特征，固定 C=1，测试正确率为 {pct(base['test_accuracy'])}。本方案没有显示准确率优于电子基线；它研究的是能否把运算搬到光路及其代价。

![测试准确率](results/figures/test_accuracy.png)

图中模式结果为三次均值，误差线为三次结果的总体标准差，不是置信区间；波动模型只有一次初始化。所有组共享同一划分，所以重复种子不代表独立数据集。

## 数据与选择规则

使用 scikit-learn 自带 Optdigits 的 1797 张 8×8 图像，十分类，非 MNIST。分层划分得到训练 1149、验证 288、测试 360，划分种子为 42、43。输入为平方根振幅并做单位功率归一化；相同特征供电子基线使用。三个集合的原始样本编号与输入保存在 `results/dataset.npz`。

数字梯度训练按验证损失选取检查点；反馈训练按带 Poisson 噪声的验证损失选取检查点。测试标签不进入更新或检查点选择。固定光子数为每输入平均 100000，探测效率会降低实际探测光子数。噪声模型只含散粒噪声，不含暗电流、ADC 量化、机械漂移和相位响应非线性。

本项目是固定一次数据划分的可行性探索。种子 0、1、2 的理想模式对照和单次波动对照，不能替代大规模任务、跨数据集或真实器件基准。

## 训练网格上的完整成绩

表中测试值使用无测量噪声的期望强度，以单独衡量学到的器件；反馈训练本身有噪声。各反馈模型的单次带噪测试值也保存于原始 JSON 的 `test_noisy_accuracy`。

| 模型与训练 | 种子 | 初始验证准确率 | 测试准确率 | 探测效率 | 所选 epoch 或更新步 |
|---|---|---|---|---|---|
{table}

探测效率是十个探测区功率之和除以入射功率，包含未被探测区域接收的损失；波动模型还包含孔径截光。它不是包含激光、偏振片和实际纳米材料的整机效率。

![学习曲线](results/figures/learning_curves.png)

模式数字训练 100 epochs；模式反馈训练 5000 步，每步 4 个随机方向、48 个样本。波动数字训练 80 epochs；波动反馈训练 2000 步，每步 4 个方向、24 个样本，均从随机参数开始，没有数字预训练。

模式反馈每次训练有 40000 次相位设置与 1920000 次样本曝光。波动反馈有 {ws['train_pattern_settings']} 次设置与 {ws['train_sample_exposures']} 次曝光；验证测试另计。控制器只有相位命令、强度读数和标签，未读取复场、解析梯度或传输矩阵。

![混淆矩阵](results/figures/confusion.png)

## 有限孔径与采样复核

532 nm 单色、三张 256 μm 方形薄屏、每段 3 mm 传播；每张屏用 64 个连续余弦基系数描述。训练网格为每边 32 点，8 μm 步长，FFT 每边 64 点；这里的 8 μm 是计算采样步长，不是已制造的超表面纳米单元尺寸。

以下固定同一相位函数、物理孔径和探测区，只提高采样密度或扩大计算域。数字梯度模型：

| 原网格间隔内采样数 | 填充倍率 | FFT 网格 | 测试准确率 | 探测效率 |
|---|---|---|---|---|
{ref_table}

强度反馈模型：

| 原网格间隔内采样数 | 填充倍率 | 测试准确率 | 探测效率 |
|---|---|---|---|
{ws_table}

数字模型 4→8 倍细化的十区归一化功率平均 L1 差为 {convergence['adam_sub4_to8']['mean_normalized_L1']:.6f}，预测变化 {convergence['adam_sub4_to8']['prediction_disagreements']}/360；4 倍细化下填充 3→4 的平均 L1 差为 {convergence['adam_padding3_to4']['mean_normalized_L1']:.6f}。反馈模型 4→8 倍细化的平均 L1 差为 {convergence['feedback_sub4_to8']['mean_normalized_L1']:.6f}，预测变化 {convergence['feedback_sub4_to8']['prediction_disagreements']}/360。

最终报告细网格结果，不把训练网格成绩视为连续空间精确值。以上只给出离散复核，不能构成连续误差的严格上界；也不是 Maxwell 全波验证。

![采样与波长](results/figures/physical_checks.png)

波长曲线使用数字梯度模型的相同连续 OPD，按 532/λ 缩放相位，并使用对应波长的角谱核；不重训，不配准。固定材料无色散只是本次假设，曲线不代表真实超表面色散性能。当前未实现消色差设计。

![相位屏](results/figures/phase_planes.png)

显示相位包裹到 [-π,π]；原始系数仍保存为连续未包裹相位。多波长 OPD 测试使用未包裹相位，不能把显示图直接当作不同高度分支等效的宽带器件。

![输入与输出示例](results/figures/wave_examples.png)

示例取测试集中每一类首次出现的样本，未按分类成功与否挑选；对应波动数字梯度模型、4 倍采样。输出强度共用色标，端口柱图共用纵轴，因此保留了能量差别。

## 误差与数学核验

![量化与噪声](results/figures/robustness.png)

上图只对模式数字梯度种子 0 做参数冻结后的灵敏度检查。相位量化检查 2 至 256 级；静态相位误差每点 10 次重复；光子噪声每点 30 次重复，误差线为总体标准差。单变量检查没有包含误差联合作用。

双精度核验中：能量误差 {checks['energy_max_error']:.3g}，线性叠加误差 {checks['linearity_max_error']:.3g}，强度二次型误差 {checks['quadratic_max_error']:.3g}；伴随梯度与自动微分相对误差 {checks['adjoint_relative_error']:.3g}，强度干涉梯度相对误差 {checks['interference_relative_error']:.3g}，方向有限差分相对误差 {checks['finite_difference_relative_error']:.3g}。这些检验确认模型与导数的实现一致，并非证明实验器件已经可用。

## 速度结论与实验决策

9 mm 真空传播的物理时间为 **{speed['asm_propagation_ps']:.2f} ps**。这是一次前向传播，不含输入制备、曝光积分、探测、读出、参数更新与控制。软件运行时间保存在各 `metrics.json`，它是 CPU 模拟耗时，不是硬件速度基准。

若假设每相位设置稳定耗时 1 ms、每样本输入及读出耗时 1 ms，模式反馈训练至少约 {speed['hypothetical_modal_training_seconds']:.0f} s，波动反馈约 {speed['hypothetical_wave_training_seconds']:.0f} s，另加验证和控制。此处输入全为示例假设，未引用具体商品规格。真实吞吐和加速比必须等设备确定后实测。

最适合继续的路线是：先用单色 SLM／可调相位平台与十区探测完成强度反馈实验；再用测得的幅相响应和孔径校准提高模型一致性；最后讨论静态超表面固化或动态超表面持续学习。若要实现通用深层网络，需加入层间非线性并计入其延迟和能耗。

## 文件与复现

- `数学可行性与实验方案.md`：模型、存在性构造、反例、SPSA 与伴随推导、实验条件和文献。
- `src/optical_ml.py`：两个传播模型、训练、强度接口与诊断；`src/make_report.py`：图表与报告；`src/audit.py`：独立保存结果审计。
- `results/*/model.npz`：实际训练参数及测试端口功率；`metrics.json`：全程学习记录、选择规则和实际模拟耗时。
- `results/figures/`：PNG 与 SVG；`results/manifest.json`：最终文件 SHA256。
- `run_reproduce.ps1`：完整重跑入口，会覆盖本文件夹内同名计算结果，原项目不受影响。

在线原始来源见数学报告的参考文献；数据格式与来源见 [scikit-learn 官方说明](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)。
'''
    (ROOT/'模拟结果报告.md').write_text(text,encoding='utf-8')
    # Offline summary avoids remote fonts, JavaScript or math-rendering dependencies.
    cards=[('模式 强度反馈',pct(s.mean()),'3 次随机初始化平均'),('有限孔径 强度反馈',pct(sref[-1]['accuracy']),'最细网格复算'),('单次传播',f"{speed['asm_propagation_ps']:.2f} ps",'9 mm，不是整机延迟')]
    card_html=''.join(f'<article><small>{t}</small><strong>{v}</strong><span>{sub}</span></article>' for t,v,sub in cards)
    figures=[('test_accuracy','测试结果与电子参照'),('learning_curves','从随机参数开始学习'),('physical_checks','固定器件的采样与波长复核'),('wave_examples','输入数据与光学输出'),('phase_planes','训练后的相位屏'),('robustness','量化、相位误差与光子噪声'),('confusion','十分类混淆矩阵')]
    figure_html=''.join(f'<section><h2>{title}</h2><img src="results/figures/{name}.png" alt="{title}"></section>' for name,title in figures)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>超表面 DOE 光学机器学习研究结果</title>
<style>body{{margin:0;background:#f3f5f7;color:#152c40;font:16px/1.8 "Microsoft YaHei",sans-serif}}main{{max-width:1150px;margin:auto;padding:40px 24px}}h1{{font-size:32px;margin-bottom:10px}}h2{{font-size:23px}}.kicker{{color:#267967}}.cards{{display:flex;gap:18px;margin:28px 0}}article{{flex:1;background:#fff;border-top:4px solid #168b79;border-radius:8px;padding:22px}}article small,article span,article strong{{display:block}}article strong{{font-size:34px}}article span{{font-size:13px;color:#607586}}section{{background:#fff;border-radius:10px;padding:20px;margin:24px 0}}img{{width:100%;height:auto}}a{{color:#16699b}}.note{{padding:18px;background:#e4edf5;border-radius:8px}}@media(max-width:700px){{.cards{{display:block}}article{{margin-bottom:12px}}main{{padding:20px 12px}}}}</style>
<main><div class="kicker">OPTICS FOR MACHINE LEARNING · 2026-11-30</div><h1>让光学实验执行计算并通过反馈学习</h1><p>数学推导与可复现数值实验。模型支持光学分类和参数闭环学习；任意深层网络仍需要额外非线性，完整训练速度由测量和更新链路决定。</p><div class="cards">{card_html}</div>
<p class="note">这里是计算机模拟，未连接实际光学装置。理想模式模型与有限孔径波动模型是两套独立实验；细网格反馈正确率为 {pct(sref[-1]['accuracy'])}，电子逻辑回归参照为 {pct(base['test_accuracy'])}。图中的数字不代表硬件加速倍数。</p>
<p><a href="模拟结果报告.md">完整结果与数值限定</a> · <a href="数学可行性与实验方案.md">数学推导与实验方案</a> · <a href="README.md">复现说明</a></p>{figure_html}<p>原始数据、模型参数、程序和校验记录均在当前文件夹。公式与文献请阅读数学报告。</p></main></html>'''
    (ROOT/'结果浏览.html').write_text(page,encoding='utf-8')
    (ROOT/'README.md').write_text(f'''# optics for machine learning

研究将超表面／DOE 用作机器学习计算与反馈学习器件。先读 [数学推导](数学可行性与实验方案.md)，再读 [模拟结果](模拟结果报告.md)，或双击 [结果浏览.html](结果浏览.html) 查看离线图表。

当前结果：模式强度反馈平均 {pct(s.mean())}；有限孔径强度反馈细网格 {pct(sref[-1]['accuracy'])}；均为十分类模拟，不是硬件实验或速度测量。原目录既有研究文件未修改。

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
''',encoding='utf-8')
    if (ROOT/'nonlinear/非线性模拟结果报告.md').exists():
        note='**新增非线性研究：** [元件与完整学习过程](nonlinear/光学元件与完整学习过程.md) · [非线性模拟结果](nonlinear/非线性模拟结果报告.md) · [非线性图表总览](nonlinear/非线性结果浏览.html)。独立复现使用 `run_nonlinear.ps1`。以下保留第一轮线性基线。\n\n'
        for name in ['README.md','模拟结果报告.md']:
            f=ROOT/name;body=f.read_text(encoding='utf-8');head,rest=body.split('\n',1);f.write_text(head+'\n\n'+note+rest.lstrip(),encoding='utf-8')
        f=ROOT/'结果浏览.html';body=f.read_text(encoding='utf-8');body=body.replace('<main>','<main><p class="note"><strong>已加入非线性版本：</strong><a href="nonlinear/非线性结果浏览.html">非线性结果与完整光路</a> · <a href="nonlinear/光学元件与完整学习过程.md">元件及学习过程说明</a>。下方为第一轮线性基线。</p>',1);f.write_text(body,encoding='utf-8')
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name not in ['manifest.json','audit.json'] and not p.suffix=='.log'}
    save_json(R/'manifest.json',manifest)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
