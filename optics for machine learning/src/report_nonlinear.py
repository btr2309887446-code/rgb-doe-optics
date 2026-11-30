"""Nonlinear study: physical schematics, generated results and offline report."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json, hashlib, html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
from nonlinear_ml import OUT, ROOT, CONFIG, PHOTONS, PHOTON_ENERGY, NonlinearWave

FIG=OUT/'figures'
CJK=FontProperties(fname='C:/Windows/Fonts/msyh.ttc') if Path('C:/Windows/Fonts/msyh.ttc').exists() else None
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def pct(x):return f'{x*100:.2f}%'
def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def put(ax,x,y,s,size=10,**kw):ax.text(x,y,s,ha='center',va='center',fontproperties=CJK,fontsize=size,**kw)
def box(ax,x,y,w,h,s,color='#e7f1f9',size=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor=color,edgecolor='#54748b',lw=1.1))
    put(ax,x+w/2,y+h/2,s,size)
def arrow(ax,a,b,color='#31576f',style='-'):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=color,lw=1.5,linestyle=style))

def schematics():
    FIG.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(15,9));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    put(ax,.5,.97,'非线性 DOE 光路与读出分工',19)
    box(ax,.02,.79,.18,.10,'532 nm 同源激光\n偏振／衰减／准直')
    box(ax,.26,.79,.27,.10,'SLM0 输入编码 + 成像中继\n中央 128 μm 图像；总功率 64 μW')
    arrow(ax,(.20,.84),(.26,.84))
    box(ax,.67,.79,.29,.10,'参考臂：SLMt + 幅相匹配\n仅模式 B；目标功率 3.2 μW','#fff1d5')
    arrow(ax,(.11,.89),(.11,.925));arrow(ax,(.11,.925),(.815,.925));arrow(ax,(.815,.925),(.815,.89))
    box(ax,.03,.53,.15,.12,'D1 相位 DOE\nz = 0 mm')
    box(ax,.29,.53,.17,.12,'SA1 → D2\nz = 3 mm','#dff1e8')
    box(ax,.57,.53,.17,.12,'SA2 → D3\nz = 6 mm','#dff1e8')
    box(ax,.84,.53,.13,.12,'输出孔径\nz = 9 mm')
    arrow(ax,(.395,.79),(.395,.72));arrow(ax,(.395,.72),(.105,.72));arrow(ax,(.105,.72),(.105,.65))
    for a,b in [(.18,.29),(.46,.57),(.74,.84)]:
        arrow(ax,(a,.59),(b,.59));put(ax,(a+b)/2,.69,'传播 3 mm',9)
    put(ax,.5,.47,'计算段：256 × 256 μm 有限孔径；两片 SA 保留吸收损耗；层间无放大或归一化',11)
    box(ax,.04,.26,.29,.12,'模式 A：NDout → 十区探测\n电子计算交叉熵','#e7f1f9')
    box(ax,.59,.26,.37,.12,'模式 B：50:50 BS 干涉 → NDout → PDerr\n光学误差功率 L = ½ Σ |z − t|²','#fff1d5')
    arrow(ax,(.905,.53),(.905,.42));arrow(ax,(.905,.42),(.185,.42));arrow(ax,(.185,.42),(.185,.38))
    put(ax,.905,.455,'FM 选支路',9)
    arrow(ax,(.905,.42),(.775,.42));arrow(ax,(.775,.42),(.775,.38))
    arrow(ax,(.96,.84),(.995,.84),color='#ac7925',style='--')
    arrow(ax,(.995,.84),(.995,.32),color='#ac7925',style='--');arrow(ax,(.995,.32),(.96,.32),color='#ac7925',style='--')
    box(ax,.27,.05,.48,.12,'CTRL：SPSA 扰动测量 → 电子参数更新 → DOE 驱动\n推理时冻结 DOE，仅输入未知样本并读取十区功率','#f0e8f6')
    arrow(ax,(.185,.26),(.185,.11));arrow(ax,(.185,.11),(.27,.11));arrow(ax,(.775,.26),(.775,.11));arrow(ax,(.775,.11),(.75,.11))
    arrow(ax,(.27,.09),(.01,.09),style='--');arrow(ax,(.01,.09),(.01,.50),style='--');arrow(ax,(.01,.50),(.375,.50),style='--');arrow(ax,(.375,.50),(.375,.53),style='--')
    put(ax,.14,.20,'相位参数反馈至 D1–D3',9,color='#6d477d')
    savefig(fig,'optical_path')

    fig,ax=plt.subplots(figsize=(15,5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    put(ax,.5,.94,'一次学习更新与一次未知样本推理',18)
    titles=['取训练样本\n及标签','设置 θ + cΔ\n24 次光学测量','设置 θ − cΔ\n相同 24 个样本','4 个方向平均\nSPSA 梯度估计','电子更新 θ\n重新写入 DOE']
    for j,t in enumerate(titles):
        xx=.02+.198*j;box(ax,xx,.55,.17,.20,t,color='#dff1e8' if j in [1,2] else '#e7f1f9')
        if j<4:arrow(ax,(xx+.17,.65),(xx+.198,.65))
    put(ax,.5,.40,'每步 8 种相位设置、192 次样本曝光；验证集选择参数；测试标签不参与训练',12)
    items=['加载未知样本','固定 DOE + SA 前向传播','十区探测 → 最大值类别']
    for j,t in enumerate(items):
        xx=.05+.32*j;box(ax,xx,.08,.27,.17,t,color='#fff1d5')
        if j<2:arrow(ax,(xx+.27,.165),(xx+.32,.165))
    savefig(fig,'learning_process')

def main():
    schematics()
    runs={p.parent.name:load(p) for p in (OUT/'results').glob('*/metrics.json')}
    refinements=load(OUT/'results/refinement.json')
    fine={r['run']:r for r in refinements if r['subpixels']==4 and r['padding']==3}
    rows=[]; aggregate=[]
    names={'linear':'无吸收片线性','fixed_loss':'固定损耗线性','sa':'可饱和吸收非线性'}
    for kind in ['linear','fixed_loss','sa']:
        for method in ['adam','spsa']:
            group=[(key,r) for key,r in runs.items() if r['kind']==kind and r['method']==method and r['objective']=='ce']
            if not group:continue
            acc=[fine[key]['accuracy'] for key,r in group];eff=[fine[key]['detector_efficiency'] for key,r in group]
            a=dict(kind=kind,method=method,n=len(group),accuracy_mean=float(np.mean(acc)),accuracy_std=float(np.std(acc)),efficiency_mean=float(np.mean(eff)))
            aggregate.append(a)
            rows.append(f"| {names[kind]} | {'数字 Adam' if method=='adam' else '强度反馈 SPSA'} | {len(group)} | {pct(a['accuracy_mean'])} ± {100*a['accuracy_std']:.2f} 个百分点 | {pct(a['efficiency_mean'])} |")
    mse_rows=[]
    for method in ['adam','spsa']:
        key=f'sa_{method}_field_mse_seed0';r=runs[key];f=fine[key]
        mse_rows.append(f"| {'数字 Adam' if method=='adam' else '误差光功率反馈 SPSA'} | {pct(f['accuracy'])} | {f['loss']:.6f} | {pct(f['detector_efficiency'])} |")
    from optical_ml import save_json
    save_json(OUT/'results/summary.json',dict(aggregation_grid=dict(subpixels=4,padding=3),groups=aggregate,
        field_mse={method:fine[f'sa_{method}_field_mse_seed0'] for method in ['adam','spsa']}))

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    colors=['#73849b','#adb7c3','#168c76'];labels=['Linear','Fixed loss','SA nonlinear']
    for j,method in enumerate(['adam','spsa']):
        group=[a for a in aggregate if a['method']==method]
        xx=np.arange(len(group));vals=[a['accuracy_mean']*100 for a in group]
        bars=axes[j].bar(xx,vals,yerr=[a['accuracy_std']*100 for a in group],capsize=5,color=[colors[['linear','fixed_loss','sa'].index(a['kind'])] for a in group])
        axes[j].set(xticks=xx,xticklabels=[labels[['linear','fixed_loss','sa'].index(a['kind'])] for a in group],ylim=(0,100),ylabel='Test accuracy (%)',title=['Digital gradient reference','Measured-intensity feedback'][j])
        for b,v in zip(bars,vals):axes[j].text(b.get_x()+b.get_width()/2,v+8,f'{v:.1f}%',ha='center')
    savefig(fig,'classification_comparison')

    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    irradiance=np.logspace(-2,2,500)*CONFIG['saturation_intensity_W_m2'];T=1-.4-.15/(1+irradiance/2000)
    axes[0].semilogx(irradiance/2000,T);axes[0].set(xlabel='Incident irradiance / Is',ylabel='Power transmission T',ylim=(0,1),title='Two identical passive SA sheets')
    axes[1].plot(irradiance/2000,irradiance*T/2000,label='Saturable absorber');axes[1].plot(irradiance/2000,.45*irradiance/2000,'--',label='Fixed-loss control');axes[1].set(xlim=(0,5),ylim=(0,3),xlabel='Input irradiance / Is',ylabel='Output irradiance / Is');axes[1].legend()
    budget=load(OUT/'results/power_budget_examples.json');sel=[r for r in budget if 'DOE' not in r['stage']]
    axes[2].plot(range(len(sel)),[r['mean_power_W']*1e6 for r in sel],'o-');axes[2].set(xticks=range(len(sel)),xticklabels=['Input','P1','SA1','P2','SA2','Output'],ylabel='Mean power (uW)',title='10 preselected test examples')
    savefig(fig,'activation_and_power')

    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for j,method in enumerate(['adam','spsa']):
        for kind,color in [('linear','#73849b'),('sa','#168c76')]:
            for seed in range(3):
                h=runs[f'{kind}_{method}_ce_seed{seed}']['history']
                axes[j].plot([r['step'] for r in h],[r['val']['loss'] for r in h],color=color,alpha=.7,label=kind if seed==0 else None)
        axes[j].set(xlabel='Epoch' if method=='adam' else 'SPSA update',ylabel='Validation CE + loss penalty',title=method);axes[j].legend()
    for method in ['adam','spsa']:
        h=runs[f'sa_{method}_field_mse_seed0']['history']
        axes[2].plot(np.array([r['step'] for r in h])/h[-1]['step'],[r['val']['loss'] for r in h],label=method)
    axes[2].set(xlabel='Fraction of training schedule',ylabel='Validation optical field MSE',title='Optical error-power objective');axes[2].legend()
    savefig(fig,'training_curves')

    arr=np.load(OUT/'results/optical_path_fields.npz');stage=['input','propagation1_after','SA1_after','propagation2_after','SA2_after','propagation3_after']
    fields=[arr[s][0]*CONFIG['input_power_W']/(2e-6)**2 for s in stage]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,im,title in zip(axes.flat,fields,['Input','After propagation 1','After SA1','After propagation 2','After SA2','Output']):
        image=ax.imshow(im,cmap='magma',vmin=0,vmax=max(f.max() for f in fields),extent=[-128,128,-128,128]);ax.set(title=title,xlabel='x (um)',ylabel='y (um)')
    fig.colorbar(image,ax=axes.ravel().tolist(),label='Irradiance (W / m^2)',shrink=.8)
    savefig(fig,'field_evolution')

    sensitivities=load(OUT/'results/frozen_device_response.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for kind in ['linear','fixed_loss','sa']:
        r=[v for v in sensitivities if v['kind']==kind]
        axes[0].semilogx([v['input_power_scale'] for v in r],[v['accuracy']*100 for v in r],'o-',label=kind)
        axes[1].semilogx([v['input_power_scale'] for v in r],[v['detector_efficiency']*100 for v in r],'o-',label=kind)
    axes[0].set(xlabel='Input power / 64 uW',ylabel='Test accuracy (%)',title='Frozen SA-trained phase screens');axes[0].legend()
    axes[1].set(xlabel='Input power / 64 uW',ylabel='Detector efficiency (%)',title='Expected intensities, no retraining');axes[1].legend()
    savefig(fig,'power_sensitivity')

    conv=[]
    for key,run in runs.items():
        if run['seed']!=0:continue
        p4=np.load(OUT/'results'/key/'power_sub4_pad3.npy');p8=np.load(OUT/'results'/key/'power_sub8_pad3.npy');pp=np.load(OUT/'results'/key/'power_sub4_pad4.npy')
        norm=lambda p:p/p.sum(1,keepdims=True)
        conv.append(dict(run=key,normalized_L1_4_to8=float(abs(norm(p4)-norm(p8)).sum(1).mean()),
            prediction_changes_4_to8=int((p4.argmax(1)!=p8.argmax(1)).sum()),
            normalized_L1_padding3_to4=float(abs(norm(p4)-norm(pp)).sum(1).mean())))
    save_json(OUT/'results/convergence_summary.json',conv)
    conv_table='\n'.join(f"| {r['run']} | {r['normalized_L1_4_to8']:.6f} | {r['prediction_changes_4_to8']}/360 | {r['normalized_L1_padding3_to4']:.6f} |" for r in conv)
    ck=load(OUT/'results/checks.json')
    table='\n'.join(rows);mtable='\n'.join(mse_rows)
    sa=next(a for a in aggregate if a['kind']=='sa' and a['method']=='spsa')
    linear=next(a for a in aggregate if a['kind']=='linear' and a['method']=='spsa')
    difference=(sa['accuracy_mean']-linear['accuracy_mean'])*100
    interpretation=f"本组 SA 反馈平均正确率较同轮线性反馈{'提高' if difference>=0 else '降低'} {abs(difference):.2f} 个百分点。这是一次固定划分、三个初始化的探索性结果；不能把种子标准差当作独立测试样本的置信区间，也不能据此推断其他薄膜参数或任务的普遍优势。"
    report=f'''# 非线性光学机器学习模拟结果

日期 2026-11-30。本轮加入两片有明确透射曲线的可饱和吸收薄膜，并完整记录光学计算、损失读出和参数反馈。**非线性前向、光学平方误差测量和电子更新三者的范围分别声明；没有把数字自动微分称为光学反向传播。**

光学元件、完整光路、逐步学习过程和数学推导详见 [光学元件与完整学习过程](光学元件与完整学习过程.md)。

## 光路与训练过程

![完整光路](figures/optical_path.png)

三片可调相位 DOE 位于 0、3、6 mm；SA1、SA2 位于 3、6 mm，分别在 D2、D3 之前；输出面在 9 mm。计算段以外的输入中继、参考光路、驱动和探测不计入 9 mm。两种读出模式分别训练，最终未知样本都由固定光路的十个输出区判别。

![学习过程](figures/learning_process.png)

## 非线性响应与功率

采用石墨烯类有效薄膜模型 T(I)=0.60−0.15/(1+I/2000)，其中 I 以 W/m² 为单位。透射率从弱光的 0.45 上升到强光极限的 0.60。参数是文献量级启发的名义设定，没有对应到一个已标定实物，更没有提供材料响应速度的保证。

输入总功率 64 μW，曝光 10 μs，后端 ND 强度透射率 10⁻⁴，单位输入的探测光子尺度为 {PHOTONS:.1f}。两片 SA 和孔径造成的损失在每层保留，不使用层间归一化或隐藏放大器。

![激活与功率](figures/activation_and_power.png)

右图使用每一类在测试集中首次出现的一个样本，共十个例子；不是整个测试集功率统计。主臂每次照明的能量为 640 pJ，参考光误差模式还需 32 pJ 的目标臂光能。激光效率、编码器和驱动电能未计入。

## 同条件十分类结果

训练／验证／测试划分保持 1149／288／360。训练采用每边 64 个物理采样点、192² FFT 域；相位始终是每层 64 个连续余弦基参数。下表固定所选参数，在每边 128 点、384² FFT 域上复算，均以无读出噪声的期望强度评价学到的器件。SPSA 的训练与选检查点过程含探测散粒噪声。

| 光路 | 训练方法 | 种子数 | 独立测试准确率 | 十区探测效率 |
|---|---|---|---|---|
{table}

探测效率为进入第一片 DOE 的光功率中到达十区的比例，不含 NDout 的 10⁻⁴ 衰减。真实十区计数由该效率乘 {PHOTONS:.1f} 给出。相机其余像素、截光和吸收损耗都没有被算成有效类别输出。

{interpretation}

固定损耗控制与 SA 在弱光极限具有相同透射率，但它并不在所有输入光强下与 SA 能量完全匹配；此控制用于区分固定衰减与强度相关传输。反馈比较中的输出光子数不同，因此性能差同时含非线性、吸收与噪声因素，不能把差值全部归因于表达能力。

![分类结果](figures/classification_comparison.png)

所有数字训练均为 100 epochs，SPSA 为 3000 步、4 方向、24 样本／批；每次反馈训练需要 24000 种参数设置与 576000 次训练曝光，验证和测试另计。本轮重训了相同网格的线性控制，与上一轮训练网格不同，故不使用上一轮 42.22% 作为本轮增益基准。

## 光学平方误差模式的独立结果

目标参考光场只在正确类别区域非零、相位为零，总功率是主臂的 5%。BS 暗端口输出 (z−t)/√2，PDerr 积分得到场误差 L=½Σ|z−t|²。该目标约束相位并覆盖全部孔径，和十区强度交叉熵是不同学习目标。

| 学习方法 | 测试分类准确率 | 测试场误差 | 十区探测效率 |
|---|---|---|---|
{mtable}

此模式的 SPSA 控制器只接收每个样本的一个误差光功率读数。标签通过目标编码器进入训练支路；未知样本推理关闭目标臂并读取十区功率。这里只有一次初始化，不应当作稳定统计结论。

这个场误差目标在当前器件上表现较差，不能作为“已经获得有效全光分类训练”的强证据。若网络把输出全部抑制为零，损失就等于参考功率的一半，即 0.025；上表的训练结果仅略低于这一零输出基准，且十区探测效率约为千分之一。这说明该目标允许通过大幅减少有用输出接近较小损失，不能仅依据损失下降判断学习成功。后续应在独立实验中研究输出能量约束、目标参考幅相与任务匹配，而不是把这一结果与交叉熵成绩混合。

![训练曲线](figures/training_curves.png)

三组数字梯度参照与两组反馈训练都保留了完整曲线。算法在验证损失最低处选参数，测试标签不参与更新或选择。光学场误差的最后一图以各自训练进度比例为横轴；两条曲线不是相同曝光次数或相同时间的速度比较。

## 光场在各元件之间如何变化

![逐平面光场](figures/field_evolution.png)

图示采用 SA 数字训练种子 0、测试集中首个 0 类样本。所有面共用 W/m² 色标，显示的是物理强度而不是逐面归一化图像。DOE 的相位变化要经过传播才体现为强度重分布；SA 则在原位置按局部强度改变透射率。其余九个预先选定样本同样保存在 `results/optical_path_fields.npz`。

## 网格、非线性和光学误差核验

主结果按 4 倍原始采样间隔细化网格复算；种子 0 另外提高至 8 倍，及在 4 倍采样下扩大填充域。相位函数、探测区域和辐照度标定保持不变。

| 模型 | 4→8 倍采样十区归一化功率 L1 | 改变预测的测试样本 | 填充域 3→4 的归一化功率 L1 |
|---|---|---|---|
{conv_table}

这些是数值敏感性复核，不构成连续空间误差界，亦不是包含偏振、纳米结构与基底的 Maxwell 全波验证。

固定随机场测试的输入加倍齐次性偏离为 {ck['homogeneity_violation']:.6f}；非零结果确认程序确实引入了非线性。SA 实伴随导数相对误差 {ck['sa_adjoint_relative_error']:.3g}；完整网络方向有限差分相对误差 {ck['network_gradient_relative_error']:.3g}。平衡 BS 的损失功率恒等式误差 {ck['interferometric_mse_error']:.3g}、两端口能量守恒误差 {ck['beamsplitter_energy_error']:.3g}。

## 冻结参数后的功率变化

![输入功率与移除元件](figures/power_sensitivity.png)

这里固定同一套 SA 训练后的 DOE，改变主臂输入功率，或将 SA 替换为固定衰减片／移除。它不是重新训练后的最佳性能。非线性系统的功率工作点属于计算条件，真实实验中必须标定并稳定；若两个分类准确率恰好相同，也不能据此认为输出场恢复了线性。

## 本轮能支持的结论

已在有限孔径、绝对功率标定的模型中加入真正的层间非线性，并完成可调 DOE 的反馈训练与光学误差读出训练。实测器件尚需提供 T(I)、响应时间、相位耦合、空间均匀性与驱动映射。因此，这些数据证明的是所声明模型中的计算过程，不是已经获得可加工超表面、完全自主光学学习器或硬件加速倍数。

完整复现使用上级目录 `run_nonlinear.ps1`；源程序为 `src/nonlinear_ml.py` 与 `src/report_nonlinear.py`，模型、原始端口功率、参数和审计结果保存在本目录。元件参数出处、两种读出支路和每步机器学习操作见 [光学元件与完整学习过程](光学元件与完整学习过程.md)。
'''
    (OUT/'非线性模拟结果报告.md').write_text(report,encoding='utf-8')
    import markdown
    preview=markdown.markdown(report,extensions=['tables','fenced_code'])
    # Main report formulas use plain Unicode; full LaTeX derivation remains in the companion Markdown.
    css='body{font:16px/1.85 "Microsoft YaHei",sans-serif;background:#f3f6f8;color:#203549;margin:0}main{max-width:1150px;margin:auto;padding:35px}h1{font-size:30px}h2{margin-top:38px}img{max-width:100%;background:white}table{border-collapse:collapse;width:100%;background:white}th,td{border:1px solid #d7e0e6;padding:9px;text-align:left}a{color:#166896}code{overflow-wrap:anywhere}p{max-width:1050px}pre{white-space:pre-wrap}blockquote{background:#e5f1ec;padding:12px}'
    (OUT/'非线性结果浏览.html').write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>非线性 DOE 光路与学习结果</title><style>{css}</style><main>{preview}</main></html>',encoding='utf-8')
    # Add explicit current-study links to generated legacy entries without replacing their data.
    (OUT/'README.md').write_text('# 非线性光学机器学习\n\n先读 [元件与学习过程](光学元件与完整学习过程.md)，再看 [实际模拟结果](非线性模拟结果报告.md) 或 [离线图表总览](非线性结果浏览.html)。\n\n用上级目录 run_nonlinear.ps1 重跑本轮；会覆盖本轮同名结果，不覆盖线性实验模型。\n',encoding='utf-8')
    print(json.dumps(dict(groups=aggregate,field_mse={m:fine[f'sa_{m}_field_mse_seed0']['accuracy'] for m in ['adam','spsa']}),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
