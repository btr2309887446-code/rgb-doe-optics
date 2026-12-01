"""Render the Chinese report from saved experimental results, never used for selection."""
from pathlib import Path
import json,csv,collections
import numpy as np
import matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_text(encoding='utf8'))
def table(name):return list(csv.DictReader((D/name).open(encoding='utf-8-sig')))
def main():
    s=read('summary.json');f=read('footprint.json');p=read('selected.json');cs=table('checks.csv');metrics=table('metrics.csv'); j=p['plane_1based'];terms=['双缝','160 μm 条纹','80 μm 条纹','非对称二维图','双频','旋转条纹','原盲测 A','原盲测 B','留出 A','留出 B'];fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained');
    for arm,label in [('control','First surface only'),('candidate','Selected candidate')]:
        sub=[r for r in metrics if r['arm']==arm]; ws=sorted(set(float(r['nm']) for r in sub));curve=[100*max(float(r['l2']) for r in sub if float(r['nm'])==w) for w in ws];ax[0].plot(ws,curve,label=label,lw=1.8,linestyle='--' if arm=='candidate' else '-');
    ax[0].axhline(10,color='gray',ls=':',label='10% threshold');ax[0].set(xlabel='Wavelength (nm)',ylabel='Worst pixel-power error over 10 inputs (%)',title='Fixed camera, visible band');ax[0].legend(fontsize=8)
    for w in ['380.0','780.0']:
        v=f['foot'][w];ax[1].plot(range(1,len(v)+1),[a[0] for a in v],marker='o',ms=3,label=f'{float(w):g} nm')
    ax[1].axvline(j,ls=':',color='gray',label=f'Selected surface {j}');ax[1].set(xlabel='Physical surface (input to camera)',ylabel='Transmitted RMS radius about axis (mm)',title='Beam footprint of the 80 μm grating');ax[1].legend();fig.savefig(D/'comparison.png',dpi=165);plt.close(fig)
    lines=['# 全可见光第二面补偿测试','',f'固定 12 个实体薄元件。首面修正取上一轮 V2 解析系数的 0.35 倍，指定中继出射镜相对归档焦度变化 −0.042 m⁻¹。极小化相机逐像素功率相对 L2，保留 5 μm 峰偏约束。每张图的数字答案跨波长共用。','', '| 光路与输入 | 合格/总数 | 最坏误差 | 输入、波长 | 该例峰偏 / 收光 |','|---|---:|---:|---|---:|']
    for arm in ['control','candidate']:
        for group,gname in [('old','原八输入'),('holdout','新两输入'),('all','全部')]:
            v=s[arm][group]; r=v['worst'];lines.append(f"| {('单面' if arm=='control' else '选定候选')} · {gname} | {v['passed']}/{v['n']} | {r['l2']:.3%} | {terms[r['i']]}，{r['nm']:g} nm | {r['peak_um']:g} μm / {r['eff']:.2%} |")
    diff=s['control']['all']['worst']['l2']-s['candidate']['all']['worst']['l2'];lines+=['',f"两组各完成 82 波长 × 10 输入。全体最坏误差下降 {diff*100:.3f} 个百分点。合格数指生产网格两项指标联合判定。",'', '![误差与逐面光束半径](comparison.png)','', '## 选面、筛选与盲测','',f"用原 80 μm 条纹在端点实算各面截光后的轴心径向 RMS；按红蓝半径四次方的绝对差选出第 {j} 面，380/780 nm 下分别为 {f['foot']['380.0'][j-1][0]:.3f}/{f['foot']['780.0'][j-1][0]:.3f} mm。该指标是比较不同面的代理量，未枚举全部面的最优处方。第二面在 580 nm 的光程为 h r⁴，选定 h = {p['h']:.7g} m⁻³。两面用相同的石英色散、3.125 μm 横向采样和 16 nm 高度量化。",'', '5 个设计波长 × 4 个原输入比较 9 个系数（含零），按最大峰超差、最坏 L2、平均 L2 顺序选优。其余面形、全部间距、焦度、照明、入瞳、PB 载波和相机固定。新两输入是预先锁定周期和方位的非共线双频，沿用原双频图生成方式。新图不参与选面、选系数。', '', '## 数值检查','',f"关闭第二面后，端点与上一轮传播实现最大像素向量偏差 {max(f['kernel_zero_check'].values()):.3g}。两张新数字参考积分加密后最大变化 {max(read('quadrature.json')):.3%}。"]
    for arm in ['control','candidate']:
        g=[r for r in cs if r['arm']==arm];failed={(r['nm'],r['i']) for r in g if r['stable']!='True'};cases={(r['nm'],r['i']) for r in g};lines+=['',f"{('单面' if arm=='control' else '选定候选')}复核 {len(cases)} 个工况，各做固定窗口加密与固定间距扩窗，其中 {len(failed)} 项至少一次超过预定稳定条件。最大功率向量变化 {max(float(r['change']) for r in g):.3%}。"]
    lines+=['','完整工况见 `metrics.csv`，两网格的逐项判断见 `checks.csv`。未加密工况仅有生产网格成绩。结论限本批处方、有限输入和波长，实际材料、效率和公差尚未标定。','', '## 复现','', '在项目根目录运行 `python -B fourier_benchmark/second_surface/experiment.py`，再运行 `python -B fourier_benchmark/second_surface/report.py`。`protocol.json` 固定选面、搜索和测试规则，`baseline.json`、`selected.json` 和 `code.json` 记录冻结处方与代码指纹。`training.json` 按协议波长和输入顺序保存设计数据，`data/` 保存各批原始像素。复算环境沿用 `../accuracy/results/environment.json`。'];(D/'测试报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
