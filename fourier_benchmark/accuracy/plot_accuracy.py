"""Plot archived production-grid measurements; no propagation or fitting."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parent/'results'; prev=R.parents[1]/'run'
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font)); plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titlelocation':'left','axes.titlesize':13})
with (R/'metrics.csv').open(encoding='utf-8-sig') as f: rows=[r for r in csv.DictReader(f) if int(r['i'])<6]
fig,axs=plt.subplots(1,2,figsize=(10.8,4.3),sharey=True,layout='constrained')
for ax,(title,pairs) in zip(axs,[('窄带  |  488–633 nm',[('N2','original_l2','原处方','#717984'),('N2','l2','N2 石英面形','#007e75')]),('全可见光  |  380–780 nm',[('V1','original_l2','原处方','#717984'),('V1','l2','V1 调中继','#236aad'),('V2','l2','V2 中继＋面形','#b74918')])]):
    ax.axhspan(0,10,color='#eaf5ed');ax.axhline(10,color='#527858',ls='--',lw=1.3,label='10% 验收线')
    for tag,key,name,color in pairs:
        m={}
        for r in rows:
            if r['tag']==tag:m.setdefault(float(r['nm']),[]).append(100*float(r[key]))
        x=sorted(m);assert all(len(m[w])==6 for w in x); y=[max(m[w]) for w in x];ax.plot(x,y,color=color,lw=2.4,label=name); j=int(np.argmax(y));ax.scatter(x[j],y[j],color=color,s=24,clip_on=False,zorder=4)
    ax.set(title=title,xlabel='波长 (nm)',ylim=(0,36),xlim=(min(x),max(x)));ax.grid(axis='y',alpha=.18);ax.legend(loc='upper left',ncol=2,fontsize=8)
axs[0].set_ylabel('六种原输入中最大像素功率误差 (%)');fig.suptitle('固定光路在各波长的误差  ·  生产网格',fontweight='bold',fontsize=15);fig.savefig(R/'accuracy_spectra.png',dpi=165);plt.close(fig)
r=next(r for r in rows if r['tag']=='N2' and float(r['nm'])==633 and r['i']=='2'); a=np.load(R/'references.npy')[2]; b=np.load(prev/'power/narrow/archive/633.00000000_asm_s4_w8.npz')['power'][2]; c=np.load(R/r['file'])['power'][int(r['array_index'])]; v=np.array([a,b,c])*100
# Cropping for display only. Full-frame L2 in titles, no per-panel normalization.
fig,axs=plt.subplots(1,3,figsize=(10,3.85),sharex=True,sharey=True,layout='constrained');
for ax,img,title in zip(axs,v,['数字参考','原处方  |  全图误差 32.52%','N2 面形  |  全图误差 9.13%']):
    im=ax.imshow(img,origin='lower',extent=(-320,320,-320,320),interpolation='nearest',vmin=0,vmax=v.max(),cmap='magma');ax.set(xlim=(-10,45),ylim=(-25,25),title=title,xlabel='相机 x (μm)');ax.set_xticks([0,10,20,30,40]);ax.set_yticks([-20,-10,0,10,20]);
axs[0].set_ylabel('相机 y (μm)');fig.colorbar(im,ax=axs,label='单像素功率 / 入射功率 (%)',shrink=.82);fig.suptitle('中央光斑放大  ·  633 nm，80 μm 条纹，每格 5 μm',fontsize=14,fontweight='bold');fig.savefig(R/'accuracy_spot.png',dpi=165);plt.close(fig)
