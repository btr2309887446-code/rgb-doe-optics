"""Audit saved checkpoints, export metrics, and render the Chinese results report."""
from verify import *
from collections import Counter
from figures import spectra_plot
import itertools,platform,subprocess

BANDS={'narrow':'488–633 nm','visible':'380–780 nm'}
DESIGNS={'archive':'归档','two':'2 层无中继','bare3':'3 层无中继','bare4':'4 层无中继','relay':'同层数含中继重优化'}
def label(b,d):return DESIGNS.get(d,'4 层无中继' if b=='narrow' else '8 层无中继')
def location(r):return f"{r['nm']:g} nm / {r['input']}"
def report():
    checked={};sources=list(OUT.glob('checks_*.csv'));assert len(sources)==4
    for src in sources:
        for r in csv.DictReader(src.open(encoding='utf-8-sig')):checked[r['band'],r['design'],r['method'],float(r['nm']),r['input']]=r
    groups={}; metrics=[];manifest=[]; stats=[]; audits=[]; pending=[]; hashes={}
    for b,ds in read('prescriptions.json').items():
        for d,g in ds.items():
            for method in ('fresnel','asm'):
                waves=WAVES[b] if method=='fresnel' or d=='archive' else checkpoints(b,d,'fresnel')
                check_waves=choose(b,d,method)
                expected=set((float(w),SUB,WIDTH) for w in waves)|set(itertools.product(check_waves,[5],[WIDTH]))|set(itertools.product(check_waves,[SUB],[9.6]))|set(itertools.product(check_waves,[SUB],[WIDTH]))
                rows=[]
                for w,sub,width in sorted(expected):
                    p=storage(b,d,w,method,sub,width);key=str(p.relative_to(OUT)).replace('\\','/')
                    if not p.exists():pending.append(key);continue
                    hashes[key]=sha(p)
                    with np.load(p,allow_pickle=False) as raw:
                        assert float(raw['nm'])==w and str(raw['prescription'])==g['sha256'] and int(raw['sub'])==sub and float(raw['width_mm'])==width
                        a=raw['power'];assert a.shape==(6,N,N) and np.isfinite(a).all();sec=float(raw['seconds']);vram=float(raw['vram_mib'])
                    manifest.append(dict(file=key,sha256=hashes[key],seconds=sec,vram_mib=vram,recipe=g['sha256'],inputs=6))
                    for i,img in enumerate(a):
                        name=NAMES[i];s=score(REF[i],img,i);ck=checked.get((b,d,method,w,name))
                        level='production' if sub==SUB and width==WIDTH else 'refinement'
                        status=('未逐点复核' if ck is None else ('稳定' if ck['stable']=='True' else '数值未定')) if level=='production' else '加密对照'
                        row=dict(band=b,design=d,method=method,nm=w,input=name,grid=level,sub=sub,width_mm=width,**s,numeric_status=status,raw_file=key,array_index=i,recipe_sha256=g['sha256']);metrics.append(row)
                        if level=='production' and w in waves:rows.append(row)
                        if w in check_waves:assert ck is not None,(b,d,w,method,name)
                groups[b,d,method]=rows
                assert len(rows)==6*len(waves),(b,d,method,len(rows))
                maxe=max(rows,key=lambda r:r['l2']);maxp=max(rows,key=lambda r:r['peak_um']);mine=min(rows,key=lambda r:r['eff']);counts=Counter(r['numeric_status'] for r in rows)
                stats.append(dict(band=b,design=d,method=method,total=len(rows),pass_count=sum(r['grid_pass'] for r in rows),stable_pass=sum(r['grid_pass'] and r['numeric_status']=='稳定' for r in rows),undetermined=counts['数值未定'],unchecked=counts['未逐点复核'],worst_l2=maxe['l2'],worst_case=location(maxe),peak_at_worst=maxe['peak_um'],eff_at_worst=maxe['eff'],worst_status=maxe['numeric_status'],max_peak=maxp['peak_um'],max_peak_case=location(maxp),min_eff=mine['eff'],min_eff_case=location(mine)))
    assert not pending and sum(len(groups[b,'archive','asm']) for b in BANDS)==882
    write_csv(OUT/'metrics.csv',metrics);write_csv(OUT/'manifest.csv',manifest);write_csv(OUT/'summary.csv',stats)
    import matplotlib
    dump('resume.json',dict(pending=pending,complete_files=len(manifest),metric_rows=len(metrics),main_angular=882,commands='../README.md',matplotlib=matplotlib.__version__,driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),code_hash={p.name:sha(p) for p in ROOT.glob('*.py')}))
    val=read('validation.json');pilot=read('pilot.json');theory=read('design_checks.json');write_csv(OUT/'theory.csv',theory)
    text=['# 固定光路的宽波段傅里叶计算精度','',f'两套归档处方分别完成 390 和 492 个二维角谱工况。同一波段的六种输入共用一套冻结处方。下表列每套主处方在生产网格上像素功率相对 L2 误差最大的一次测试。效率为相机收到的功率占输入功率的比例，峰偏取指定衍射级次。','', '| 波段 | 最坏输入与波长 | 功率误差 | 峰偏 | 窗口效率 | 网格复核 |','|---|---|---:|---:|---:|---|']
    main=[s for s in stats if s['design']=='archive' and s['method']=='asm']
    for s in main:text.append(f"| {BANDS[s['band']]} | {s['worst_case']} | {s['worst_l2']:.2%} | {s['peak_at_worst']:.2f} μm | {s['eff_at_worst']:.2%} | {s['worst_status']} |")
    text+=['','任一输入的功率误差超过 10% 或指定峰位偏差超过 5 μm 即超限。峰位合格的光路仍可能把光分给错误的像素。下表另外列整段最大峰偏和最小效率；这些极值可以来自不同工况。','','| 波段 | 生产网格合格数 | 已复核稳定且合格 | 数值未定 | 未逐点复核 | 最大峰偏 | 最低效率 |','|---|---:|---:|---:|---:|---:|---:|']
    for s in main:text.append(f"| {BANDS[s['band']]} | {s['pass_count']}/{s['total']} | {s['stable_pass']} | {s['undetermined']} | {s['unchecked']} | {s['max_peak']:.2f} μm ({s['max_peak_case']}) | {s['min_eff']:.2%} ({s['min_eff_case']}) |")
    text+=['','## 数字答案和光学条件','','输入面为 3.2 mm 方孔径及 1 mm 高斯束腰，固定 PB 像素间距 3.125 μm，公共线性相位坡度对应每孔径 5 周期。相机固定在处方末端，128 × 128 像素，像素边长 5 μm。下游每个面的方孔径半宽 3.2 mm。理想偏振通道和探测器响应取一。六种振幅输入分别为双缝、160 μm 和 80 μm 周期条纹、非对称二维场、前述两条纹 2∶1 振幅叠加、旋转 30° 的 160 μm 条纹。处方只按矩阵优化。','', '数字参考在固定坐标 X 上计算 |F[u](X/K)|²/K² 并对相机像素积分，K = 1.121×10⁻⁸ m²。每像素功率除以同一物理输入的总功率。寻峰区域由解析谱线预定义并用参考图核查，光栅取正一级、双频分别取两个级次，以较大偏差评分；双缝和非对称场在整个窗口寻主峰。等高峰集取最近像素距离。局部寻峰半径为 30 μm，大幅展宽或丢失的级次要结合功率误差和原图判读。','', '## 单例和独立校验','', '![首例二维功率图和误差剖面](pilot.png)','',f"全带归档处方，560.5 nm、80 μm 条纹。相同 8.0 mm 计算窗口、每 PB 像素 4 点时，Fresnel 误差 {pilot[-2]['fresnel_l2']:.2%}，角谱误差 {pilot[-2]['l2']:.2%}。首例该配对计算耗时 {pilot[-2]['sec']:.2f} s，PyTorch 峰值分配 {pilot[-2]['mib']:.0f} MiB。固定每像素 4 点将计算窗口由 8.0 扩至 9.6 mm，角谱功率向量变化 {pilot[-1]['change']:.4%}。",'',f"参考积分在输入面及相机像素内从每维 8 点加密至 16 点，六种输入的最大相对变化为 {max(val['reference_change']):.4%}（限值 0.5%）。解析谱线与数字参考峰像素中心最大相差 {max(max(x) for x in val['analytic_peak_um'].values()):.3f} μm。waveprop 固定提交的 Rayleigh–Sommerfeld 直接积分与本程序单段角谱在 81 个点的复场相对差为 {val['direct']['field_relative_l2']:.3g}（限值 0.001）；两者都去除了轴上全局传播相位。",'', '生产网格为每 PB 像素 4 点、计算窗宽 8.0 mm。保持窗宽加密至 5 点，再保持 4 点将窗口扩大至 9.6 mm。两个向量变化均不超过 1%、指定峰不跨像素、联合合格判断不翻转时记为稳定。复核含端点、中心、最坏点及主处方最接近功率阈值两侧的波长。其余点保留生产网格测量。离散收敛检查没有给出全带误差上界。','', '## 减少层数和去掉中继','','同一波段中，各候选共用孔径、长度、5 μm 像素和输入。重优化的光焦度系数界限为 ±96 m⁻¹，使用 41 个设计节点、4 个初值，每个初值最多 230 次函数评估。归档处方冻结。参数数目为 n 个无色散系数、n 个色散系数加 n−1 个独立长度。中继的焦距由等效负距离决定，每段另含两片实体镜。','', '| 波段 | 处方 | 参数 / 中继镜片 | Fresnel 最坏 L2 | 角谱最坏 L2 | 角谱网格合格数 | 最坏点复核 |','|---|---|---:|---:|---:|---:|---|']
    for t in theory:
        b=t['band'];d=t['design']; f=next(s for s in stats if (s['band'],s['design'],s['method'])==(b,d,'fresnel'));a=next(s for s in stats if (s['band'],s['design'],s['method'])==(b,d,'asm'))
        text.append(f"| {BANDS[b]} | {label(b,d)} | {t['parameters']} / {t['relay_lenses']} | {f['worst_l2']:.2%} | {a['worst_l2']:.2%} | {a['pass_count']}/{a['total']} | {a['worst_status']} |")
    text+=['','候选角谱只覆盖各自端点、中心及 Fresnel 最坏波长（功率和峰偏分别取最坏）。候选间直接比较时，下面只使用两者角谱都算过的相同输入和波长。差值为后者最坏 L2 减前者最坏 L2，单位为百分点。','', '| 波段 | 两种方案（前 → 后） | 共同工况数 | 前者最坏 / 后者最坏 | 差值 |','|---|---|---:|---:|---:|']
    for b in BANDS:
        for first,second in [('relay','bare'),('bare','two'),('two','bare3'),('bare3','bare' if b=='narrow' else 'bare4')]:
            a={(r['nm'],r['input']):r['l2'] for r in groups[b,first,'asm']};c={(r['nm'],r['input']):r['l2'] for r in groups[b,second,'asm']};common=a.keys() & c.keys();v=max(a[k] for k in common);u=max(c[k] for k in common)
            text.append(f'| {BANDS[b]} | {label(b,first)} → {label(b,second)} | {len(common)} | {v:.2%} / {u:.2%} | {(u-v)*100:+.2f} |')
    text+=['','这些数值对应各自重新求解后的具体处方。有限次搜索不能排除同层数的其他解。表中光焦度与间距是计算模型参数，尚未经实物标定。','','## 理论尺度和相机功率','','每层光焦度对波长为仿射函数，所有距离固定。在输入面紧贴第一薄元件的 ABCD 模型中，B 的次数至多 n−1（第一片薄元件不改变 B 列），因而 r=λB/K−1 的次数至多 n 且 r(0)=−1。用切比雪夫多项式的区间极值得 max|r| ≥ 1/|Tₙ((a+b)/(b−a))|。含中继处方按矩阵等价的有效层数计数。具体处方的尺度最大值由端点和导数实根求得，并在 10,001 个波长上独立核对物理矩阵。输入侧曲率 A/(λB)、有限孔径和角谱传播还会影响相机功率。','', '| 波段 | 处方 | 尺度误差下界 | 处方最大尺度残差 | 相机角谱最坏功率误差 |','|---|---|---:|---:|---:|']
    for t in theory:
        b=t['band'];d=t['design'];text.append(f"| {BANDS[b]} | {label(b,d)} | {t['scale_lower']:.4g} | {t['scale_max']:.4g} | {max(r['l2'] for r in groups[b,d,'asm']):.2%} |")
    text+=['','## 数据与依据','','`metrics.csv` 按输入、波长、处方、传播方法及网格列出像素功率 L2、每个峰的偏差、窗口效率、形状 L1 以及双频功率比。双频比取两个指定圆盘的积分功率之比。`reference.npy` 依 protocol.json 的输入顺序存放六张数字答案。`raw_file` 和 `array_index` 定位逐像素功率。`summary.csv`、`theory.csv` 和 `checks_*.csv` 分别列出汇总、理论和收敛数据。`manifest.csv` 记录原始数据 SHA-256、计算耗时及显存，`resume.json` 保存代码指纹与剩余清单。运行方式见 [复现说明](../README.md)。','', '方法参考：Mínguez-Vega 等，Achromatic optical Fourier transformer with planar-integrated free-space optics，DOI 10.1364/AO.44.000229；Matsushima 与 Shimobaba，Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields，DOI 10.1364/OE.17.019662。本文使用周期 FFT 网格和单独的窗口加宽检验。独立直接积分来自 [waveprop 固定版本](https://github.com/ebezzam/waveprop/tree/84c3e7dd50c7193e4c069a7581740ecbf33a3167)。']
    spectra_plot(groups)
    details=['## 各输入的角谱误差与双频能量分配','','![两波段与两模型的逐波长误差](wavelengths.png)','','| 输入 | 窄带角谱最坏 L2（波长） | 全可见光角谱最坏 L2（波长） |','|---|---:|---:|']
    for name in NAMES:
        worsts=[max((r for r in groups[b,'archive','asm'] if r['input']==name),key=lambda r:r['l2']) for b in BANDS]
        details.append('| '+name+' | '+' | '.join(f"{r['l2']:.2%}（{r['nm']:g} nm）" for r in worsts)+' |')
    for b in BANDS:
        dual=[r for r in groups[b,'archive','asm'] if r['input']=='dual'];r=max(dual,key=lambda r:abs(r['dual_ratio']/r['dual_ref']-1))
        details+=['',f"{BANDS[b]} 的双频题，参考功率比为 {r['dual_ref']:.4f}。生产网格上比值偏离最大的一点在 {r['nm']:g} nm，测得 {r['dual_ratio']:.4f}（相对偏差 {abs(r['dual_ratio']/r['dual_ref']-1):.2%}），两级峰各偏 {r['peak1_um']:.2f}、{r['peak2_um']:.2f} μm。"]
    # Sections with multi-paragraph Markdown remain independently readable.
    flips=[r for r in checked.values() if r['design']=='archive' and r['method']=='asm' and r['crosses']=='True']
    if flips:
        details+=['','主处方角谱复核中，以下工况的合格判断随网格改变，均记为数值未定。','','| 波段 / 输入 | 波长 | 生产网格误差 | 加密误差 | 扩窗误差 |','|---|---:|---:|---:|---:|']
        for r in flips:details.append(f"| {BANDS[r['band']]} / {r['input']} | {float(r['nm']):g} nm | {float(r['base_l2']):.2%} | {float(r['fine_l2']):.2%} | {float(r['wide_l2']):.2%} |")
    where=text.index('## 减少层数和去掉中继');text[where:where]=details+['']
    (OUT/'测试报告.md').write_text('\n'.join(text)+'\n',encoding='utf8');print('Verified',len(manifest),'raw arrays,',len(metrics),'metric rows.',flush=True)
if __name__=='__main__':report()
