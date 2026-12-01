"""Independent coverage, topology, score and selection checks; run after run.py."""
from protocol import *
import csv,itertools
from collections import Counter
from functools import lru_cache
OUT=HERE/'results'
def load(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def rows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(maxsize=24)
def images(file):
    with np.load(OUT/file) as z:return z['power']
def audit():
    done=load('complete.json');refs=np.load(OUT/'references.npy'); assert np.array_equal(refs[:6],REF)
    data=rows('metrics.csv');checks=rows('checks.csv'); assert len(data)==done['metrics']==2872
    key=lambda r:(r['tag'],float(r['nm']),int(r['i']))
    records={key(r):r for r in data}; chk={key(r):r for r in checks};assert len(chk)==len(checks) and len(records)==len(data)
    lines=['# 保留元件数的傅里叶功率精度测试','',
           '每波段一套冻结光路，相机、孔径及输入未改。N0 为窄带无面形对照；N1 为固定理想光程；N2 为有色散及采样的石英浮雕模型。V1/V2 分别为全可见光无/有浮雕候选。', '',
           '| 候选 | 数据集 | 生产网格合格/总数 | 最坏输入 / nm | 功率误差（归档→本次） | 峰偏 / μm | 窗口效率 | 已复核 / 未稳定 |','|---|---|---:|---|---:|---:|---:|---:|']
    detail=[]; names=m.NAMES+['blindA','blindB']
    for tag,b in BAND.items():
        r=load(tag+'_frozen.json'); assert sha(r)==sha(recipe(tag,r['shift'],r['power_offset']))
        w=m.WAVES[b];g=[x for x in data if x['tag']==tag]
        assert {key(x)[1:] for x in g}==set(itertools.product(w,range(8)))
        if tag!='N1':
            trials=load(tag+'_design.json');assert len(trials)==9 and min(trials,key=lambda t:t['objective'])['recipe']==r
        for cond,label in [(lambda i:i<6,'原六输入'),(lambda i:i>=6,'新盲测')]:
            group=[x for x in g if cond(int(x['i']))];v=max(group,key=lambda x:float(x['l2']));sub=[chk[key(x)] for x in group if key(x) in chk];fail=sum(x['stable']=='False' for x in sub)
            lines.append(f"| {tag} | {label} | {sum(x['grid_pass']=='True' for x in group)}/{len(group)} | {names[int(v['i'])]} / {float(v['nm']):g} | {float(v['original_l2']):.2%} → {float(v['l2']):.2%} | {float(v['peak_um']):g} | {float(v['eff']):.2%} | {len(sub)} / {fail} |")
        changes=np.array([float(x['l2'])-float(x['original_l2']) for x in g]);v=max(g,key=lambda x:float(x['l2'])-float(x['original_l2']))
        detail.append(f"- {tag}：中继位移因子 {r['shift']:+g}，指定镜面焦度变化 {r['power_offset']:+g} m⁻¹。全部 8 输入中，误差下降/上升超过 0.01 个百分点分别为 {sum(changes<-.0001)}/{sum(changes>.0001)} 项。最大误差增量 {changes.max()*100:+.3f} 个百分点（{float(v['nm']):g} nm，{names[int(v['i'])]}）。")
        for v in g:
            i=int(v['i']);a=images(v['file'])[int(v['array_index'])];z=score(refs[i],a,i)
            assert abs(float(v['l2'])-z['l2'])<1e-10 and str(z['grid_pass'])==v['grid_pass']
            if .09<=z['l2']<=.11:assert key(v) in chk
            if key(v) in chk:
                c=chk[key(v)];stable=True
                for t in ('fine','wide'):
                    im=images(c[t+'_file'])[int(c[t+'_index'])];stable &= m.rel(a,im)<=.01 and max(offsets(a,im,i))==0 and score(refs[i],im,i)['grid_pass']==z['grid_pass']
                assert str(stable)==c['stable']
    lines+=['','“合格”仅指生产网格；相邻网格结果变化超 1%、指定峰跨像素或合格判断翻转，均计为未稳定。未复核点不推定已收敛。', '',*detail,'',
            '## 适用范围','', '本次搜索范围为固定的 3 个中继平移量 × 3 个指定镜面焦度变化量。两片中继镜一起平移，保持镜间距和总长；窄带首片或全带第二中继出射镜的焦度变化是跨波段共用的常数。每种候选按 5 个设计波长 × 4 种原输入的二维角谱相机功率打分；选择时先限制峰偏再比较最坏误差。九点离散搜索不代表全局最优。', '',
            'N2/V2 的修正面为 3.125 μm 横向采样、16 nm 高度量化的假设石英浮雕，使用归档 Step 8 的熔融石英折射率模型。高度步长是设计假设；没有证据表明现有首片采用这种基底或工艺。归档二次焦度仍采用规定的仿射模型。没有计入未知的材料吸收、PB 偏振转换损失及装调公差，结果不构成器件验收。', '',
            '原六输入含已看过的双频和旋转条纹。两张新盲测图各含非共线、非整数周期的双频，记录两个正一级的位置与功率比；生成规则在扫描前固定，全部候选冻结后才评分。报告未将有限输入和离散波长的覆盖解释为一般算符误差上界。','',
            '逐图比较与原始数组索引见 metrics.csv，复核向量、峰移和稳定性见 checks.csv；训练记录在各候选的 design.json。运行 `python -B fourier_benchmark/accuracy/memory_safe.py` 续算，结束后运行 `python -B fourier_benchmark/accuracy/report.py` 重建并审计本报告。']
    (OUT/'测试报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print('Verified',len(records),'rows and',len(chk),'stability verdicts.')
if __name__=='__main__':audit()
