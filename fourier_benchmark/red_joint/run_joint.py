from core import *
from scipy.stats import qmc
from collections import defaultdict
import platform,traceback
finger=b.sha([old.filehash(p) for p in [D/'protocol.json',D/'core.py',D/'run_joint.py',S/'field.py',S/'references.npy',S/'footprint.json']]+[b.FP]);foot=json.loads((S/'footprint.json').read_text())['foot'];radii=np.max(np.array(list(foot.values()))[:,:,0],axis=0)*1e-3

def powers(v,j,w,ids,sub=4,width=8.):
    ids=list(ids);s,d,first,h=map(float,v);key=b.sha([finger,list(map(float,v)),j if h else None,float(w),ids,sub,width]);p=data/(key+'.npz')
    if not p.exists():
        if list(v)==oldvec and sub==4 and width==8. and max(ids)<10:a=archived(w)[ids]
        else:
            r=b.recipe('V2',s,d);r['h']*=first;b.torch.cuda.empty_cache();b.torch.backends.cuda.cufft_plan_cache.clear();a,_=field.images(r,float(w),ids,sub,width,j,h)
        old.store(p,a,key=key,vec=v,plane=-1 if j is None else j,nm=w,ids=ids,sub=sub,width=width)
    with np.load(p) as z:assert str(z['key'])==key;return z['power'],p.name

def evaluate(v,j,ws,ids):
    out=[]
    for w in ws:
        a,f=powers(v,j,w,ids)
        out.extend(dict(nm=float(w),i=i,file=f,idx=k,**b.score(refs[i],im,i)) for k,(i,im) in enumerate(zip(ids,a)))
    return out

def objective(rows):return [max(0.,max(x['peak_um'] for x in rows)-5),max(x['l2'] for x in rows),float(np.mean([x['l2'] for x in rows]))]
def screen(arm):
    ws=P['screen_nm']; cases=[]
    if arm=='geometry': candidates=[(None,[s,d,.35,0.]) for s in P['screen_shifts'] for d in P['screen_focus']]
    else:candidates=[(j,oldvec[:3]+[sign*min(P['h2_abs_cap_m-3'],P['screen_waves_at_rms']*580e-9/radii[j]**4)]) for j in range(1,len(radii)) for sign in [-1,1]]
    for j,v in candidates:
        rows=evaluate(v,j,ws,[2]);changes=[];align=[]
        for r in rows:
            a=np.load(data/r['file'])['power'][0];orig=archived(r['nm'])[2];delta=a-orig;target=refs[2]-orig;changes.append(b.m.rel(orig,a));align.append(float(np.vdot(delta,target)/np.vdot(target,target)))
        cases.append(dict(j=j,v=v,key=objective(rows),change=changes,residual_projection=align,rows=rows));write(arm+'_screen.json',cases);print(arm,'screen',len(cases),'/22',flush=True)
    eligible=[c for c in cases if max(c['change'])>1e-6];assert eligible;return min(eligible,key=lambda c:c['key'])

def train(arm,seed):
    j=seed['j'];unit=abs(seed['v'][3]) if j is not None else 0.;nd=4 if j is not None else 2;box=np.array([P['shift_range'],P['d_range'],P['first_factor_range'],P['second_scale_range']][:nd]);rng=qmc.LatinHypercube(nd,seed=P['seed']);u=rng.random(10);pts=[oldvec,seed['v']];records=[]
    def vec(x):return [float(x[0]),float(x[1]),float(x[2]) if nd==4 else .35,float(x[3]*unit) if nd==4 else 0.]
    pts.extend(vec(x) for x in qmc.scale(u,box[:,0],box[:,1]));
    for k in range(16):
        if k==12:
            best=min(records,key=lambda t:t['key'])['v'];c=np.array(best[:2] if nd==2 else best[:3]+[best[3]/unit]);rnd=qmc.LatinHypercube(nd,seed=P['seed']+1).random(4);pts.extend(vec(x) for x in np.clip(c+(rnd-.5)*.45*(box[:,1]-box[:,0]),box[:,0],box[:,1]))
        v=pts[k];rows=evaluate(v,j,P['design_nm'],P['design_ids']);records.append(dict(v=v,j=j,key=objective(rows),rows=rows));write(arm+'_training.json',records);print(arm,'design',k+1,'/16',records[-1]['key'],flush=True)
    return min(records,key=lambda t:t['key'])

def run():
    assert b.DEV=='cuda';assert len(old.waves)==82;diagnose();write('manifest.json',dict(fingerprint=finger,gpu=b.torch.cuda.get_device_name(),python=sys.version,numpy=np.__version__,torch=b.torch.__version__,protocol=P),True)
    r=b.recipe('V2',*oldvec[:2]);r['h']*=oldvec[2];assert r==old.base
    # Validate base implementation before trusting differences.
    a,_=field.images(r,780.,[2],4,8.);err=b.m.rel(archived(780)[2],a[0]);assert err<1e-5;write('kernel_check.json',{'relative_vector_change':err})
    seals=list(b.BLIND)+old.P['new_holdout']+P['holdout'];write('input_lock.json',{'pairs':seals,'reference_inputs_0_9':old.filehash(S/'references.npy')},True)
    seeds={arm:screen(arm) for arm in ['joint','geometry']};frozen={'base':dict(v=oldvec,j=None)}
    for arm in ['geometry','joint']:
        rec=train(arm,seeds[arm]);frozen[arm]=dict(v=rec['v'],j=rec['j'])
    write('selected.json',frozen,True)
    # All choices frozen before calculating new test references/scores.
    b.BLIND[:]=seals;quad=[]
    for i in [4,5]:
        a=b.blind_ref(i,16);quad.append(b.m.rel(a,b.blind_ref(i,8)));refs.append(a)
    assert max(quad)<.005;write('quad.json',quad);np.save(D/'references.npy',refs)
    joint=frozen['joint'];v=joint['v'];ab=[]
    for label,vec in [('geometry_at_joint',v[:2]+oldvec[2:]),('joint_no_second',v[:3]+[0.]),('shapes_at_base_geometry',oldvec[:2]+v[2:]),('joint',v)]:
        ab.extend(dict(arm=label,**z) for z in evaluate(vec,joint['j'],P['design_nm'],P['design_ids']))
    csvout('ablation.csv',ab);allrows=[];checks=[];summary={}
    for arm,r in frozen.items():
        v,j=r['v'],r['j'];rows=[]
        for k,w in enumerate(old.waves):
            ids=([list(range(10)),[10,11]] if v==oldvec else [list(range(12))]);
            for group in ids:rows.extend(evaluate(v,j,[w],group))
            if (k+1)%10==0:print(arm,'full',k+1,'/82',flush=True)
        assert len({(z['nm'],z['i']) for z in rows})==984;allrows.extend(dict(arm=arm,**z) for z in rows);csvout('metrics.csv',allrows);worst=max(rows,key=lambda z:z['l2']);summary[arm]={k:{'n':len(g),'worst':max(g,key=lambda z:z['l2']),'passed':sum(z['grid_pass'] for z in g),'min_eff':min(z['eff'] for z in g)} for k,g in [('all',rows),('old',[z for z in rows if z['i']<10]),('holdout',[z for z in rows if z['i']>=10])]};write('production.json',summary)
        target={(worst['nm'],worst['i'])};
        for w in [380.,580.,780.]:target.add((w,max([x for x in rows if x['nm']==w],key=lambda z:z['l2'])['i']))
        for sense in [False,True]:
            g=[x for x in rows if (x['l2']<=.1)==sense];
            if g:z=min(g,key=lambda x:abs(x['l2']-.1));target.add((z['nm'],z['i']))
        for w,i in sorted(target):
            z=next(x for x in rows if x['nm']==w and x['i']==i);o=np.load(data/z['file'])['power'][z['idx']]
            for sub,width in P['checks']:
                a,f=powers(v,j,w,[i],sub,width);a=a[0];c=b.score(refs[i],a,i);ch=b.m.rel(o,a);sh=max(b.offsets(o,a,i));checks.append(dict(arm=arm,nm=w,i=i,sub=sub,width=width,file=f,l2=c['l2'],change=ch,shift=sh,stable=ch<=.01 and sh==0 and c['grid_pass']==z['grid_pass']))
            csvout('checks.csv',checks)
    assert len(allrows)==2952;write('complete.json',dict(rows=len(allrows),summary=summary,unstable=[z for z in checks if not z['stable']]));lines=['# 红端联合优化结果','','生产网格：每组 82 个波长 × 12 输入。正式门槛为相对 L2 ≤10%、峰偏 ≤5 μm。','', '| 组别 | 合格/总数 | 最坏误差 | 波长/输入编号 | 该工况峰偏/窗口效率 | 新盲测最坏误差 |','|---|---:|---:|---|---|---:|'];
    for arm,g in summary.items():
        z=g['all']['worst'];lines.append(f"| {arm} | {g['all']['passed']}/984 | {z['l2']:.3%} | {z['nm']:g} nm / {z['i']} | {z['peak_um']:g} μm / {z['eff']:.2%} | {g['holdout']['worst']['l2']:.3%} |")
    lines+=['','base＝旧处方；geometry＝仅调中继位置与焦度；joint＝同时允许两处已有面调整四次项。只对本次搜索与仿真条件有效。实际可加工面形尚未标定。',f"网格复核记录 {len(checks)} 条，未通过 {sum(not z['stable'] for z in checks)} 条；逐项见 checks.csv，未加密项仅报生产网格。",'同处方消融见 ablation.csv；新输入不参与选面、调参或消融选优。'];(D/'测试报告.md').write_text('\n'.join(lines),encoding='utf8');print('DONE',flush=True)
if __name__=='__main__':
    try:run()
    except Exception as e:write('failure.json',dict(error=repr(e),trace=traceback.format_exc()));raise
