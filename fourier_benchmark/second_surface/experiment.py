"""Full-band matched one-vs-two phase-surface experiment; resume with python -B experiment.py."""
from common import *
import field,platform,time
from collections import defaultdict

def cached(name,w,ids,plane,h,sub=4,width=8.):
    p=runs/(name+'.npz'); key=b.sha([base,b.FP,code,w,ids,plane,h,sub,width])
    if not p.exists():
        b.torch.cuda.empty_cache();b.torch.backends.cuda.cufft_plan_cache.clear()
        a,_=field.images(base,w,ids,sub,width,plane,h);store(p,a,ids=ids,nm=w,key=key)
    with np.load(p) as z:
        assert str(z['key'])==key and list(z['ids'])==ids;return z['power']
def data_base(w):
    with np.load(runs/f'base_{w:g}.npz') as z:
        assert list(z['ids'])==list(range(8)) and z['nm']==w;return z['power']
def table(name,rows):
    p=D/name;t=p.with_suffix('.tmp');
    with t.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    t.replace(p)
def log(s):print(s,flush=True)
code={p.name:filehash(p) for p in [D/'protocol.json',D/'field.py',D/'experiment.py',D/'common.py']}

def main():
    assert b.DEV=='cuda';freeze('code.json',code);baseline(); oldrefs=list(np.load(b.OUT/'references.npy')); assert len(oldrefs)==8
    # Score frozen control before any model choice; no new holdout results yet.
    oldrows=[dict(nm=float(w),i=i,**b.score(oldrefs[i],a,i)) for w in waves for i,a in enumerate(data_base(w))];table('control_656.csv',oldrows)
    foot={};matches={}
    for w in [380.,780.]:
        a,f=field.images(base,w,[2],4,8.,foot=True);foot[str(w)]=f[0].tolist();matches[str(w)]=b.m.rel(data_base(w)[2],a[0]);assert matches[str(w)]<1e-5
    rr=np.array(list(foot.values()))[:,:,0];contrast=np.abs(rr[1]**4-rr[0]**4);j=1+int(np.argmax(contrast[1:]));rad=rr[:,j].max()*1e-3
    freeze('footprint.json',dict(plane_1based=j+1,units=['rms_mm','transmitted_fraction'],foot=foot,contrast_mm4=contrast.tolist(),kernel_zero_check=matches));log(f'selected physical plane {j+1}')
    tested=[]; ids=P['design_ids'];
    for k,q in enumerate(P['phase_waves_at_larger_rms']):
        h=q*580e-9/rad**4; vals=[]
        for nm in P['design_waves']:
            w=float(nm);a=cached(f'train_{k}_{w:g}',w,ids,j,h) if q else data_base(w)[ids];vals.extend(b.score(oldrefs[i],im,i) for i,im in zip(ids,a))
        key=[max(0,max(v['peak_um'] for v in vals)-5),max(v['l2'] for v in vals),float(np.mean([v['l2'] for v in vals]))];tested.append(dict(q=q,h=h,key=key,cases=vals));save('training.json',tested);log(f'design {k+1}/9: {key}')
    chosen=min(tested,key=lambda t:t['key']);h=chosen['h'];freeze('selected.json',dict(plane_1based=j+1,h=h,q=chosen['q'],phase='signed optical path at 580 nm = h*r^4',recipe=base));log(f'frozen second coefficient {h}')
    # Holdout references and scores only after freeze. Extend the inherited shared basis list in this process, not the source archive.
    if len(b.BLIND)==2:b.BLIND.extend(P['new_holdout'])
    assert len(b.BLIND)==4;refs=oldrefs[:];quad=[]
    for i in [2,3]:
        a=b.blind_ref(i,16);quad.append(b.m.rel(a,b.blind_ref(i,8)));refs.append(a)
    assert max(quad)<.005;np.save(D/'references.npy',refs);save('quadrature.json',quad); metrics=[]
    for k,w in enumerate(waves):
        w=float(w);old=np.concatenate([data_base(w),cached(f'hold_base_{w:g}',w,[8,9],None,0.)]);new=cached(f'two_{w:g}',w,list(range(10)),j,h) if h else old
        for arm,img in [('control',old),('candidate',new)]:
            for i,im in enumerate(img):metrics.append(dict(arm=arm,nm=w,i=i,**b.score(refs[i],im,i)))
        if (k+1)%10==0:log(f'full evaluation {k+1}/82')
    assert len(metrics)==1640;table('metrics.csv',metrics);checks=[];summary={}
    for arm in ['control','candidate']:
        rows=[r for r in metrics if r['arm']==arm];worst=max(rows,key=lambda v:v['l2']); hold=[r for r in rows if r['i']>=8];summary[arm]={key:dict(n=len(g),passed=sum(bool(r['grid_pass']) for r in g),worst=max(g,key=lambda v:v['l2']),max_peak=max(v['peak_um'] for v in g)) for key,g in [('all',rows),('old',[r for r in rows if r['i']<8]),('holdout',hold)]}
        targets=defaultdict(set);targets[worst['nm']].update(range(10))
        for w in (380.,580.,780.):targets[w].add(max((r for r in rows if r['nm']==w),key=lambda r:r['l2'])['i'])
        for c in [True,False]:
            g=[r for r in rows if (r['l2']<=.1)==c];
            if g:
                r=min(g,key=lambda r:abs(r['l2']-.1));targets[r['nm']].add(r['i'])
        for w,which in sorted(targets.items()):
            ii=sorted(which);isnew=arm=='candidate' and h!=0; j0=j if isnew else None;h0=h if isnew else 0.;src='candidate' if isnew else 'control'
            if isnew:orig=cached(f'two_{w:g}',w,list(range(10)),j,h)[ii]
            else:orig=np.concatenate([data_base(w),cached(f'hold_base_{w:g}',w,[8,9],None,0.)])[ii]
            for sub,width in [(5,8.),(4,9.6)]:
                # Split large mixed-grid jobs by input, retaining independent restart points.
                for idx,i in enumerate(ii):
                    im=cached(f'check_{src}_{w:g}_{i}_{sub}_{width:g}',w,[i],j0,h0,sub,width)[0];o=orig[idx];r=b.score(refs[i],im,i);ch=b.m.rel(o,im);shift=max(b.offsets(o,im,i));p=b.score(refs[i],o,i);checks.append(dict(arm=arm,nm=w,i=i,sub=sub,width=width,change=ch,peak_shift=shift,l2=r['l2'],stable=ch<=.01 and shift==0 and r['grid_pass']==p['grid_pass']))
            table('checks.csv',checks)
    summary['grid']={arm:{'checks':len(x),'failed':sum(not r['stable'] for r in x)} for arm in ['control','candidate'] for x in [[r for r in checks if r['arm']==arm]]};save('summary.json',summary);log('COMPLETED')
if __name__=='__main__':main()
