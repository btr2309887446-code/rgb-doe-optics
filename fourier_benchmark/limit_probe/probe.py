"""Finite-family minimax certificate and fixed-geometry endpoint probe (run from any cwd)."""
from pathlib import Path
import sys, json, csv, os, math
os.environ['OPENBLAS_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'accuracy'))
import run as base
from memory_safe import limited
import numpy as np

def put(name,obj):
    p=D/name; t=p.with_suffix('.tmp'); t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def get(p):return json.loads(p.read_text(encoding='utf8'))

def certificate():
    rows=list(csv.DictReader((base.OUT/'metrics.csv').open(encoding='utf-8-sig'))); out={}
    for tag in ['N2','V2']:
        trials=get(base.OUT/(tag+'_design.json')); frozen=get(base.OUT/(tag+'_frozen.json')); sel=[r for r in rows if r['tag']==tag];assert len(sel)==8*len(base.m.WAVES[base.BAND[tag]])
        assert all(t['objective'][0]==0 for t in trials); witness=min(trials,key=lambda t:t['objective'][1]);assert witness['recipe']==frozen
        upper=max(float(r['l2']) for r in sel);lower=witness['objective'][1];assert upper+1e-10>=lower and max(float(r['peak_um']) for r in sel)<=5
        out[tag]=dict(count=len(trials),lower=lower,upper=upper,peak=max(float(r['peak_um']) for r in sel),n=len(sel),next_training=sorted(t['objective'][1] for t in trials)[1])
    put('certificate.json',out);print(out,flush=True)

def calc(tag,d,h,w,ids,sub=4,width=8.):
    r=base.recipe(tag,.8,d);r['h']*=h
    key=base.sha([base.FP,r,float(w),ids,sub,width]);p=D/'cache'/(key+'.npz');p.parent.mkdir(exist_ok=True)
    if not p.exists():
        a,_=limited(r,w,ids,sub,width);t=p.with_suffix('.tmp');
        with t.open('wb') as f:np.savez_compressed(f,power=a,ids=ids,key=key,recipe=json.dumps(r),nm=w,sub=sub,width=width)
        t.replace(p)
    with np.load(p) as z:
        assert str(z['key'])==key;a=z['power']
    ref=np.load(base.OUT/'references.npy');v=[base.score(ref[i],im,i) for i,im in zip(ids,a)]
    return [dict(i=i,nm=float(w),l2=s['l2'],peak=s['peak_um'],eff=s['eff'],file=p.name) for i,s in zip(ids,v)]

def probe():
    result={}; protocol=dict(s=.8,design_inputs=[2],scales=[.8,1.,1.2],offsets=[-.036,-.024,-.012],design_waves='two band endpoints',validation_inputs=list(range(8)),validation_waves='two endpoints, center and two off-design midpoints on original grid',grids='production sub=4, width=8 mm; no convergence claim');put('protocol.json',protocol)
    for tag in ['N2','V2']:
        band=base.BAND[tag];grid=base.m.WAVES[band];ws=[float(grid[0]),float(grid[-1])]; trials=[]
        for h in protocol['scales']:
            for d in protocol['offsets']:
                v=sum((calc(tag,d,h,w,[2]) for w in ws),[]);trials.append(dict(h=h,d=d,scores=v));print(tag,h,d,[round(s['l2']*100,2) for s in v],flush=True);put(tag+'_screen.json',trials)
        best=min(trials,key=lambda r:(max(0,max(z['peak'] for z in r['scores'])-5),max(z['l2'] for z in r['scores'])));h,d=best['h'],best['d']; sel=([488,542.375,560.5,578.625,633] if tag=='N2' else [380,475,580,685,780]);assert all(w in grid for w in sel);put(tag+'_selected.json',dict(d=d,h=h,waves=sel));v=sum((calc(tag,d,h,w,list(range(8))) for w in sel),[]);put(tag+'_check.json',v); result[tag]=dict(h=h,d=d,max=max(v,key=lambda s:s['l2']),peak=max(z['peak'] for z in v),n=len(v));put('probe.json',result);print(result[tag],flush=True)
if __name__=='__main__':certificate();probe()
