from pathlib import Path
import json,sys,os,hashlib,csv
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
D=Path(__file__).resolve().parent; A=D.parent/'accuracy';sys.path.insert(0,str(A));import run as b
from memory_safe import limited
import numpy as np
P=json.loads((D/'protocol.json').read_text(encoding='utf-8-sig')); runs=D/'data';runs.mkdir(exist_ok=True)
base=b.recipe('V2',.8,-.042);base['h']*=.35
old=json.loads((D.parent/'limit_probe/V2_local_selected.json').read_text());assert old['h']==.35 and old['d']==-.042
waves=b.m.WAVES['visible']; assert len(waves)==82
def save(name,obj):
    f=D/name;t=f.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(f)
def freeze(name,obj):
    f=D/name
    if f.exists():assert json.loads(f.read_text(encoding='utf8'))==obj,name
    else:save(name,obj)
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def store(p,a,**kw):
    assert a.shape[1:]==(128,128) and np.isfinite(a).all() and a.min()>=0
    t=p.with_suffix('.tmp');
    with t.open('wb') as f:np.savez_compressed(f,power=a,**kw)
    t.replace(p)
def baseline():
    freeze('baseline.json',{'recipe':base,'frozen_fingerprint':b.FP,'protocol':filehash(D/'protocol.json')});rows=json.loads((D.parent/'limit_probe/V2_local_check.json').read_text());cached={r['nm']:r['file'] for r in rows};ids=list(range(8))
    for k,w in enumerate(waves):
        p=runs/f'base_{w:g}.npz'
        if not p.exists():
            if w in cached:
                with np.load(D.parent/'limit_probe/cache'/cached[w]) as z:
                    assert json.loads(str(z['recipe']))==base and list(z['ids'])==ids and z['sub']==4 and z['width']==8 and z['nm']==w; a=z['power']
            else:a,_=limited(base,float(w),ids,4,8.)
            store(p,a,ids=ids,nm=w)
        if (k+1)%10==0:print('baseline',k+1,'/82',flush=True)
if __name__=='__main__':baseline()
