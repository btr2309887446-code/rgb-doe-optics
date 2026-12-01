from pathlib import Path
import os,sys,json,csv,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent/'second_surface';P=json.loads((D/'protocol.json').read_text(encoding='utf-8-sig'));sys.path.insert(0,str(S));import common as old,field
b=old.b;refs=list(np.load(S/'references.npy'));oldvec=P['old'];data=D/'data';data.mkdir(exist_ok=True)
def write(name,obj,lock=False):
    p=D/name;t=p.with_suffix('.tmp');text=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)
    if lock and p.exists():assert json.loads(p.read_text(encoding='utf8'))==json.loads(text),name;return
    t.write_text(text,encoding='utf8');t.replace(p)
def read(name):return json.loads((D/name).read_text(encoding='utf8'))
def csvout(name,rows):
    p=D/name;t=p.with_suffix('.tmp');
    with t.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    t.replace(p)
def archived(w):
    with np.load(S/'data'/f'base_{w:g}.npz') as z:a=z['power']
    with np.load(S/'data'/f'hold_base_{w:g}.npz') as z:return np.concatenate([a,z['power']])
def diagnose():
    x,y=np.meshgrid(b.m.Z*1e6,b.m.Z*1e6); carrier=b.m.K*5/b.m.L*1e6;sep=b.m.K/80e-6*1e6;rows=[]
    for w in [680,700,740,780]:
        ar=archived(w)
        for i in [2,3]:
            ref=refs[i];a=ar[i]; e=(a-ref)**2; masks=[(k,(x-carrier-k*sep)**2+y*y<=30**2) for k in ([-1,0,1] if i==2 else [0])]; masks.append(('rest',~np.logical_or.reduce([v for k,v in masks])))
            for k,m in masks:
                def stats(img):
                    v=img[m];t=v.sum();cx=v@x[m]/t;cy=v@y[m]/t;return float(t),float(np.sqrt(v@((x[m]-cx)**2+(y[m]-cy)**2)/t))
                p,r=stats(ref);q,s=stats(a);rows.append(dict(nm=w,i=i,region=k,ref_power=p,sim_power=q,delta_pp=100*(q-p),ref_rms_um=r,sim_rms_um=s,squared_error_share=e[m].sum()/e.sum(),whole_l2=b.m.rel(ref,a)))
    csvout('diagnosis.csv',rows)
if __name__=='__main__':diagnose()
