"""Atomic checkpoints per design, wavelength, grid and method."""
from model import *
from propagate import angular,fresnel,torch
import argparse,time
SUB=4; WIDTH=8.; REF=np.load(OUT/'reference.npy') if (OUT/'reference.npy').exists() else None
def storage(b,d,w,method,sub=SUB,width=WIDTH):
    return OUT/'power'/b/d/f'{w:.8f}_{method}_s{sub}_w{width:g}.npz'
def obtain(b,d,w,method,sub=SUB,width=WIDTH):
    dest=storage(b,d,w,method,sub,width);dest.parent.mkdir(parents=True,exist_ok=True)
    g=read('prescriptions.json')[b][d]; path=g['physical'];signature=g['sha256']
    if dest.exists():
        with np.load(dest) as data:
            assert str(data['prescription'])==signature
            a=data['power']; assert a.shape==(6,N,N) and np.isfinite(a).all();return a
    start=time.monotonic()
    if method=='asm':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();a=angular(path,w,range(6),sub,width)
    else:a=fresnel(path,w,sub,width)
    assert a.shape==(6,N,N) and np.isfinite(a).all() and a.min()>=0
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,power=a.astype('float32'),nm=w,sub=sub,width_mm=width,prescription=signature,seconds=time.monotonic()-start,vram_mib=torch.cuda.max_memory_allocated()/2**20 if method=='asm' else 0);tmp.replace(dest);return a
def checkpoints(b,d,method):
    waves=WAVES[b]; top_l2=(-1,None);top_peak=(-1,None)
    for w in waves:
        a=obtain(b,d,w,method);rows=[score(REF[i],v,i) for i,v in enumerate(a)]
        e=max(r['l2'] for r in rows);p=max(r['peak_um'] for r in rows)
        if e>top_l2[0]:top_l2=(e,w)
        if p>top_peak[0]:top_peak=(p,w)
    return sorted(set([waves[0],waves[-1],(waves[0]+waves[-1])/2,top_l2[1],top_peak[1]]))
def main(stage):
    designs=read('prescriptions.json')
    for b,ds in designs.items():
        for d in ds:
            if stage=='main' and d!='archive':continue
            if stage=='candidates' and d=='archive':continue
            if stage=='fresnel':method='fresnel'; waves=WAVES[b]
            elif stage=='main':method='asm';waves=WAVES[b]
            else:method='asm';waves=checkpoints(b,d,'fresnel')
            for ix,w in enumerate(waves):
                obtain(b,d,w,method)
                if (ix+1)%10==0 or ix+1==len(waves):print(stage,b,d,ix+1,'/',len(waves),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['main','fresnel','candidates']);main(ap.parse_args().stage)
