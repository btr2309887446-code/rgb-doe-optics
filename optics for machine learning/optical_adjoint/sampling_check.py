"""Fine-grid directional calibration and validation-only spatial convergence audit."""
import argparse
import sys
import numpy as np
import torch
from bench import CameraBench, DEVICE, HERE, OUT, save_json, load_json, phase_masks, calibrate_film
from controller import gradient,loss_from_counts
from calibration import initial
from readouts import data


@torch.no_grad()
def directions():
    x,y,sp,_=data()
    idx=sp["train"][180:204]
    x,y=x[idx].to(DEVICE),y[idx].to(DEVICE)
    th=initial(91)
    gen=torch.Generator(device=DEVICE).manual_seed(993)
    u=torch.randn((32,*th.shape),device=DEVICE,generator=gen)
    u/=u.flatten(1).norm(dim=1)[:,None,None,None]
    ref=CameraBench(231,sub=4,noise=False)
    h=.0025
    def read(t):
        return loss_from_counts(ref.direct(x,phase_masks(t,128)),y).mean()
    fd=torch.stack([(read(th+h*d)-read(th-h*d))/(2*h) for d in u])
    rows=[]
    for noise in [False,True]:
        cam=CameraBench(320,sub=4,noise=noise)
        g,_=gradient(cam,x,y,th,calibrate_film(noise))
        proj=(u*g).flatten(1).sum(1)
        cos=float(torch.nn.functional.cosine_similarity(fd,proj,dim=0))
        rel=float((proj-fd).norm()/fd.norm())
        rows.append(dict(noise=noise,cosine=cos,relative_error=rel))
        assert (cos>=.8 if noise else rel<.01),(cos,rel)
    save_json(OUT/"fine_direction.json",dict(rows=rows,fd_ledger=ref.ledger))


@torch.no_grad()
def validation_grid():
    sys.path.insert(0,str(HERE.parent/"accuracy90"))
    from blind_audit import IndependentASM,contrasts,N0
    from sklearn.datasets import load_digits
    _,_,sp,_=data()
    ix=sp["val"]
    ds=load_digits()
    x,y=ds.data[ix],ds.target[ix]
    lr=load_json(OUT/"pilot.json")["lr"]
    rows=[]
    for seed in range(3):
        th=np.load(OUT/f"fine_paired_{seed}_{lr:g}"/"best.npy")
        t=(np.arange(64)+.5)/64
        b=np.cos(np.pi*np.arange(24)[:,None]*t)
        pixels=np.exp(1j*(b.T@th.astype(float)@b))
        preds={}
        for n in [128,192,256]:
            s=IndependentASM(th,n)
            pix=pixels.repeat(n//64,-2).repeat(n//64,-1)
            s.mask=torch.as_tensor(pix.astype(np.complex64),device=s.device)
            p=s(x)
            preds[n]=contrasts(N0*p).argmax(1)
        rows.append(dict(seed=seed,accuracy={str(n):float((pred==y).mean()) for n,pred in preds.items()},
                         changed_128_256=int((preds[128]!=preds[256]).sum()),
                         changed_192_256=int((preds[192]!=preds[256]).sum())))
    save_json(OUT/"grid_convergence.json",rows)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("mode",choices=["directions","grid"])
    if arg.parse_args().mode=="directions":
        directions()
    else:
        validation_grid()

