"""Physical finite-difference calibration with held training examples and independent exposures."""
import time
import torch
from bench import CameraBench, DEVICE, OUT, calibrate_film, phase_masks, save_json
from controller import gradient,loss_from_counts,recover
from readouts import data


def initial(seed,layers=3):
    g=torch.Generator().manual_seed(seed)
    theta=torch.zeros(layers,24,24)
    theta[:,:8,:8]=.1*torch.randn((layers,8,8),generator=g)
    return theta.to(DEVICE)


def check(layers,sa,noise,repeats,x,y,shuffle=False):
    bench=CameraBench(951,layers=layers,absorbers=sa,noise=noise,repeats=repeats)
    th=initial(12,layers)
    film=calibrate_film(noise)
    grad,_=gradient(bench,x,y,th,film,shuffle)
    gen=torch.Generator(device=DEVICE).manual_seed(958)
    ds=torch.randn((32,*th.shape),device=DEVICE,generator=gen)
    ds=ds/ds.flatten(1).norm(dim=1)[:,None,None,None]
    proj=(ds*grad).flatten(1).sum(1)
    h=.0025 if not noise else .0125
    exposure_mean=1 if not noise else 2048
    def loss(cmd,images,labels):
        counts=bench.direct(images,phase_masks(cmd,64),average=exposure_mean)
        return loss_from_counts(counts,labels).mean()
    observed=torch.stack([(loss(th+h*d,x,y)-loss(th-h*d,x,y))/(2*h) for d in ds])
    lower=0
    for j in range(10):
        xx,yy=x[j:j+8],y[j:j+8]
        g,_=gradient(bench,xx,yy,th,film,shuffle)
        lower+=int(loss(th-.08*g/g.norm().clamp_min(1e-12),xx,yy)<loss(th,xx,yy))
    err=float((observed-proj).norm()/observed.norm())
    cos=float(torch.nn.functional.cosine_similarity(observed,proj,dim=0))
    return dict(layers=layers,sa=sa,noise=noise,repeats=repeats,wrong_pair=shuffle,
                relative_error=err,cosine=cos,lower_fraction=lower/10,ledger=bench.ledger,
                predicted=proj.tolist(),finite_difference=observed.tolist())


def run():
    x,y,sp,_=data()
    ix=sp["train"][:48]
    x,y=x[ix].to(DEVICE),y[ix].to(DEVICE)
    checks=[]
    with torch.no_grad():
        for n,sa in [(1,False),(3,False),(3,True)]:
            r=check(n,sa,False,1,x,y)
            checks.append(r)
            print("ideal",n,sa,r["relative_error"],flush=True)
            assert r["relative_error"]<.01,r["relative_error"]
        for reps in [1,4]:
            stage=[check(n,sa,True,reps,x,y) for n,sa in [(1,False),(3,False),(3,True)]]
            checks.extend(stage)
            if all(r["cosine"]>=.8 and r["lower_fraction"]>=.8 for r in stage):
                break
        passed=all(r["cosine"]>=.8 and r["lower_fraction"]>=.8 for r in stage)
        checks.append(check(3,True,True,reps,x,y,True))
        save_json(OUT/"calibration.json",dict(passed=passed,repeats=reps,film=calibrate_film(),checks=checks))
        print("calibration",passed,[(r["cosine"],r["lower_fraction"]) for r in stage],flush=True)
        if not passed:
            raise RuntimeError("Calibration gates failed")


if __name__=="__main__":
    run()

