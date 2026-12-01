"""Train on camera counts. Select steps and checkpoints using validation only."""
import json
import math
import os
import time
import numpy as np
import torch
from bench import CameraBench, DEVICE, OUT, load_json, save_json, phase_masks
from calibration import initial
from controller import gradient
from readouts import data

BATCH=48
MAX_EPOCH=180
PILOT=30
NEAR=576000
# Fixed before test access. Stop after 30 epochs without an improved validation score.
PATIENCE=30
STRESS_EPOCH=30
STRESS=dict(drift=dict(drift=.15),shift=dict(offset=.25),read=dict(read_noise=5.))


def validation(cam,x,y,theta):
    masks=phase_masks(theta,cam.n)
    correct=0
    for xx,yy in zip(x.split(24),y.split(24)):
        counts=cam.ordinary_repeats(xx,masks,30)
        a,b=counts.chunk(2,-1)
        correct+=int((((a-b)/(a+b+1)).argmax(-1)==yy).sum())
    return correct/(30*len(x))


@torch.no_grad()
def fit(seed,lr,mode,limit,patience=False):
    cal=load_json(OUT/"calibration.json")
    assert cal["passed"]
    x,y,split,_=data()
    tr,va=split["train"],split["val"]
    xtr,ytr=x[tr].to(DEVICE),y[tr].to(DEVICE)
    xv,yv=x[va].to(DEVICE),y[va].to(DEVICE)
    folder=OUT/f"{mode}_{seed}_{lr:g}"
    folder.mkdir(exist_ok=True)
    bench=CameraBench(1200+seed,repeats=cal["repeats"],**STRESS.get(mode,{}))
    val=CameraBench(1700+seed,sub=4)
    order=torch.Generator().manual_seed(1400+seed)
    th=initial(seed)
    m=torch.zeros_like(th)
    v=torch.zeros_like(th)
    steps=0
    start=0
    best_epoch=0
    best_val=-1.
    hist=[]
    elapsed=0.
    checkpoint=folder/"state.pt"

    def evaluate(epoch,tag):
        nonlocal best_val,best_epoch
        rate=validation(val,xv,yv,th)
        hist.append(dict(epoch=epoch,tag=tag,accuracy=rate,frames=bench.ledger["frames"],
                         validation_frames=val.ledger["frames"],updates=steps))
        if tag=="scheduled" and rate>best_val:
            best_val,best_epoch=rate,epoch
            np.save(folder/"best.npy",th.cpu().numpy())
        if tag=="budget":
            np.save(folder/"budget.npy",th.cpu().numpy())

    if checkpoint.exists():
        st=torch.load(checkpoint,map_location="cpu",weights_only=True)
        th,m,v=[st[k].to(DEVICE) for k in ("th","m","v")]
        steps,start,best_epoch,best_val,hist,elapsed=[st[k] for k in
                ("steps","epoch","best_epoch","best_val","history","elapsed")]
        bench.ledger,val.ledger=st["ledger"],st["val_ledger"]
        for rng,k in [(bench._rng,"camera"),(val._rng,"val_rng"),(order,"order")]:
            rng.set_state(st[k])
    else:
        evaluate(0,"scheduled")
    t=time.perf_counter()
    for epoch in range(start+1,limit+1):
        if patience and start and epoch-1-best_epoch>=PATIENCE:
            break
        for ids in torch.randperm(len(tr),generator=order).split(BATCH):
            frames=len(ids)*37*bench.repeats
            if bench.ledger["frames"]<=NEAR<bench.ledger["frames"]+frames:
                evaluate(epoch-1+(steps%math.ceil(len(tr)/BATCH))/math.ceil(len(tr)/BATCH),"budget")
            g,_=gradient(bench,xtr[ids],ytr[ids],th,cal["film"],mode=="shuffled")
            steps+=1
            m.lerp_(g,.1)
            v.mul_(.999).addcmul_(g,g,value=.001)
            rate=.0005+(lr-.0005)*.5*(1+math.cos(math.pi*(epoch-1)/MAX_EPOCH))
            th.addcdiv_(m/(1-.9**steps),(v/(1-.999**steps)).sqrt()+1e-8,value=-rate)
        if epoch%10:
            continue
        evaluate(epoch,"scheduled")
        elapsed+=time.perf_counter()-t
        state=dict(th=th.cpu(),m=m.cpu(),v=v.cpu(),steps=steps,epoch=epoch,best_epoch=best_epoch,
                   best_val=best_val,history=hist,elapsed=elapsed,ledger=bench.ledger,val_ledger=val.ledger,
                   camera=bench._rng.get_state(),val_rng=val._rng.get_state(),order=order.get_state())
        tmp=checkpoint.with_suffix(".tmp")
        torch.save(state,tmp)
        os.replace(tmp,checkpoint)
        save_json(folder/"history.json",dict(seed=seed,mode=mode,lr=lr,best_epoch=best_epoch,
                  best_val=best_val,epoch=epoch,history=hist,elapsed_seconds=elapsed,
                  training_ledger=bench.ledger,validation_ledger=val.ledger))
        print(mode,seed,lr,epoch,round(hist[-1]["accuracy"],4),round(elapsed,1),flush=True)
        if patience and epoch-best_epoch>=PATIENCE:
            break
        t=time.perf_counter()
    return load_json(folder/"history.json")


def run():
    from blind import lock
    for lr in [.004,.008]:
        fit(0,lr,"paired",PILOT)
    def pilot_score(lr):
        family=load_json(OUT/f"paired_0_{lr:g}"/"history.json")
        return max(row["accuracy"] for row in family["history"] if row["tag"]=="scheduled" and row["epoch"]<=PILOT)
    lr=max([.004,.008],key=pilot_score)
    save_json(OUT/"pilot.json",dict(lr=lr,scores={str(r):pilot_score(r) for r in [.004,.008]}))
    for seed in range(3):
        target=fit(seed,lr,"paired",MAX_EPOCH,True)["epoch"]
        fit(seed,lr,"shuffled",target)
    for mode in STRESS:
        fit(0,lr,mode,STRESS_EPOCH)
    lock(lr)


if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="pilot":
        for candidate in [.004,.008]:
            fit(0,candidate,"paired",PILOT)
    else:
        run()

