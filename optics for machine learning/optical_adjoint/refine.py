"""Registered 2 µm camera/spatial-grid comparison; keep the 4 µm phase pixels."""
import numpy as np
import torch
from bench import CameraBench, DEVICE, OUT, load_json, save_json
from controller import gradient
from train import validation, BATCH
from readouts import data


@torch.no_grad()
def refine(lr):
    cal=load_json(OUT/"calibration.json")
    x,y,split,_=data()
    tx,ty=x[split["train"]].to(DEVICE),y[split["train"]].to(DEVICE)
    vx,vy=x[split["val"]].to(DEVICE),y[split["val"]].to(DEVICE)
    for seed in range(3):
        for mode in ["paired","shuffled"]:
            base=OUT/f"{mode}_{seed}_{lr:g}"
            folder=OUT/("fine_"+base.name)
            folder.mkdir(exist_ok=True)
            if (folder/"history.json").exists():
                continue
            import time
            t=time.perf_counter()
            cam=CameraBench(9820+seed,sub=4,repeats=cal["repeats"])
            val=CameraBench(9420+seed,sub=4)
            order=torch.Generator().manual_seed(8120+seed)
            th=torch.tensor(np.load(base/"best.npy"),device=DEVICE)
            m,v=torch.zeros_like(th),torch.zeros_like(th)
            steps=0
            hist=[]
            peak=-1.
            peak_epoch=0
            for ep in range(21):
                if ep:
                    for ids in torch.randperm(len(tx),generator=order).split(BATCH):
                        g,_=gradient(cam,tx[ids],ty[ids],th,cal["film"],mode=="shuffled")
                        steps+=1
                        m.lerp_(g,.1)
                        v.mul_(.999).addcmul_(g,g,value=.001)
                        th.addcdiv_(m/(1-.9**steps),(v/(1-.999**steps)).sqrt()+1e-8,value=-.0005)
                if ep%5==0:
                    rate=validation(val,vx,vy,th)
                    hist.append(dict(epoch=ep,accuracy=rate,frames=cam.ledger["frames"],updates=steps))
                    if rate>peak:
                        peak,peak_epoch=rate,ep
                        np.save(folder/"best.npy",th.cpu().numpy())
            save_json(folder/"history.json",dict(seed=seed,mode=mode,lr=.0005,best_epoch=peak_epoch,
                      best_val=peak,epoch=20,history=hist,training_ledger=cam.ledger,
                      validation_ledger=val.ledger,elapsed_seconds=time.perf_counter()-t))
            print("fine",mode,seed,peak_epoch,peak,flush=True)


if __name__=="__main__":
    refine(load_json(OUT/"blind"/"lock.json")["lr"])
