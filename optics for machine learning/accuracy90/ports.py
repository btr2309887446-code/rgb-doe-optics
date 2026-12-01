"""Finite-aperture propagation followed by disjoint intensity bins and a passive ten-port router."""
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "readout_optimization"
sys.path.insert(0,str(PREV))
from readouts import DEVICE, PHOTONS, Optics, data, evaluate, measure_split, save_json, load_json

RESULTS = HERE/"results"
SEEDS = (0,1,2)


def model_weights(seed):
    return np.load(PREV/"results"/f"C_spsa_{seed}"/"model.npz")


@torch.no_grad()
def features(x, theta, sub=4):
    m = Optics("C",0,sub)
    t = torch.as_tensor(theta,device=DEVICE)
    outputs = {k:[] for k in ("ports20","tiles8","tiles16","masked16")}
    for batch in x.split(16 if sub==4 else 4):
        plane = m.fields(batch.to(DEVICE),t).abs().square()
        outputs["ports20"].append((plane.flatten(1) @ m.detector).cpu())
        masked = plane * m.detector.sum(1).reshape(m.n,m.n)
        for name,k,field in [("tiles8",8,plane),("tiles16",16,plane),("masked16",16,masked)]:
            bins=field.reshape(len(batch),k,m.n//k,k,m.n//k).sum((2,4))
            outputs[name].append(bins.flatten(1).cpu())
    res={k:torch.cat(v).numpy().astype(float) for k,v in outputs.items()}
    np.testing.assert_allclose(res["tiles8"].sum(1),res["tiles16"].sum(1),rtol=2e-6)
    np.testing.assert_allclose(res["masked16"].sum(1),res["ports20"].sum(1),rtol=2e-6)
    return res


def normalize(p):
    return p/p.sum(1,keepdims=True).clip(1e-12)


def fit_router(p,y,seed):
    # Fit only from counts that could be measured during calibration.
    counts=np.random.default_rng(8100+seed).poisson(PHOTONS*p)
    q=normalize(counts)
    scaler=StandardScaler().fit(q)
    lr=LogisticRegression(C=1,max_iter=1000).fit(scaler.transform(q),y)
    W=lr.coef_/scaler.scale_
    intercept=lr.intercept_-W@scaler.mean_
    W=W+intercept[:,None]  # sum(q)==1
    W[:,np.all(p==0,axis=0)]=0
    physical=W-W.min(0)
    physical/=physical.sum(0).max()
    assert np.min(physical)>=0 and np.max(physical.sum(0))<=1.00000001
    assert np.array_equal((p@physical.T).argmax(1),lr.predict(scaler.transform(normalize(p))))
    return physical


def stats(power,y,seed):
    return evaluate("A",power,y,np.ones(10),10000+seed)


def run():
    x,y,split,_=data()
    tr,va,te=split["train"],split["val"],split["test"]
    rows=[]
    for state in ["theta","initial_theta"]:
        for seed in SEEDS:
            inputs=features(x[np.r_[tr,va]],model_weights(seed)[state])
            for name,p in inputs.items():
                train,val=np.split(p,[len(tr)])
                router=fit_router(train,y[tr].numpy(),seed)
                folder=RESULTS/f"{state}_{name}_{seed}"
                folder.mkdir(parents=True,exist_ok=True)
                np.save(folder/"router.npy",router)
                row=dict(state=state,name=name,seed=seed,validation=stats(val@router.T,y[va].numpy(),seed),
                         collected=float(val.sum(1).mean()))
                rows.append(row)
    scores={name:np.mean([r["validation"]["noisy"] for r in rows if r["name"]==name and r["state"]=="theta"]) for name in inputs}
    best=max(scores,key=scores.get)
    save_json(RESULTS/"routers_lock.json",dict(selected=best,means=scores,validation=rows,photon_budget=PHOTONS))
    tests=[]
    for state in ["theta","initial_theta"]:
        for seed in SEEDS:
            folder=RESULTS/f"{state}_{best}_{seed}"
            router=np.load(folder/"router.npy")
            for sub in ([4,8] if seed==0 and state=="theta" else [4]):
                flux=features(x[te],model_weights(seed)[state],sub)[best]@router.T
                assert np.min(flux)>=0 and flux.sum(1).max()<=1
                np.save(folder/f"test_flux_{sub}.npy",flux)
                tests.append(dict(state=state,seed=seed,sub=sub,test=stats(flux,y[te].numpy(),seed)))
    save_json(RESULTS/"routers_test.json",tests)
    print("validation",scores,"winner",best,"test",[(r["state"],r["seed"],r["sub"],r["test"]["noisy"]) for r in tests],flush=True)


if __name__=="__main__":
    run()

