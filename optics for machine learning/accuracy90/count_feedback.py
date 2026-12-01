"""Fit a photon-conserving router with measured input intensities and ten count readouts."""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from ports import (RESULTS, SEEDS, PHOTONS, data, features, model_weights, normalize,
                   stats, save_json, load_json, np, torch)

NAMES=("ports20","masked16","tiles8","tiles16")
EPOCHS=160
BATCH=48
TEMPERATURE=55.


def validation_or_test(x, y, state, name, seed, router, sub=4):
    f=features(x,model_weights(seed)[state],sub)[name]
    p=f@router.T
    assert p.min()>=0 and np.allclose(p.sum(1),f.sum(1),rtol=1e-6,atol=1e-10)
    return p,stats(p,y,seed)


def fit(a,labels):
    scaler=StandardScaler().fit(a)
    clf=LogisticRegression(C=1,max_iter=1000).fit(scaler.transform(a),labels)
    return lambda b:clf.predict(scaler.transform(b))


def train(f,v,yt,yv,seed):
    # The optical simulator uses unobserved flux only to generate detector counts.
    # The controller uses one cached input-camera exposure per training example.
    rng=np.random.default_rng(13500+seed)
    measured=rng.poisson(PHOTONS*f)/PHOTONS
    digital=fit(normalize(measured),yt)
    val_noise=np.random.default_rng(14500+seed)
    hybrid=np.mean([np.mean(digital(normalize(val_noise.poisson(PHOTONS*v)))==yv) for _ in range(30)])
    H=torch.tensor(rng.normal(0,.01,(f.shape[1],10)),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([H],lr=.06)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.003)
    best=-1.
    for epoch in range(1,EPOCHS+1):
        order=rng.permutation(len(yt))
        for start in range(0,len(yt),BATCH):
            ix=order[start:start+BATCH]
            M=H.softmax(1)
            # Forward observation: photons in each of ten class detectors.
            read=rng.poisson(PHOTONS*(f[ix]@M.detach().numpy()))
            observed=torch.from_numpy(normalize(read))
            # Local intensity-routing Jacobian, using measured (not latent) bin powers.
            surrogate=torch.from_numpy(normalize(measured[ix]))@M
            logits=TEMPERATURE*(observed+surrogate-surrogate.detach())
            opt.zero_grad()
            torch.nn.functional.cross_entropy(logits,torch.tensor(yt[ix])).backward()
            opt.step()
        scheduler.step()
        if epoch%10==0:
            matrix=H.detach().softmax(1).numpy().T.copy()
            val=stats(v@matrix.T,yv,seed)
            if val["noisy"]>best:
                best,best_val,chosen,router=val["noisy"],val,epoch,matrix
    return router,dict(validation=best_val,epoch=chosen,hybrid_noisy=hybrid,
                       calibration_exposures=len(yt),train_exposures=len(yt)*EPOCHS,
                       train_settings=EPOCHS*int(np.ceil(len(yt)/BATCH)),
                       validation_exposures=len(yv)*30*(EPOCHS//10))


def run():
    torch.set_num_threads(1)
    x,y,sp,_=data()
    tr,va,te=sp["train"],sp["val"],sp["test"]
    rows=[]
    for state in ["theta","initial_theta"]:
        for seed in SEEDS:
            p=features(x[np.r_[tr,va]],model_weights(seed)[state])
            for name in NAMES:
                folder=RESULTS/f"feedback_{state}_{name}_{seed}"
                folder.mkdir(exist_ok=True,parents=True)
                fp=folder/"metrics.json"
                if not fp.exists():
                    a,b=np.split(p[name],[len(tr)])
                    matrix,row=train(a,b,y[tr].numpy(),y[va].numpy(),seed)
                    assert np.min(matrix)>=0
                    np.testing.assert_allclose(matrix.sum(0),1,atol=1e-12)
                    np.save(folder/"matrix.npy",matrix)
                    row.update(seed=seed,state=state,name=name)
                    save_json(fp,row)
                row=load_json(fp)
                rows.append(row)
                print(state,seed,name,round(row["validation"]["noisy"],4),flush=True)
    scores={n:float(np.mean([r["validation"]["noisy"] for r in rows if r["name"]==n and r["state"]=="theta"])) for n in NAMES}
    name=max(scores,key=scores.get)
    save_json(RESULTS/"feedback_lock.json",dict(name=name,validation=scores,epochs=EPOCHS,temperature=TEMPERATURE,
              evaluation="Fixed original test and independent UCI optdigits.tra; no fitting on either."))
    tests=[]
    for state in ["theta","initial_theta"]:
        for seed in SEEDS:
            folder=RESULTS/f"feedback_{state}_{name}_{seed}"
            matrix=np.load(folder/"matrix.npy")
            for sub in ([4,8] if state=="theta" and seed==0 else [4]):
                p,met=validation_or_test(x[te],y[te].numpy(),state,name,seed,matrix,sub)
                np.save(folder/f"test_powers_{sub}.npy",p)
                tests.append(dict(state=state,seed=seed,sub=sub,test=met))
    save_json(RESULTS/"feedback_test.json",tests)
    print("selected",name,scores,[(r["state"],r["seed"],r["test"]["noisy"]) for r in tests],flush=True)

if __name__=="__main__":
    run()

