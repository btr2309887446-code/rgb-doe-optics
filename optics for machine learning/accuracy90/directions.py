"""Compare four-direction SPSA to the model gradient on training minibatches only."""
from ports import RESULTS, DEVICE, PHOTONS, data, np, torch, save_json
from phase_search import make_model
from readouts import encoded, objective


def run():
    x,y,sp,_=data()
    rng=np.random.default_rng(88011)
    batches=[rng.choice(sp["train"],24,replace=False) for _ in range(6)]
    rows=[]
    for k in [8,24]:
        t=np.zeros((3,k,k),np.float32)
        t[:,:8,:8]=(.1*torch.randn((3,8,8),generator=torch.Generator().manual_seed(0))).numpy()
        m=make_model(k,0,2,t)
        gen=torch.Generator(device=DEVICE).manual_seed(88012)
        for mode in ("initial","trained"):
            if mode=="trained":
                with torch.no_grad():
                    m.theta.copy_(torch.from_numpy(np.load(RESULTS/f"phase{k}_0"/"theta.npy")))
            cosines={"ideal":[],"noisy":[]}
            for ix in batches:
                u=encoded(m,x[ix])
                labels=y[ix].to(DEVICE)
                real=torch.autograd.grad(objective("C",m.powers(u,m.theta),labels).sum(),m.theta)[0].flatten()
                with torch.no_grad():
                    for _ in range(20):
                        d=torch.randint(2,(4,*t.shape),device=DEVICE,generator=gen)*2-1
                        c=.06*(8/k) if mode=="initial" else .012*(8/k)
                        p=m.powers(u,m.theta+c*torch.cat((d,-d)))
                        noisy=torch.poisson(p*PHOTONS,generator=gen)/PHOTONS
                        for source,obs in (("ideal",p),("noisy",noisy)):
                            hi,lo=objective("C",obs,labels).chunk(2)
                            estimate=((hi-lo)[:,None,None,None]*d/(2*c)).mean(0).flatten()
                            cosines[source].append(float(torch.nn.functional.cosine_similarity(real,estimate,dim=0)))
            rows.append(dict(k=k,mode=mode,c=c,draws=120,
                             median={key:np.median(arr) for key,arr in cosines.items()},
                             mean={key:np.mean(arr) for key,arr in cosines.items()}))
    save_json(RESULTS/"directions.json",rows)
    print(rows,flush=True)


if __name__=="__main__":
    run()

