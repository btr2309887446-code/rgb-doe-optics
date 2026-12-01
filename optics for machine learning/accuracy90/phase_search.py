"""Validation-only selection of continuous phase bandwidth, with fixed twenty detectors."""
from ports import PREV, RESULTS, SEEDS, Optics, DEVICE, PHOTONS, data, evaluate, measure_split, np, torch, save_json, load_json
from readouts import encoded, objective


def make_model(k,seed,sub,t):
    m=Optics("C",seed,sub)
    axis=(torch.arange(m.n,device=DEVICE)+.5)/m.n
    m.basis=torch.cos(torch.pi*torch.arange(k,device=DEVICE)[:,None]*axis)
    m.theta=torch.nn.Parameter(torch.as_tensor(t,device=DEVICE).clone())
    return m


def train(k,seed,x,y,split):
    folder=RESULTS/f"phase{k}_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"validation.json").exists():
        return load_json(folder/"validation.json")
    warm=np.load(PREV/"results"/f"C_adam_{seed}"/"model.npz")["theta"]
    init=np.zeros((3,k,k),np.float32)
    init[:,:8,:8]=warm
    m=make_model(k,seed,2,init)
    tr,va=split["train"],split["val"]
    u=encoded(m,x[tr])
    labels=y[tr].to(DEVICE)
    gen=torch.Generator().manual_seed(200+seed)
    # Optimize expected classification loss with shot-noise perturbations in the forward pass.
    shot=torch.Generator(device=DEVICE).manual_seed(1900+seed)
    opt=torch.optim.Adam(m.parameters(),lr=.008)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,180,eta_min=.0005)
    best=-1.
    for epoch in range(181):
        if epoch:
            for idx in torch.randperm(len(u),generator=gen).split(48):
                opt.zero_grad()
                p=m.powers(u[idx],m.theta)
                noisy=torch.poisson(p.detach()*PHOTONS,generator=shot)/PHOTONS
                observed=p+(noisy-p.detach())
                objective("C",observed,labels[idx]).sum().backward()
                opt.step()
            scheduler.step()
        if epoch%10==0:
            fine=make_model(k,seed,4,m.theta.detach())
            val=measure_split(fine,x[va],fine.theta.detach())
            met=evaluate("C",val,y[va].numpy(),np.ones(10),10100+seed)
            if met["noisy"]>best:
                best,selected,summary,weights=met["noisy"],epoch,met,m.theta.detach().cpu().numpy().copy()
    result=dict(k=k,seed=seed,epoch=selected,validation=summary)
    np.save(folder/"theta.npy",weights)
    save_json(folder/"validation.json",result)
    print("val",k,seed,selected,best,flush=True)
    return result


def run():
    x,y,split,_=data()
    rows=[train(k,s,x,y,split) for k in [8,16,24] for s in SEEDS]
    means={k:np.mean([r["validation"]["noisy"] for r in rows if r["k"]==k]) for k in [8,16,24]}
    k=max(means,key=means.get)
    save_json(RESULTS/"phase_lock.json",dict(k=k,means=means,rows=rows))
    tests=[]
    for seed in SEEDS:
        folder=RESULTS/f"phase{k}_{seed}"
        for sub in ([4,8] if seed==0 else [4]):
            model=make_model(k,seed,sub,np.load(folder/"theta.npy"))
            ix=split["test"]
            p=measure_split(model,x[ix],model.theta.detach())
            np.save(folder/f"test_powers_{sub}.npy",p)
            tests.append(dict(seed=seed,sub=sub,test=evaluate("C",p,y[ix].numpy(),np.ones(10),11000+seed)))
    save_json(RESULTS/"phase_test.json",tests)
    print("phase",k,"test",[r["test"]["noisy"] for r in tests],flush=True)

if __name__=="__main__":
    run()

