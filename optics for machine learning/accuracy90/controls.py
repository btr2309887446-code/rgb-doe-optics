"""Matched fresh initialization controls. No earlier trained phase arrays are loaded."""
from ports import RESULTS, SEEDS, DEVICE, PHOTONS, data, np, torch, save_json, load_json
from readouts import encoded, objective, evaluate, measure_split
from phase_search import make_model


def fit(k,seed,shuffle,train_x,train_y,val_x,val_y):
    folder=RESULTS/f"fresh_{k}_{'shuffle' if shuffle else 'true'}_{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"fit.json").exists():
        return load_json(folder/"fit.json")
    # Exactly the old initialization, independent of all labels and trained models.
    start=np.zeros((3,k,k),np.float32)
    start[:,:8,:8]=(.1*torch.randn((3,8,8),generator=torch.Generator().manual_seed(seed))).numpy()
    if shuffle:
        train_y=train_y[np.random.default_rng(seed+94000).permutation(len(train_y))]
        val_y=val_y[np.random.default_rng(seed+95000).permutation(len(val_y))]
    m=make_model(k,seed,2,start)
    opt=torch.optim.Adam(m.parameters(),lr=.008)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,180,eta_min=.0005)
    gen=torch.Generator().manual_seed(200+seed)
    noise=torch.Generator(device=DEVICE).manual_seed(1900+seed)
    u=encoded(m,train_x)
    y=train_y.to(DEVICE)
    best=-1
    for epoch in range(181):
        if epoch:
            for ix in torch.randperm(len(y),generator=gen).split(48):
                opt.zero_grad()
                p=m.powers(u[ix],m.theta)
                n=torch.poisson(p.detach()*PHOTONS,generator=noise)/PHOTONS
                objective("C",p+(n-p.detach()),y[ix]).sum().backward()
                opt.step()
            scheduler.step()
        if epoch%10==0:
            fine=make_model(k,seed,4,m.theta.detach())
            pv=measure_split(fine,val_x,fine.theta.detach())
            v=evaluate("C",pv,val_y.numpy(),np.ones(10),10100+seed)
            if v["noisy"]>best:
                best,selected,weights=v["noisy"],epoch,m.theta.detach().cpu().numpy().copy()
    np.save(folder/"theta.npy",weights)
    row=dict(seed=seed,k=k,shuffle=shuffle,epoch=selected,validation_noisy=best)
    save_json(folder/"fit.json",row)
    print("fresh",row,flush=True)
    return row


def run():
    x,y,sp,_=data()
    tr,va=sp["train"],sp["val"]
    rows=[fit(k,s,shuffle,x[tr],y[tr],x[va],y[va]) for k,shuffle in [(8,False),(24,False),(24,True)] for s in SEEDS]
    save_json(RESULTS/"fresh_lock.json",dict(rows=rows,policy="Confirm all nine as specified; no selection across controls."))


if __name__=="__main__":
    run()

