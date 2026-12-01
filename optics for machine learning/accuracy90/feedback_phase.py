"""Detector-only SPSA of the selected phase bandwidth, cold and digitally initialized."""
from phase_search import make_model
from ports import PREV, RESULTS, SEEDS, DEVICE, PHOTONS, data, evaluate, measure_split, model_weights, np, torch, save_json, load_json
from readouts import encoded, objective


def trial(k,seed,start,x,y,sp):
    folder=RESULTS/f"phase_feedback_{start}_{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"metrics.json").exists():
        return load_json(folder/"metrics.json")
    if start=="digital":
        init=np.load(RESULTS/f"phase{k}_{seed}"/"theta.npy")
    else:
        init=np.zeros((3,k,k),np.float32)
        init[:,:8,:8]=model_weights(seed)["initial_theta"]
    train=make_model(k,seed,2,init)
    fine=make_model(k,seed,4,init)
    theta=train.theta.detach().clone()
    u=encoded(train,x[sp["train"]])
    labels=y[sp["train"]].to(DEVICE)
    val=x[sp["val"]]
    vy=y[sp["val"]].numpy()
    batches=torch.Generator().manual_seed(1000+seed)
    directions=torch.Generator(device=DEVICE).manual_seed(2000+seed)
    noise=torch.Generator(device=DEVICE).manual_seed(3000+seed)
    shot=np.random.default_rng(4000+seed)
    mom,var=torch.zeros_like(theta),torch.zeros_like(theta)
    history=[]
    best=float("inf")
    for step in range(3001):
        if step:
            ix=torch.randint(len(u),(24,),generator=batches)
            delta=torch.randint(2,(4,*theta.shape),device=DEVICE,generator=directions)*2-1
            c=(.06 if start=="cold" else .012)*(8/k)/(1+step/1000)**.101
            powers=train.powers(u[ix],theta+c*torch.cat((delta,-delta)))
            counts=torch.poisson(powers*PHOTONS,generator=noise)
            plus,minus=objective("C",counts/PHOTONS,labels[ix]).chunk(2)
            grad=((plus-minus)[:,None,None,None]*delta/(2*c)).mean(0)
            mom.mul_(.9).add_(grad,alpha=.1)
            var.mul_(.999).addcmul_(grad,grad,value=.001)
            lr=(.025 if start=="cold" else .002)*(8/k)/(1+step/2000)**.6
            theta-=lr*(mom/(1-.9**step))/((var/(1-.999**step)).sqrt()+1e-8)
        if step%100==0:
            p=measure_split(fine,val,theta)
            obs=shot.poisson(p*PHOTONS)/PHOTONS
            loss=objective("C",torch.tensor(obs),torch.tensor(vy)).item()
            history.append(dict(step=step,noisy_loss=loss))
            if loss<best:
                best,selected,weights=loss,step,theta.cpu().numpy().copy()
    p=measure_split(fine,val,torch.tensor(weights,device=DEVICE))
    result=dict(start=start,seed=seed,k=k,step=selected,history=history,
                validation=evaluate("C",p,vy,np.ones(10),10100+seed),
                train_exposures=576000,settings=24000,selection_exposures=len(vy)*31)
    np.save(folder/"theta.npy",weights)
    save_json(folder/"metrics.json",result)
    print("feedback",start,seed,selected,result["validation"]["noisy"],flush=True)
    return result


@torch.no_grad()
def run():
    k=load_json(RESULTS/"phase_lock.json")["k"]
    x,y,sp,_=data()
    rows=[trial(k,s,start,x,y,sp) for start in ("cold","digital") for s in SEEDS]
    save_json(RESULTS/"feedback_phase_lock.json",dict(k=k,rows=rows))
    tests=[]
    for r in rows:
        s=r["seed"]
        folder=RESULTS/f"phase_feedback_{r['start']}_{s}"
        model=make_model(k,s,4,np.load(folder/"theta.npy"))
        ix=sp["test"]
        p=measure_split(model,x[ix],model.theta.detach())
        np.save(folder/"test_powers.npy",p)
        tests.append(dict(seed=s,start=r["start"],test=evaluate("C",p,y[ix].numpy(),np.ones(10),11000+s)))
    save_json(RESULTS/"feedback_phase_test.json",tests)


if __name__=="__main__":
    run()

