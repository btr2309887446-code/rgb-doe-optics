"""Independent sequential ASM replay, grid refinement, and sampled-hold phase pixels."""
from ports import RESULTS, SEEDS, DEVICE, data, evaluate, np, torch, save_json, load_json
from phase_search import make_model


@torch.no_grad()
def run():
    k=load_json(RESULTS/"phase_lock.json")["k"]
    x,y,sp,_=data()
    ix=sp["test"]
    rows=[]
    for seed in SEEDS:
        folder=RESULTS/f"phase{k}_{seed}"
        theta=np.load(folder/"theta.npy")
        base=np.load(folder/"test_powers_4.npy")
        for sub,pitch in [(4,0),(8,0),(8,4),(8,8)]+([(16,0)] if seed==0 else []):
            model=make_model(k,seed,sub,theta)
            n=model.n if pitch==0 else 256//pitch
            axis=(torch.arange(n,dtype=torch.float64,device=DEVICE)+.5)/n
            basis=(torch.pi*torch.arange(k,device=DEVICE)[:,None]*axis[None]).cos()
            phase=torch.einsum("lij,ix,jy->lxy",model.theta.double(),basis,basis)
            if pitch:
                phase=(phase*(256/(2*torch.pi))).round()*(2*torch.pi/256)
                phase=phase.repeat_interleave(model.n//n,1).repeat_interleave(model.n//n,2)
            mask=(1j*phase).exp().to(model.kernel.dtype)
            powers=[]
            for xx in x[ix].split({4:24,8:6,16:2}[sub]):
                u=model.input_field(xx.to(DEVICE)).to(model.kernel.dtype)
                for layer in range(3):
                    u=model.propagate(u*mask[layer])
                    if layer<2:
                        u=model.activate(u)
                powers.append((u.abs().square().flatten(1)@model.detector).cpu().numpy())
            p=np.concatenate(powers).astype(float)
            if sub==4 and pitch==0:
                np.testing.assert_allclose(base,p,atol=2e-6,rtol=1e-4)
            assert p.min()>=0 and p.sum(1).max()<1
            a=evaluate("C",p,y[ix].numpy(),np.ones(10),11000+seed)
            err=np.abs(p/p.sum(1,keepdims=True)-base/base.sum(1,keepdims=True)).sum(1).mean()
            rows.append(dict(seed=seed,sub=sub,pitch_um=pitch,levels=256 if pitch else None,
                             normalized_l1=float(err),noisy=a["noisy"],ideal=a["ideal"],efficiency=a["efficiency"]))
            print(seed,sub,pitch,a["noisy"],flush=True)
    save_json(RESULTS/"sampling.json",rows)


if __name__=="__main__":
    run()

