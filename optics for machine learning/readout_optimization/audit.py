"""Replay the saved results with the original single-setting propagator."""
import io
import zipfile
from run import ARCHIVE, average
from readouts import DEVICE, OUT, SEEDS, Optics, data, evaluate, load_json, np, save_json, torch
from nonlinear_ml import NonlinearWave
from readouts import PHOTONS, encoded, loss_fn, objective, score


@torch.no_grad()
def independent_powers(group, seed, sub, x, theta):
    model = NonlinearWave(seed=seed, sub=sub, padding=3).to(DEVICE)
    plane = model.fields(x.to(DEVICE), theta).abs().square()
    if group != "C":
        return (plane.flatten(1) @ model.detector).cpu().numpy()
    left, right = [], []
    # Physical mask boundaries in micrometres, independently of Optics.detector.
    axis = ((torch.arange(model.n, device=DEVICE)+.5)/model.n-.5)*256
    for cy in [-56, 56]:
        for cx in [-96,-48,0,48,96]:
            stripe = plane[:, (axis-cy).abs()<16, :]
            left.append(stripe[:,:, (axis>=cx-16)&(axis<cx)].sum((1,2)))
            right.append(stripe[:,:, (axis>=cx)&(axis<cx+16)].sum((1,2)))
    return torch.stack(left+right[5:]+right[:5],dim=1).cpu().numpy()


def check_math(x, y):
    # Compare two simultaneous settings against the original single-setting model.
    for group in "ABC":
        m = Optics(group, 0, 2)
        u = encoded(m, x[:4])
        t = m.theta.detach()
        commands = torch.stack((t, 1.1*t+.02))
        with torch.no_grad():
            powers = m.powers(u, commands)
            refs = [independent_powers(group,0,2,x[:4],v) for v in commands]
            np.testing.assert_allclose(powers.cpu().numpy(),np.stack(refs),rtol=1e-4,atol=2e-7)
            losses = objective(group,powers,y[:4].to(DEVICE))
            for i in range(2):
                assert torch.allclose(losses[i],objective(group,powers[i],y[:4].to(DEVICE))[0])
            if group == "A":
                assert torch.allclose(losses[0],loss_fn(powers[0],y[:4].to(DEVICE)))
            if group == "C":
                zeros = torch.zeros_like(powers[0])
                assert torch.count_nonzero(score(group,zeros))==0
                zeros[:,0]=1/PHOTONS
                assert torch.allclose(score(group,zeros)[:,0],torch.tensor(.5,device=DEVICE))
        # Check the phase gradient used by Adam against the inherited field calculation.
        check_theta = t.clone().requires_grad_()
        batched = objective(group,m.powers(u,check_theta),y[:4].to(DEVICE)).sum()
        grad = torch.autograd.grad(batched,check_theta)[0]
        field = m.fields(x[:4].to(DEVICE),check_theta)
        ref_powers = field.abs().square().flatten(1) @ m.detector
        ref_grad = torch.autograd.grad(objective(group,ref_powers,y[:4].to(DEVICE)).sum(),check_theta)[0]
        torch.testing.assert_close(grad,ref_grad,atol=2e-5,rtol=2e-4)


def run_audit():
    x,y,split,_ = data()
    check_math(x,y)
    initial = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for s in SEEDS:
            key = f"optics for machine learning/nonlinear/results/sa_spsa_ce_seed{s}/model.npz"
            initial[s] = np.load(io.BytesIO(z.read(key)))["initial_theta"]
    archive_rows = load_json(OUT/"archive_baseline.json")
    expected = {"theta":[45.02,54.17,80.67], "initial_theta":[8.45,10.30,77.20]}
    for key, reference in expected.items():
        vals = [[r["raw"],r["calibrated"]["ideal"],r["logistic"]] for r in archive_rows if r["weights"]==key]
        np.testing.assert_allclose(100*np.mean(vals,axis=0),reference,atol=.08,rtol=0)
    groups = {}
    largest_error = 0.
    for path in sorted(OUT.glob("*_*/metrics.json")):
        r = load_json(path)
        group,method,seed = r["group"],r["method"],r["seed"]
        with np.load(path.parent/"model.npz") as model:
            np.testing.assert_array_equal(model["initial_theta"],initial[seed])
            assert np.isfinite(model["theta"]).all() and np.all(model["gain"]>0)
            p = model["val_powers"]
            assert p.shape==(288,20 if group=="C" else 10) and p.min()>=0 and p.sum(1).max()<=1.00001
            v = evaluate(group,p,y[split["val"]].numpy(),model["gain"],6000+seed)
            np.testing.assert_array_equal(v["noisy_confusion_sum"],r["validation"]["noisy_confusion_sum"])
            assert v["noisy"]==r["validation"]["noisy"] and v["ideal"]==r["validation"]["ideal"]
            replay = independent_powers(group,seed,4,x[split["val"][:8]],torch.tensor(model["theta"],device=DEVICE))
            err = float(np.abs(replay-p[:8]).max())
            largest_error = max(largest_error,err)
            assert err < 2e-6,err
        assert min(r["history"],key=lambda row:row["validation_loss"])["step"]==r["selected"]
        assert len(r["history"])==(21 if method=="adam" else 31)
        assert r["training_exposures"]==(0 if method=="adam" else 576000)
        groups.setdefault(f"{group}_{method}",[]).append(r)
    for rows in groups.values():
        assert sorted(r["seed"] for r in rows)==list(SEEDS)
    gate = load_json(OUT/"digital_decision.json")
    ten = max("AB",key=lambda g:average(groups[f"{g}_adam"],"noisy"))
    best, diff = groups[f"{ten}_adam"],groups["C_adam"]
    use_c = average(diff,"noisy")>=average(best,"noisy")+.03 and average(diff,"efficiency")>=.8*average(best,"efficiency")
    chosen = "C" if use_c else ten
    assert gate["chosen"]==chosen and gate["ten"]==ten
    assert set(groups)=={"A_adam","B_adam","C_adam",f"{ten}_spsa",f"{chosen}_spsa",f"{chosen}_grouped"}
    lock = load_json(OUT/"locked_decision.json")
    baseline = groups[f"{ten}_spsa"]
    allowed = [k for k in lock["eligible"] if average(groups[k],"efficiency")>=.8*average(baseline,"efficiency")]
    assert set(allowed)=={k for k in groups if not k.endswith("adam") and average(groups[k],"efficiency")>=.8*average(baseline,"efficiency")}
    assert lock["winner"]==max(allowed,key=lambda k:average(groups[k],"noisy"))
    assert lock["passed"]==(lock["accuracy"]>=.60 and lock["accuracy"]>=average(baseline,"noisy")+.05)
    test_rows = load_json(OUT/"test.json")
    assert {(r["seed"],r["grid"]) for r in test_rows}=={(0,128),(1,128),(2,128),(0,256)}
    for r in test_rows:
        seed,grid = r["seed"],r["grid"]
        folder = OUT/f"{lock['winner']}_{seed}"
        model = np.load(folder/"model.npz")
        p = np.load(folder/f"test_powers_{grid}.npy")
        g = lock["winner"].split("_")[0]
        v = evaluate(g,p,y[split["test"]].numpy(),model["gain"],7000+seed)
        np.testing.assert_array_equal(r["noisy_confusion_sum"],v["noisy_confusion_sum"])
        replay = independent_powers(g,seed,grid//32,x[split["test"][:4]],torch.tensor(model["theta"],device=DEVICE))
        largest_error=max(largest_error,float(np.abs(replay-p[:4]).max()))
    assert largest_error<2e-6
    audit = dict(status="PASS",runs=sum(map(len,groups.values())),max_power_error=largest_error)
    save_json(OUT/"audit.json",audit)
    return audit


if __name__=="__main__":
    print(run_audit())

