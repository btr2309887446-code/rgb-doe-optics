"""Run all stages locally; a metrics.json marks one completed, reusable seed."""
import argparse
import hashlib
import io
import platform
import time
import zipfile
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from readouts import (DEVICE, HERE, OUT, PHOTONS, SEEDS, Optics, data, encoded, evaluate,
                      fit_gain, load_json, measure_split, np, objective, save_json, torch)

ARCHIVE = HERE.parents[1] / "optics-ml-2026-11-30.zip"


def stage_one(x, y, split):
    rows = []
    tr, va = split["train"], split["val"]
    yt, yv = y[tr].numpy(), y[va].numpy()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for seed in SEEDS:
            model = Optics("A", seed, 4)
            name = f"optics for machine learning/nonlinear/results/sa_spsa_ce_seed{seed}/model.npz"
            weights = np.load(io.BytesIO(archive.read(name)))
            for key in ("theta", "initial_theta"):
                t = torch.as_tensor(weights[key], device=DEVICE)
                p = measure_split(model, x[np.r_[tr, va]], t)
                a, b = np.split(p, [len(tr)])
                gain = fit_gain(a, yt)
                def fraction(arr):
                    return arr / arr.sum(-1, keepdims=True).clip(1e-12)
                lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
                lr.fit(fraction(a), yt)
                rows.append(dict(seed=seed, weights=key, raw=float((b.argmax(1)==yv).mean()),
                                 calibrated=evaluate("A", b, yv, gain, 42),
                                 logistic=lr.score(fraction(b), yv), gains=gain.tolist()))
    save_json(OUT/"archive_baseline.json", rows)


def training(group, method, seed, x, y, split, folder):
    model = Optics(group, seed, 2)
    train, val = split["train"], split["val"]
    u, labels = encoded(model, x[train]), y[train].to(DEVICE)
    vu, vy = encoded(model, x[val]), y[val].to(DEVICE)
    generator = torch.Generator().manual_seed(seed + 1000)
    perturb = torch.Generator(device=DEVICE).manual_seed(seed + 2000)
    shot = torch.Generator(device=DEVICE).manual_seed(seed + 3000)
    validation_shot = torch.Generator(device=DEVICE).manual_seed(seed + 4000)
    digital = method == "adam"
    theta = model.theta if digital else model.theta.detach().clone()
    theta0 = theta.detach().cpu().numpy().copy()
    optimizer = torch.optim.Adam([theta], lr=.025) if digital else None
    mom, var = torch.zeros_like(theta), torch.zeros_like(theta)
    steps, interval = (100, 5) if digital else (3000, 100)
    best, history, settings = float("inf"), [], 0
    now = time.monotonic()
    for step in range(steps+1):
        if step and digital:
            for ix in torch.randperm(len(u), generator=generator).split(48):
                optimizer.zero_grad()
                loss = objective(group, model.powers(u[ix], theta), labels[ix])
                loss.sum().backward()
                optimizer.step()
        elif step:
            ix = torch.randint(len(u), (24,), generator=generator)
            c = .06/(1+step/1000)**.101
            delta = torch.randint(2, (4, *theta.shape), device=DEVICE, generator=perturb)*2-1
            active = slice(None) if method == "spsa" else slice((step-1)%3, (step-1)%3+1)
            if method == "grouped":
                mask = torch.zeros_like(theta)
                mask[active] = 1
                delta = delta*mask
            commands = theta + c*torch.cat((delta, -delta))
            with torch.no_grad():
                p = model.powers(u[ix], commands)
                counts = torch.poisson(p*PHOTONS, generator=shot)
                plus, minus = objective(group, counts/PHOTONS, labels[ix]).chunk(2)
                grad = ((plus-minus)[:,None,None,None]*delta/(2*c)).mean(0)[active]
                mom[active].mul_(.9).add_(grad, alpha=.1)
                var[active].mul_(.999).addcmul_(grad, grad, value=.001)
                k = step if method == "spsa" else (step-1)//3+1
                lr = .025/(1+step/2000)**.6
                theta[active] -= lr*(mom[active]/(1-.9**k))/((var[active]/(1-.999**k)).sqrt()+1e-8)
            settings += len(commands)
        if step % interval == 0:
            with torch.no_grad():
                pv = torch.cat([model.powers(part, theta) for part in vu.split(48)])
                if not digital:
                    pv = torch.poisson(pv*PHOTONS, generator=validation_shot)/PHOTONS
                value = objective(group, pv, vy).item()
                if not np.isfinite(value):
                    raise FloatingPointError(f"{group}/{method}/{seed}, step {step}")
                history.append(dict(step=step, validation_loss=value))
                if value < best:
                    best, selected = value, step
                    best_theta = theta.detach().cpu().numpy().copy()
            if step and step % (25 if digital else 500) == 0:
                print(folder.name, step, round(time.monotonic()-now,1), flush=True)
    assert settings == (0 if digital else 24000)
    return theta0, best_theta, dict(selected=selected, history=history, seconds=time.monotonic()-now,
             settings=settings, training_exposures=settings*24,
             checkpoint_val_exposures=0 if digital else len(history)*len(val))


def run_seed(group, method, seed, x, y, split):
    folder = OUT / f"{group}_{method}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"metrics.json"
    if path.exists() and (folder/"model.npz").exists():
        return load_json(path)
    print("Starting", folder.name, flush=True)
    initial, best, metrics = training(group, method, seed, x, y, split, folder)
    model = Optics(group, seed, 4)
    theta = torch.as_tensor(best, device=DEVICE)
    tr, va = split["train"], split["val"]
    gain = np.ones(10)
    if group != "C":
        pt = measure_split(model, x[tr], theta)
        if method != "adam":
            pt = np.random.default_rng(5000+seed).poisson(pt*PHOTONS)/PHOTONS
        gain = fit_gain(pt, y[tr].numpy())
    pv = measure_split(model, x[va], theta)
    metrics.update(group=group, method=method, seed=seed,
                   calibration_exposures=len(tr) if group != "C" else 0,
                   fine_val_exposures=30*len(va),
                   validation=evaluate(group, pv, y[va].numpy(), gain, 6000+seed))
    np.savez_compressed(folder/"model.tmp.npz", theta=best, initial_theta=initial, gain=gain, val_powers=pv)
    (folder/"model.tmp.npz").replace(folder/"model.npz")
    save_json(path, metrics)
    print("Finished",folder.name,metrics["validation"]["noisy"], flush=True)
    return metrics


def average(rows, key):
    return float(np.mean([r["validation"][key] for r in rows]))


def final_tests(key, x, y, split):
    group, method = key.split("_")
    ix = split["test"]
    rows = []
    for seed in SEEDS:
        folder = OUT / f"{key}_{seed}"
        with np.load(folder/"model.npz") as saved:
            theta = torch.as_tensor(saved["theta"], device=DEVICE)
            for sub in ([4,8] if seed==0 else [4]):
                m = Optics(group, seed, sub)
                p = measure_split(m, x[ix], theta)
                met = evaluate(group, p, y[ix].numpy(), saved["gain"], 7000+seed)
                np.save(folder/f"test_powers_{m.n}.npy",p)
                rows.append(dict(seed=seed, grid=m.n, test_exposures=30*len(ix), **met))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all","baseline","digital"], default="all")
    args = parser.parse_args()
    x,y,split,_ = data()
    sources = [HERE/"run.py", HERE/"readouts.py", HERE.parent/"src/nonlinear_ml.py", HERE.parent/"src/optical_ml.py"]
    config = dict(source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  seeds=list(SEEDS), photons=PHOTONS, device=str(DEVICE), torch_version=str(torch.__version__),
                  device_name=torch.cuda.get_device_name() if DEVICE.type=="cuda" else platform.processor(),
                  archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                  split_sizes={k:len(v) for k,v in split.items()}, train_grid=64, validation_grid=128,
                  adam_epochs=100, adam_batch=48, spsa_steps=3000, batch=24, directions=4,
                  temperature_multiplier=10, efficiency_weight=.1, noise_repeats=30)
    cfg = OUT/"config.json"
    if cfg.exists() and load_json(cfg)!=config:
        raise RuntimeError("Results have a different configuration. Preserve them and use a fresh results directory.")
    save_json(cfg,config)
    if not (OUT/"archive_baseline.json").exists():
        stage_one(x,y,split)
    if args.stage=="baseline":
        return
    def runs(g,m):
        return [run_seed(g,m,s,x,y,split) for s in SEEDS]
    digital = {g:runs(g,"adam") for g in "ABC"}
    ten = max("AB",key=lambda g:average(digital[g],"noisy"))
    gate = (average(digital["C"],"noisy") >= average(digital[ten],"noisy")+.03 and
            average(digital["C"],"efficiency") >= .8*average(digital[ten],"efficiency"))
    chosen = "C" if gate else ten
    save_json(OUT/"digital_decision.json",dict(ten=ten, chosen=chosen, differential_pass=gate))
    if args.stage=="digital":
        return
    outcomes = {}
    for g,method in dict.fromkeys([(ten,"spsa"),(chosen,"spsa"),(chosen,"grouped")]):
        outcomes[f"{g}_{method}"] = runs(g,method)
    baseline = outcomes[f"{ten}_spsa"]
    eligible = [k for k,v in outcomes.items() if average(v,"efficiency") >= .8*average(baseline,"efficiency")]
    winner = max(eligible,key=lambda k:average(outcomes[k],"noisy"))
    acc = average(outcomes[winner],"noisy")
    decision = dict(winner=winner, baseline=f"{ten}_spsa", baseline_accuracy=average(baseline,"noisy"),
                    accuracy=acc, gain=acc-average(baseline,"noisy"), eligible=eligible,
                    passed=acc>=.60 and acc>=average(baseline,"noisy")+.05)
    save_json(OUT/"locked_decision.json",decision)
    save_json(OUT/"test.json",final_tests(winner,x,y,split))
    print("Completed",decision,flush=True)


if __name__ == "__main__":
    main()

