"""Lock model selection, run independent image-only inference, then score sealed predictions."""
import argparse
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"accuracy90"))
from blind_audit import (IndependentASM, BLIND, ARCHIVE_SHA, N0, contrasts, digest, read, save)
OUT=HERE/"results"
AUDIT=OUT/"blind"


def lock(lr):
    AUDIT.mkdir(exist_ok=True)
    prior=read(BLIND/"locked.json")
    models={}
    for seed in range(3):
        for family,mode,filename in [("paired","paired","best"),("budget","paired","budget"),
                                      ("shuffled","shuffled","best")]:
            file=OUT/f"{mode}_{seed}_{lr:g}"/(filename+".npy")
            models[f"{family}_{seed}"]=dict(path=str(file.relative_to(OUT)),sha=digest(file))
    payload=dict(models=models,source={p.name:digest(p) for p in HERE.glob("*.py") if p.name!="report.py"},
                 solver_sha=digest(HERE.parent/"accuracy90"/"blind_audit.py"),
                 images=prior["image_sha"],ids=prior["project_ids_sha"],overlap=prior["content_overlap_ignoring_brightness"],
                 lr=lr,split=prior["split_sizes"],archive=ARCHIVE_SHA)
    path=AUDIT/"lock.json"
    if path.exists() and read(path)!=payload:
        raise ValueError("A different experiment has already been sealed")
    save(path,payload)


def predict():
    record=read(AUDIT/"lock.json")
    assert record["solver_sha"]==digest(HERE.parent/"accuracy90"/"blind_audit.py")
    for name,sha in record["source"].items():
        assert digest(HERE/name)==sha,name
    # Freeze the fine-grid continuation separately, before reading either image set.

    models=dict(record["models"])
    for seed in range(3):
        for mode in ["paired","shuffled"]:
            file=OUT/f"fine_{mode}_{seed}_{record['lr']:g}"/"best.npy"
            models[f"fine_{mode}_{seed}"]=dict(path=str(file.relative_to(OUT)),sha=digest(file))
    final=dict(base_lock=digest(AUDIT/"lock.json"),models=models)
    finalpath=AUDIT/"final_lock.json"
    if finalpath.exists() and read(finalpath)!=final:
        raise ValueError("Fine-grid selection differs from the sealed experiment")
    save(finalpath,final)
    files={}
    for name,sha in record["images"].items():
        path=BLIND/(name+"_images.npy")
        assert digest(path)==sha
        imgs=np.load(path)
        for key,spec in models.items():
            weight=OUT/spec["path"]
            assert digest(weight)==spec["sha"]
            theta=np.load(weight)
            solver=IndependentASM(theta,n=128)
            t=(np.arange(64)+.5)/64
            b=np.cos(np.pi*np.arange(24)[:,None]*t)
            pix=np.exp(1j*(b.T@theta.astype(float)@b)).repeat(2,-2).repeat(2,-1)
            solver.mask=torch.as_tensor(pix.astype(np.complex64),device=solver.device)
            powers=solver(imgs)
            assert np.isfinite(powers).all() and powers.min()>=0 and powers.sum(1).max()<=1
            rng=np.random.default_rng(970113+int(key[-1]))
            decisions=np.stack([contrasts(rng.poisson(N0*powers)).argmax(-1) for _ in range(30)])
            f=AUDIT/f"{name}_{key}.npz"
            np.savez_compressed(f,decisions=decisions.astype("uint8"),
                                expected=contrasts(N0*powers).argmax(-1).astype("uint8"))
            files[f.name]=digest(f)
    save(AUDIT/"seal.json",dict(lock_sha=digest(AUDIT/"lock.json"),final_sha=digest(finalpath),files=files))


def score():
    rec=read(AUDIT/"lock.json")
    seal=read(AUDIT/"seal.json")
    assert seal["lock_sha"]==digest(AUDIT/"lock.json")
    assert seal["final_sha"]==digest(AUDIT/"final_lock.json")
    ids=BLIND/"project_ids.npy"
    assert digest(ids)==rec["ids"]
    archive=BLIND.parent/"uci_optdigits.zip"
    assert digest(archive)==rec["archive"]==ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        labels=[np.loadtxt(io.BytesIO(z.read("optdigits."+s)),usecols=(64,),delimiter=",",dtype=int)
                for s in ["tes","tra"]]
    result={}
    for name,y in [("project",labels[0][np.load(ids)]),("external",labels[1])]:
        groups={}
        for family in ["paired","budget","shuffled","fine_paired","fine_shuffled"]:
            sample_rates=[]
            seed_rates=[]
            expected=[]
            for seed in range(3):
                f=AUDIT/f"{name}_{family}_{seed}.npz"
                assert digest(f)==seal["files"][f.name]
                with np.load(f) as a:
                    assert a["decisions"].shape==(30,len(y))
                    hits=a["decisions"]==y[None]
                    sample_rates.append(hits.mean(0))
                    seed_rates.append(float(hits.mean()))
                    expected.append(float((a["expected"]==y).mean()))
            freq=np.mean(sample_rates,axis=0)
            rng=np.random.default_rng(14009)
            ci=np.quantile([freq[rng.integers(len(y),size=len(y))].mean() for _ in range(3000)],[.025,.975])
            groups[family]=dict(accuracy=float(freq.mean()),per_seed=seed_rates,
                                ci_by_image=ci.tolist(),expected=expected)
        result[name]=groups
    save(AUDIT/"score.json",result)
    print(result,flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=["predict","images-only","score"])
    stage=arg.parse_args().stage
    if stage=="predict":
        import subprocess
        subprocess.run([sys.executable,"-B",str(HERE/"refine.py")],check=True)
        subprocess.run([sys.executable,"-B",str(HERE/"blind.py"),"images-only"],check=True)
    elif stage=="images-only":
        predict()
    else:
        score()



