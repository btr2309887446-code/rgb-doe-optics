"""Run prepare, predict, score as separate processes. Predict reads only image arrays and masks."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
BLIND=OUT/"blind"
ARCHIVE_SHA="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
N0=64e-6*10e-6*1e-4/(6.62607015e-34*299792458/532e-9)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def read(name):
    return json.loads(name.read_text(encoding="utf8"))


def canonical(images):
    divisor=np.gcd.reduce(images,axis=1)
    return set(map(bytes,(images/divisor[:,None]).astype("uint8")))


def prepare():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    BLIND.mkdir(parents=True,exist_ok=True)
    zip_path=OUT/"uci_optdigits.zip"
    assert digest(zip_path)==ARCHIVE_SHA
    with zipfile.ZipFile(zip_path) as z:
        old,ext=[np.loadtxt(io.BytesIO(z.read("optdigits."+s)),dtype=np.uint8,delimiter=",") for s in ["tes","tra"]]
    d=load_digits()
    np.testing.assert_array_equal(old,np.c_[d.data,d.target])
    ids=np.arange(len(old))
    tr,te=train_test_split(ids,test_size=.2,stratify=old[:,-1],random_state=42)
    tr,va=train_test_split(tr,test_size=.2,stratify=old[tr,-1],random_state=43)
    splits=dict(train=old[tr,:64],val=old[va,:64],project=old[te,:64],external=ext[:,:64])
    overlap={}
    for i,(a,aa) in enumerate(splits.items()):
        for b,bb in list(splits.items())[i+1:]:
            overlap[a+"_"+b]=len(canonical(aa)&canonical(bb))
    assert not any(overlap.values()),overlap
    np.save(BLIND/"project_ids.npy",te)
    for name in ["project","external"]:
        np.save(BLIND/(name+"_images.npy"),splits[name])
    models={}
    for k,flag in [(8,"true"),(24,"true"),(24,"shuffle")]:
        for s in range(3):
            key=f"fresh_{k}_{flag}_{s}"
            models[key]=OUT/key/"theta.npy"
    k=read(OUT/"phase_lock.json")["k"]
    for s in range(3):
        models[f"selected_{s}"]=OUT/f"phase{k}_{s}"/"theta.npy"
    assert (OUT/"fresh_lock.json").exists()
    save(BLIND/"locked.json",dict(uci_sha=ARCHIVE_SHA,split_sizes={k:len(v) for k,v in splits.items()},
         content_overlap_ignoring_brightness=overlap,model_sha={k:digest(p) for k,p in models.items()},
         model_paths={k:str(p.relative_to(OUT)) for k,p in models.items()},
         image_sha={k:digest(BLIND/(k+"_images.npy")) for k in ("project","external")},
         source_sha={p.name:digest(p) for p in ROOT.glob("*.py")},
         project_ids_sha=digest(BLIND/"project_ids.npy")))


class IndependentASM:
    def __init__(self,theta,n=128):
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n=n
        self.dx=256e-6/n
        centers=(np.arange(n)+.5)/n
        cos=np.cos(np.pi*np.arange(theta.shape[1])[:,None]*centers)
        phase=cos.T@theta.astype(float)@cos
        self.mask=torch.as_tensor(np.exp(1j*phase).astype("complex64"),device=self.device)
        freq=np.fft.fftfreq(n*3,self.dx)
        k=2*np.pi/532e-9
        kxy2=(2*np.pi)**2*(freq[:,None]**2+freq[None,:]**2)
        kz=np.sqrt((k*k-kxy2).astype(complex))
        self.kernel=torch.as_tensor(np.exp(1j*.003*(kz-k)).astype("complex64"),device=self.device)
        coords=(centers-.5)*256
        self.masks=[]
        for cy in [-56,56]:
            for cx in [-96,-48,0,48,96]:
                self.masks.append(((np.abs(coords[:,None]-cy)<16)&(coords[None,:]>=cx-16)&(coords[None,:]<cx)))
        for cy in [56,-56]:
            for cx in [-96,-48,0,48,96]:
                self.masks.append(((np.abs(coords[:,None]-cy)<16)&(coords[None,:]>=cx)&(coords[None,:]<cx+16)))
        self.det=torch.as_tensor(np.stack(self.masks,axis=-1).reshape(n*n,20).astype("float32"),device=self.device)

    @torch.inference_mode()
    def __call__(self,images):
        n=self.n
        powers=[]
        for a in np.array_split(images,(len(images)+23)//24):
            raw=torch.as_tensor(a,device=self.device,dtype=torch.float32).reshape(-1,1,8,8).sqrt()
            inner=F.interpolate(raw,size=(n//2,n//2),mode="bilinear",align_corners=False)[:,0]
            u=F.pad(inner/inner.square().sum((-2,-1),keepdim=True).sqrt(),(n//4,)*4)
            for layer in range(3):
                spectrum=torch.fft.fft2(F.pad(u*self.mask[layer],(n,)*4))
                u=torch.fft.ifft2(spectrum*self.kernel)[:,n:2*n,n:2*n]
                if layer<2:
                    radiance=64e-6*u.abs().square()/self.dx**2
                    u=u*(.60-.15/(1+radiance/2000)).sqrt()
            p=u.abs().square().flatten(1)@self.det
            powers.append(p.cpu().numpy().astype(float))
        return np.concatenate(powers)


def contrasts(p):
    a,b=np.split(p,2,axis=-1)
    return (a-b)/(a+b+1)


def predict():
    lock=read(BLIND/"locked.json")
    checks={}
    for name in ("project","external"):
        path=BLIND/(name+"_images.npy")
        assert digest(path)==lock["image_sha"][name]
        x=np.load(path)
        for key,path in lock["model_paths"].items():
            file=OUT/path
            assert digest(file)==lock["model_sha"][key]
            solver=IndependentASM(np.load(file))
            p=solver(x)
            assert p.min()>=0 and p.sum(1).max()<=1
            seed=int(key.split("_")[-1])
            rng=np.random.default_rng(11000+seed)
            votes=np.zeros((len(x),10),dtype=np.uint8)
            for _ in range(30):
                which=contrasts(rng.poisson(N0*p)).argmax(1)
                votes[np.arange(len(x)),which]+=1
            f=BLIND/f"{name}_{key}.npz"
            np.savez_compressed(f,votes=votes,expected_scores=contrasts(N0*p),flux=p)
            checks[f.name]=digest(f)
    save(BLIND/"predictions_sealed.json",dict(lock_sha=digest(BLIND/"locked.json"),predictions=checks))
    print("sealed",len(checks),"label-free prediction files",flush=True)


def score_outputs():
    lock=read(BLIND/"locked.json")
    seal=read(BLIND/"predictions_sealed.json")
    assert seal["lock_sha"]==digest(BLIND/"locked.json")
    assert digest(OUT/"uci_optdigits.zip")==ARCHIVE_SHA
    assert digest(BLIND/"project_ids.npy")==lock["project_ids_sha"]
    with zipfile.ZipFile(OUT/"uci_optdigits.zip") as z:
        old,ext=[np.loadtxt(io.BytesIO(z.read("optdigits."+s)),usecols=(64,),dtype=int,delimiter=",") for s in ["tes","tra"]]
    truth={"project":old[np.load(BLIND/"project_ids.npy")],"external":ext}
    out={}
    replay_error=[]
    for name,y in truth.items():
        out[name]={}
        for family in ("selected","fresh_8_true","fresh_24_true","fresh_24_shuffle"):
            rates,margins,ideal=[],[],[]
            for s in range(3):
                f=BLIND/f"{name}_{family}_{s}.npz"
                assert digest(f)==seal["predictions"][f.name]
                with np.load(f) as a:
                    votes=a["votes"]
                    assert (votes.sum(1)==30).all()
                    rates.append(votes[np.arange(len(y)),y]/30)
                    scores=a["expected_scores"]
                    ideal.append(float((scores.argmax(1)==y).mean()))
                    true=scores[np.arange(len(y)),y].copy()
                    scores[np.arange(len(y)),y]=-np.inf
                    margins.append(true-scores.max(1))
                    if name=="project" and family=="selected":
                        p=np.load(OUT/f"phase{read(OUT/'phase_lock.json')['k']}_{s}"/"test_powers_4.npy")
                        error=np.abs(p-a["flux"]).max()
                        assert error<2e-6,error
                        replay_error.append(float(error))
            freq=np.mean(rates,axis=0)
            rng=np.random.default_rng(17001)
            interval=np.quantile([freq[rng.integers(len(y),size=len(y))].mean() for _ in range(3000)],[.025,.975])
            out[name][family]=dict(noisy=float(freq.mean()),per_seed=np.mean(rates,axis=1).tolist(),
                    ideal=float(np.mean(ideal)),median_margin=float(np.median(margins)),
                    ci95=interval.tolist())
    for name,y in truth.items():
        paired=[]
        for seed in range(3):
            with np.load(BLIND/f"{name}_fresh_8_true_{seed}.npz") as a, np.load(BLIND/f"{name}_fresh_24_true_{seed}.npz") as b:
                small=a["expected_scores"].argmax(1)==y
                large=b["expected_scores"].argmax(1)==y
            paired.append(dict(seed=seed,corrected=int((~small&large).sum()),regressed=int((small&~large).sum()),
                               both_right=int((small&large).sum()),both_wrong=int((~small&~large).sum())))
        out[name]["paired_expected"]=paired
    out["selected_flux_replay_max_error"]=max(replay_error)
    save(BLIND/"audit.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","predict","score"])
    stage=parser.parse_args().stage
    {"prepare":prepare,"predict":predict,"score":score_outputs}[stage]()

