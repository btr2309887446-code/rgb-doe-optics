"""Frozen-model confirmation on both the project split and previously unused UCI writers."""
import hashlib
import io
import urllib.request
import zipfile
from sklearn.datasets import load_digits
from phase_search import make_model
from count_feedback import fit, normalize
from ports import RESULTS, PHOTONS, DEVICE, SEEDS, features, model_weights, data, np, torch, save_json, load_json
from readouts import measure_split, prediction

URL="https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SHA="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def external():
    file=RESULTS/"uci_optdigits.zip"
    if not file.exists():
        with urllib.request.urlopen(URL,timeout=40) as resp: raw=resp.read()
        assert hashlib.sha256(raw).hexdigest()==SHA
        file.write_bytes(raw)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(file) as z:
        tables=[np.loadtxt(io.BytesIO(z.read("optdigits."+ext)),dtype=int,delimiter=",") for ext in ("tes","tra")]
    ds=load_digits()
    np.testing.assert_array_equal(tables[0],np.c_[ds.data,ds.target])
    assert not {tuple(r) for r in tables[0][:,:64]}.intersection(tuple(r) for r in tables[1][:,:64])
    x=torch.tensor(tables[1][:,:64].reshape(-1,8,8)/16,dtype=torch.float32).sqrt()
    return x / x.square().sum((1,2),keepdim=True).sqrt(),tables[1][:,64]


def aggregate(vecs):
    rate=np.mean(vecs,axis=0)
    rng=np.random.default_rng(17001)
    bootstrap=np.array([rate[rng.integers(len(rate),size=len(rate))].mean() for _ in range(3000)])
    return dict(noisy=float(rate.mean()),ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                n=len(rate),seed_accuracy=[float(v.mean()) for v in vecs])


def sampled_scores(p,labels,s,group,decode=None):
    rng=np.random.default_rng(11000+s)
    votes=np.zeros(len(labels))
    for _ in range(30):
        counts=rng.poisson(PHOTONS*p)
        pred=prediction(group,counts/PHOTONS,np.ones(10)) if decode is None else decode(normalize(counts))
        votes+=pred==labels
    return votes/30


def run():
    x,y,sp,_=data()
    ext,ext_y=external()
    k=load_json(RESULTS/"phase_lock.json")["k"]
    rows={}
    # Choose the hybrid readout using training & original validation records only.
    info=[load_json(p) for p in RESULTS.glob("feedback_theta_*/metrics.json")]
    names=sorted({r["name"] for r in info})
    assert len(info)==12
    tile=max(names,key=lambda n:np.mean([r["hybrid_noisy"] for r in info if r["name"]==n]))
    save_json(RESULTS/"confirmation_lock.json",dict(phase_k=k,hybrid=tile,external_file_sha256=SHA))
    datasets={"project":(x[sp["test"]],y[sp["test"]].numpy()),"external":(ext,ext_y)}
    for mode in ("phase","hybrid"):
        by_set={key:[] for key in datasets}
        for s in SEEDS:
            if mode=="phase":
                theta=np.load(RESULTS/f"phase{k}_{s}"/"theta.npy")
                model=make_model(k,s,4,theta)
            else:
                theta=model_weights(s)["theta"]
                tr=sp["train"]
                f=features(x[tr],theta)[tile]
                probe=fit(normalize(np.random.default_rng(13500+s).poisson(PHOTONS*f)),y[tr].numpy())
            for key,(xx,yy) in datasets.items():
                if mode=="phase":
                    flux=measure_split(model,xx,model.theta.detach())
                    v=sampled_scores(flux,yy,s,"C")
                else:
                    flux=features(xx,theta)[tile]
                    v=sampled_scores(flux,yy,s,"hybrid",probe)
                by_set[key].append(v)
                np.save(RESULTS/f"{key}_{mode}_seed{s}_per_image.npy",v)
        rows[mode]={key:aggregate(values) for key,values in by_set.items()}
        print(mode,rows[mode],flush=True)
    save_json(RESULTS/"confirmation.json",rows)


if __name__=="__main__":
    run()

