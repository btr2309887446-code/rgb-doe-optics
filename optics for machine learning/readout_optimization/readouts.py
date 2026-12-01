"""Shared optical model, count readouts, and training-only gain calibration."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from nonlinear_ml import NonlinearWave, PHOTONS, data, loss_fn

OUT = HERE / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (0, 1, 2)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


class Optics(NonlinearWave):
    def __init__(self, group, seed, sub):
        super().__init__(seed=seed, sub=sub, padding=3, kind="sa")
        self.group = group
        if group == "C":
            regions = self.detector.reshape(self.n, self.n, 10)
            x = (torch.arange(self.n) + .5) / sub - 16
            centers = torch.tensor([-12, -6, 0, 6, 12] * 2)
            left = regions * (x[:, None] < centers)[None, :, :]
            right = regions - left
            ports = torch.cat((left, right.roll(5, dims=2)), dim=2)
            assert torch.equal(ports.sum(2), regions.sum(2))
            assert (ports.sum((0, 1)) == regions.sum((0, 1))[0] / 2).all()
            self.detector = ports.flatten(0, 1)
        self.to(DEVICE)

    def powers(self, u, theta):
        # Supports simultaneous settings, each applied to the same batch.
        batched = theta.ndim == 4
        if not batched:
            theta = theta.unsqueeze(0)
        phases = torch.einsum("slij,ix,jy->slxy", theta, self.basis, self.basis)
        field = u.unsqueeze(0)
        for plane in range(3):
            field = field * torch.exp(1j * phases[:, plane, None])
            padded = F.pad(field, (self.pad,) * 4)
            field = torch.fft.ifft2(torch.fft.fft2(padded) * self.kernel)
            field = field[..., self.pad:self.pad+self.n, self.pad:self.pad+self.n]
            if plane < 2:
                field = self.activate(field)
        p = field.abs().square().flatten(-2) @ self.detector
        return p if batched else p[0]


def score(group, p):
    if group == "C":
        plus, minus = p.chunk(2, dim=-1)
        return (plus - minus) / (plus + minus + 1 / PHOTONS)
    return p / p.sum(-1, keepdim=True).clamp_min(1e-12)


def objective(group, p, y):
    if p.ndim == 2:
        p = p.unsqueeze(0)
    total = p.sum(-1).clamp_min(1e-12)
    if group == "A":
        idx = y[None, :, None].expand(len(p), -1, 1)
        target = p.gather(-1, idx).squeeze(-1).clamp_min(1e-12)
        ce = -(target / total).log()
    else:
        logits = 10 * score(group, p)
        ce = F.cross_entropy(logits.flatten(0, 1), y.repeat(len(p)), reduction="none").reshape_as(total)
    return (ce - .1 * total.log()).mean(-1)


def encoded(model, x):
    return model.input_field(x.to(DEVICE)).to(model.kernel.dtype)


@torch.no_grad()
def measure_split(model, x, theta):
    batch = {2:48, 4:24, 8:6}[model.sub]
    return torch.cat([model.powers(encoded(model, chunk), theta).cpu() for chunk in x.split(batch)]).numpy().astype(float)


def fit_gain(p, labels):
    # Temperature and intercepts fit CE; argmax is equivalent to one fixed gain per port.
    logp = np.log(np.maximum(p, 1e-14))
    def fit(v):
        logits = v[0] * logp + v[1:]
        residual = softmax(logits, axis=1)
        ce = (logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]).mean()
        residual[np.arange(len(labels)), labels] -= 1
        grad = np.r_[(residual * logp).sum() / len(labels), residual.mean(0)]
        return ce, grad
    opt = minimize(fit, np.r_[1., np.zeros(10)], jac=True, method="L-BFGS-B",
                   bounds=[(.1, 100)] + [(None, None)] * 10)
    if not opt.success:
        raise RuntimeError(opt.message)
    return np.exp((opt.x[1:] - opt.x[1:].max()) / opt.x[0])


def prediction(group, p, gain):
    if group == "C":
        plus, minus = np.split(p, 2, axis=-1)
        return ((plus-minus)/(plus+minus+1/PHOTONS)).argmax(-1)
    return (p * gain).argmax(-1)


def evaluate(group, p, y, gain, noise_seed):
    def matrix(pred):
        return np.bincount(10*y+pred, minlength=100).reshape(10, 10)
    truth = matrix(prediction(group, p, gain))
    rng = np.random.default_rng(noise_seed)
    noisy = [matrix(prediction(group, rng.poisson(p * PHOTONS) / PHOTONS, gain)) for _ in range(30)]
    acc = np.trace(noisy, axis1=1, axis2=2) / len(y)
    return dict(ideal=truth.trace()/len(y), noisy=acc.mean(), noise_sd=acc.std(),
                efficiency=p.sum(1).mean(), confusion=truth.tolist(),
                noisy_confusion_sum=np.sum(noisy, axis=0).tolist(), noisy_repeats=acc.tolist())

