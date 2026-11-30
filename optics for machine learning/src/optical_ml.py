"""Optical computing experiments. CPU simulation, NOT a hardware speed benchmark."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse, json, time, platform, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def data():
    ds = load_digits()
    ids = np.arange(len(ds.target))
    train, test = train_test_split(ids, test_size=.2, stratify=ds.target, random_state=42)
    train, val = train_test_split(train, test_size=.2, stratify=ds.target[train], random_state=43)
    intensity = torch.tensor(ds.images / 16, dtype=torch.float32)
    amplitude = intensity.sqrt()
    amplitude /= amplitude.square().sum((-1,-2), keepdim=True).sqrt()
    return amplitude, torch.tensor(ds.target), dict(train=train, val=val, test=test), intensity

class Modal(torch.nn.Module):
    """Ideal 64 orthonormal modes, four phase planes and unitary 2-D DFT mixers.
    No claim that a finite aperture Fourier lens realizes these modes exactly.
    """
    def __init__(self, seed=0, dtype=torch.float32):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.theta = torch.nn.Parameter(.3*torch.randn(4,8,8,generator=gen,dtype=dtype))
        detector = torch.zeros(64,10,dtype=dtype)
        for c in range(10):
            detector[6*c:6*c+6,c] = 1
        self.register_buffer('detector', detector)

    def fields(self, x, theta=None, wavelength=532., cache=False):
        t = self.theta if theta is None else theta
        u=x.to(torch.complex128 if t.dtype==torch.float64 else torch.complex64)
        after=[]
        for p in t:
            u=u*torch.exp(1j*p*532./wavelength)
            after.append(u)
            u=torch.fft.fft2(u,norm='ortho')
        return (u,after) if cache else u

    def forward(self,x,theta=None,wavelength=532.):
        u=self.fields(x,theta,wavelength)
        return u.abs().square().flatten(1)@self.detector

class Wave(torch.nn.Module):
    """Independent 532 nm scalar ASM experiment with 3 finite smooth phase screens."""
    def __init__(self, seed=0, sub=1, padding=2, wavelength=532., dtype=torch.float32):
        super().__init__()
        self.sub, self.n, self.padding = sub, 32*sub, padding
        self.dx, self.z, self.wavelength = 8e-6/sub, .003, wavelength
        self.m=self.n*padding
        self.pad=(self.m-self.n)//2
        g=torch.Generator().manual_seed(seed)
        self.theta=torch.nn.Parameter(.1*torch.randn(3,8,8,generator=g,dtype=dtype))
        x=(torch.arange(self.n,dtype=dtype)+.5)/self.n
        basis=torch.cos(np.pi*torch.arange(8,dtype=dtype)[:,None]*x[None,:])
        self.register_buffer('basis',basis)
        f=torch.fft.fftfreq(self.m,d=self.dx,dtype=torch.float64)
        f2=f[:,None]**2+f[None,:]**2
        wl=wavelength*1e-9
        s=1-wl**2*f2
        root=s.clamp(min=0).sqrt()
        phase=-2*np.pi*self.z*wl*f2/(1+root)
        h=torch.exp(1j*phase)
        h=torch.where(s>=0,h,torch.exp(-2*np.pi*self.z/wl*(-s).clamp(min=0).sqrt()).to(h.dtype)*np.exp(-2j*np.pi*self.z/wl))
        self.register_buffer('kernel',h.to(torch.complex128 if dtype==torch.float64 else torch.complex64))
        coords=(torch.arange(self.n)+.5)/sub-16
        xx,yy=torch.meshgrid(coords,coords,indexing='xy')
        detectors=[]
        for yc in [-7,7]:
            for xc in [-12,-6,0,6,12]:
                detectors.append(((abs(xx-xc)<2)&(abs(yy-yc)<2)).to(dtype))
        self.register_buffer('detector',torch.stack(detectors).flatten(1).T)

    def input_field(self,x):
        # Same continuous bilinear amplitude interpolation at every refinement.
        u=F.interpolate(x[:,None],size=(16*self.sub,)*2,mode='bilinear',align_corners=False)[:,0]
        u=F.pad(u,(8*self.sub,)*4)
        return u/u.square().sum((-1,-2),keepdim=True).sqrt()

    def phases(self,theta=None):
        t=self.theta if theta is None else theta
        return torch.einsum('lij,ix,jy->lxy',t,self.basis,self.basis)

    def fields(self,x,theta=None):
        u=self.input_field(x).to(self.kernel.dtype)
        for p in self.phases(theta):
            u=u*torch.exp(1j*p*532./self.wavelength)
            u=F.pad(u,(self.pad,)*4)
            u=torch.fft.ifft2(torch.fft.fft2(u,norm='ortho')*self.kernel,norm='ortho')
            u=u[:,self.pad:self.pad+self.n,self.pad:self.pad+self.n]
        return u

    def forward(self,x,theta=None):
        return self.fields(x,theta).abs().square().flatten(1)@self.detector

def loss_fn(power,labels):
    # Cross-entropy conditional on detection + penalty for discarding photons.
    total=power.sum(1).clamp_min(1e-12)
    correct=power[torch.arange(len(labels)),labels].clamp_min(1e-12)
    return (-torch.log(correct/total)-.1*torch.log(total)).mean()

@torch.no_grad()
def evaluate(model,x,y,theta=None):
    batch=min(128,max(2,4000000//model.m**2)) if isinstance(model,Wave) else 128
    powers=torch.cat([model(b,theta) for b in x.split(batch)])
    pred=powers.argmax(1)
    return dict(accuracy=float((pred==y).float().mean()),loss=float(loss_fn(powers,y)),
                detector_efficiency=float(powers.sum(1).mean()),
                correct_detector_fraction=float(powers[torch.arange(len(y)),y].mean()),
                confusion=confusion_matrix(y.numpy(),pred.numpy(),labels=np.arange(10)).tolist()), powers

def train_adam(model,x,y,split,epochs,lr,seed,out):
    gen=torch.Generator().manual_seed(seed+100)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    hist=[]; best=float('inf'); best_theta=None; start=time.perf_counter()
    for epoch in range(epochs+1):
        if epoch:
            for ix in torch.tensor(split['train'])[torch.randperm(len(split['train']),generator=gen)].split(64):
                opt.zero_grad(); loss=loss_fn(model(x[ix]),y[ix]); loss.backward(); opt.step()
        if epoch%5==0 or epoch==epochs:
            tr,_=evaluate(model,x[split['train']],y[split['train']])
            va,_=evaluate(model,x[split['val']],y[split['val']])
            hist.append(dict(step=epoch,train=tr,val=va))
            if va['loss']<best: best=va['loss']; best_theta=model.theta.detach().clone(); selected=epoch
            print(type(model).__name__,seed,epoch,round(tr['accuracy'],3),round(va['accuracy'],3),flush=True)
    model.theta.data.copy_(best_theta)
    te,powers=evaluate(model,x[split['test']],y[split['test']])
    result=dict(method='digital_autograd_reference',seed=seed,selected_epoch=selected,
                test=te,history=hist,wall_seconds=time.perf_counter()-start)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'model.npz',theta=best_theta.numpy(),test_powers=powers.numpy())
    save_json(out/'metrics.json',result)
    return result

class IntensityBench:
    """Controller-facing API: only nonnegative detector readings, no fields/gradients."""
    def __init__(self,model,photons=None,seed=1000):
        self._model=model
        self.photons=photons
        self.gen=torch.Generator().manual_seed(seed)
        self.pattern_settings=0; self.sample_exposures=0
    @torch.no_grad()
    def measure(self,x,command):
        p=self._model(x,command)
        self.pattern_settings+=1; self.sample_exposures+=len(x)
        if self.photons is not None:
            p=torch.poisson(p*self.photons,generator=self.gen)/self.photons
        return p

def train_spsa(x,y,split,seed,steps,photons,out,model=None):
    model=Modal(seed) if model is None else model
    bench=IntensityBench(model,photons,seed+3000)
    theta=model.theta.detach().clone()
    gen=torch.Generator().manual_seed(seed+1000)
    mom=torch.zeros_like(theta); var=torch.zeros_like(theta)
    best=float('inf'); hist=[]; start=time.perf_counter()
    batch_size=24 if isinstance(model,Wave) else 48
    directions=4
    # Training controller uses loss scalars and commanded settings only.
    for step in range(steps+1):
        if step:
            ix=torch.tensor(split['train'])[torch.randint(len(split['train']),(batch_size,),generator=gen)]
            grad=torch.zeros_like(theta)
            c=.06/(1+step/1000)**.101
            for _ in range(directions):
                delta=torch.randint(2,theta.shape,generator=gen)*2-1
                plus=loss_fn(bench.measure(x[ix],theta+c*delta),y[ix])
                minus=loss_fn(bench.measure(x[ix],theta-c*delta),y[ix])
                grad+=(plus-minus)/(2*c)*delta/directions
            mom=.9*mom+.1*grad; var=.999*var+.001*grad.square()
            lr=.025/(1+step/2000)**.6
            theta-=lr*(mom/(1-.9**step))/((var/(1-.999**step)).sqrt()+1e-8)
        if step%100==0 or step==steps:
            # Validation and learning curve also use the intensity-only interface.
            row={}
            for key in ['train','val']:
                p=bench.measure(x[split[key]],theta)
                row[key]=dict(accuracy=float((p.argmax(1)==y[split[key]]).float().mean()),loss=float(loss_fn(p,y[split[key]])))
            hist.append(dict(step=step,**row))
            if row['val']['loss']<best: best=row['val']['loss']; best_theta=theta.clone(); selected=step
            if step%500==0: print('SPSA',seed,step,round(row['train']['accuracy'],3),round(row['val']['accuracy'],3),flush=True)
    # Evaluation does not update or select parameters from test labels.
    te,powers=evaluate(model,x[split['test']],y[split['test']],best_theta)
    p_noisy=bench.measure(x[split['test']],best_theta)
    result=dict(method='intensity_only_SPSA_from_random',seed=seed,steps=steps,
        photons_per_input=photons,batch_size=batch_size,directions=directions,
        train_pattern_settings=2*directions*steps,train_sample_exposures=2*directions*steps*batch_size,
        all_pattern_settings=bench.pattern_settings,all_sample_exposures=bench.sample_exposures,
        selected_step=selected,test=te,test_noisy_accuracy=float((p_noisy.argmax(1)==y[split['test']]).float().mean()),
        history=hist,wall_seconds=time.perf_counter()-start)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'model.npz',theta=best_theta.numpy(),test_powers=powers.numpy())
    save_json(out/'metrics.json',result)
    return result

def checks():
    torch.manual_seed(2026)
    m=Modal(3,torch.float64)
    x=torch.rand(5,8,8,dtype=torch.float64); x/=x.square().sum((-1,-2),keepdim=True).sqrt()
    y=torch.tensor([0,1,2,3,4])
    z,after=m.fields(x,cache=True)
    p=z.abs().square().flatten(1)@m.detector
    loss=loss_fn(p,y)
    grad=torch.autograd.grad(loss,m.theta)[0]
    # Wirtinger adjoint q defined by dL=2 Re(q^H dz).
    dlds=.9/p.sum(1,keepdim=True)
    dlds=dlds.expand_as(p).clone()
    dlds[torch.arange(len(y)),y]-=1/p[torch.arange(len(y)),y]
    dldi=(dlds@m.detector.T).reshape_as(z)/len(y)
    q=dldi*z
    adj=[]; interference=[]
    for j in range(3,-1,-1):
        q=torch.fft.ifft2(q,norm='ortho')
        a=after[j]
        adj.append((-2*(q.conj()*a).imag).sum(0))
        # |a+i q|^2-|a-i q|^2 = 4 Im(conj(q) a).
        interference.append(-.5*((a+1j*q).abs().square()-(a-1j*q).abs().square()).sum(0))
        q=q*torch.exp(-1j*m.theta[j])
    adj=torch.stack(adj[::-1]); interference=torch.stack(interference[::-1])
    d=torch.randn_like(m.theta); d/=d.norm(); eps=1e-5
    fd=(loss_fn(m(x,m.theta+eps*d),y)-loss_fn(m(x,m.theta-eps*d),y))/(2*eps)
    exact=(grad*d).sum()
    lin=m.fields(x[:1]+1j*x[1:2])-m.fields(x[:1])-1j*m.fields(x[1:2])
    # Explicit total transfer and quadratic readout identity.
    eye=torch.eye(64,dtype=torch.float64).reshape(64,8,8)
    A=m.fields(eye).flatten(1).T
    direct=x.flatten(1).to(A.dtype)@A.T
    quadratic=[]
    for k in range(10):
        Q=A.conj().T@(m.detector[:,k,None]*A)
        quadratic.append(torch.einsum('bi,ij,bj->b',x.flatten(1).to(A.dtype).conj(),Q,x.flatten(1).to(A.dtype)).real)
    quadratic=torch.stack(quadratic,1)
    result=dict(energy_max_error=float((z.abs().square().sum((-1,-2))-1).abs().max().detach()),
        linearity_max_error=float(lin.abs().max().detach()),
        matrix_max_error=float((z.flatten(1)-direct).abs().max().detach()),
        quadratic_max_error=float((p-quadratic).abs().max().detach()),
        adjoint_relative_error=float(((grad-adj).norm()/grad.norm()).detach()),
        interference_relative_error=float(((grad-interference).norm()/grad.norm()).detach()),
        finite_difference_relative_error=float((abs(fd-exact)/abs(exact)).detach()))
    for k,v in result.items(): assert v<1e-6,(k,v)
    save_json(ROOT/'results/checks.json',result)
    print('Checks',result,flush=True)

def diagnostics(x,y,split):
    xt,yt=x[split['test']],y[split['test']]
    m=Modal(); m.theta.data.copy_(torch.tensor(np.load(ROOT/'results/modal_adam_seed0/model.npz')['theta']))
    robustness=[]
    rng=torch.Generator().manual_seed(81)
    for levels in [2,4,8,16,32,256]:
        theta=torch.round(m.theta.detach()/(2*np.pi)*levels)*(2*np.pi/levels)
        met,_=evaluate(m,xt,yt,theta)
        robustness.append(dict(kind='phase_levels',value=levels,accuracy=met['accuracy']))
    for sigma in [0.,.02,.05,.1,.2,.4]:
        acc=[]
        for _ in range(10):
            theta=m.theta.detach()+sigma*torch.randn(m.theta.shape,generator=rng)
            met,_=evaluate(m,xt,yt,theta); acc.append(met['accuracy'])
        robustness.append(dict(kind='static_phase_error_rad',value=sigma,accuracy=float(np.mean(acc)),std=float(np.std(acc))))
    _,power=evaluate(m,xt,yt)
    for photons in [100,1000,10000,100000]:
        acc=[]
        for _ in range(30):
            counts=torch.poisson(power*photons,generator=rng)
            acc.append(float((counts.argmax(1)==yt).float().mean()))
        robustness.append(dict(kind='input_photons',value=photons,accuracy=float(np.mean(acc)),std=float(np.std(acc))))
    save_json(ROOT/'results/modal_robustness.json',robustness)
    # Physical ASM same commanded smooth phase functions, fixed physical detector regions.
    wt=torch.tensor(np.load(ROOT/'results/wave_adam_seed0/model.npz')['theta'])
    results=[]; ref_power=None
    for sub,pad in [(1,2),(1,3),(2,2),(2,3),(4,3),(4,4),(8,3)]:
        w=Wave(sub=sub,padding=pad); w.theta.data.copy_(wt)
        met,p=evaluate(w,xt,yt)
        if ref_power is None: ref_power=p
        results.append(dict(subpixels=sub,padding=pad,grid=w.m,**met,
            mean_power_L1_vs_training=float((p-ref_power).abs().sum(1).mean())))
        np.save(ROOT/f'results/wave_power_sub{sub}_pad{pad}.npy',p.numpy())
        print('Wave refinement',sub,pad,met['accuracy'],flush=True)
    save_json(ROOT/'results/wave_refinement.json',results)
    wt_spsa=torch.tensor(np.load(ROOT/'results/wave_spsa_seed0/model.npz')['theta'])
    spsa_refinement=[]
    for sub,pad in [(1,2),(2,3),(4,3),(8,3)]:
        w=Wave(sub=sub,padding=pad); w.theta.data.copy_(wt_spsa)
        met,p=evaluate(w,xt,yt)
        spsa_refinement.append(dict(subpixels=sub,padding=pad,grid=w.m,**met))
        np.save(ROOT/f'results/wave_spsa_power_sub{sub}_pad{pad}.npy',p.numpy())
    save_json(ROOT/'results/wave_spsa_refinement.json',spsa_refinement)
    wavelengths=[]
    for wl in [488.,520.,532.,545.,633.]:
        w=Wave(sub=2,padding=3,wavelength=wl); w.theta.data.copy_(wt)
        met,_=evaluate(w,xt,yt); wavelengths.append(dict(wavelength_nm=wl,**met))
    save_json(ROOT/'results/wave_wavelength.json',wavelengths)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['all','checks','modal','spsa','wave','wave_spsa','diagnostics'],default='all'); args=ap.parse_args()
    x,y,split,intensity=data()
    (ROOT/'results').mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'results/dataset.npz',amplitude=x.numpy(),intensity=intensity.numpy(),labels=y.numpy(),**split)
    save_json(ROOT/'results/environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='CPU',threads=4,split={k:len(v) for k,v in split.items()},split_seed=[42,43],dataset='sklearn load_digits, not MNIST',date='2026-11-30'))
    if args.stage in ['all','checks']: checks()
    if args.stage in ['all','modal']:
        for seed in [0,1,2]: train_adam(Modal(seed),x,y,split,100,.035,seed,ROOT/f'results/modal_adam_seed{seed}')
        clf=LogisticRegression(C=1.,max_iter=2000)
        clf.fit(x[split['train']].flatten(1).numpy(),y[split['train']].numpy())
        save_json(ROOT/'results/electronic_baseline.json',dict(model='L2 logistic regression on the identical 64 amplitude features, C=1 fixed',test_accuracy=float(clf.score(x[split['test']].flatten(1).numpy(),y[split['test']].numpy()))))
    if args.stage in ['all','spsa']:
        for seed in [0,1,2]: train_spsa(x,y,split,seed,5000,100000,ROOT/f'results/modal_spsa_seed{seed}')
    if args.stage in ['all','wave']: train_adam(Wave(),x,y,split,80,.025,0,ROOT/'results/wave_adam_seed0')
    if args.stage in ['all','wave_spsa']:
        train_spsa(x,y,split,0,2000,100000,ROOT/'results/wave_spsa_seed0',model=Wave())
    if args.stage in ['all','diagnostics']: diagnostics(x,y,split)

if __name__=='__main__': main()
