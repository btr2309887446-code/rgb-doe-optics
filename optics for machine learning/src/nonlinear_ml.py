"""Finite-aperture DOE + two saturable absorber planes, in absolute power units.
No layerwise renormalization; all results are simulated, not device measurements.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from optical_ml import ROOT, Wave, data, loss_fn, save_json

OUT=ROOT/'nonlinear'
CONFIG=dict(wavelength_nm=532.,aperture_um=256.,input_width_um=128.,
    distances_mm=[3.,3.,3.],phase_planes=3,phase_coefficients_per_plane=64,
    absorber_planes_mm=[3.,6.],saturable_loss=.15,nonsaturable_loss=.40,
    saturation_intensity_W_m2=2000.,input_power_W=64e-6,
    exposure_s=10e-6,readout_transmission=1e-4,quantum_efficiency=1.,
    train_subpixels=2,train_padding=3,seeds=[0,1,2],epochs=100,
    spsa_steps=3000,spsa_batch=24,spsa_directions=4,
    source='Effective graphene-like thin-film SA; nominal parameters, not a measured device fit',
    sa_reference='https://www.mdpi.com/2304-6732/10/5/543',
    same_dataset_and_split_as_linear_baseline=True)
PHOTON_ENERGY=6.62607015e-34*299792458/(532e-9)
PHOTONS=CONFIG['input_power_W']*CONFIG['exposure_s']*CONFIG['readout_transmission']/PHOTON_ENERGY

class NonlinearWave(Wave):
    def __init__(self,seed=0,sub=2,padding=3,kind='sa',power_scale=1.,dtype=torch.float32):
        super().__init__(seed=seed,sub=sub,padding=padding,dtype=dtype)
        self.kind,self.power_scale=kind,power_scale

    def transmission(self,intensity):
        if self.kind=='linear': return torch.ones_like(intensity)
        if self.kind=='fixed_loss': return torch.full_like(intensity,1-CONFIG['nonsaturable_loss']-CONFIG['saturable_loss'])
        return 1-CONFIG['nonsaturable_loss']-CONFIG['saturable_loss']/(1+intensity/CONFIG['saturation_intensity_W_m2'])

    def activate(self,u):
        intensity=CONFIG['input_power_W']*u.abs().square()/self.dx**2
        return u*torch.sqrt(self.transmission(intensity))

    def propagate(self,u):
        u=F.pad(u,(self.pad,)*4)
        u=torch.fft.ifft2(torch.fft.fft2(u,norm='ortho')*self.kernel,norm='ortho')
        return u[:,self.pad:self.pad+self.n,self.pad:self.pad+self.n]

    def propagate_encoded(self,u,theta=None,trace=False):
        # Input already carries sqrt(power_scale); no normalization in this routine.
        records=[]
        if trace: records.append(('input',u))
        for layer,p in enumerate(self.phases(theta)):
            u=u*torch.exp(1j*p)
            if trace: records.append((f'DOE{layer+1}_after',u))
            u=self.propagate(u)
            if trace: records.append((f'propagation{layer+1}_after',u))
            if layer<2:
                u=self.activate(u)
                if trace: records.append((f'SA{layer+1}_after',u))
        return (u,records) if trace else u

    def fields(self,x,theta=None,trace=False):
        u=self.input_field(x).to(self.kernel.dtype)*self.power_scale**.5
        return self.propagate_encoded(u,theta,trace)

    def target_field(self,labels):
        # One class region with a uniform known phase, total reference power 0.05 P0.
        target=self.detector[:,labels].T.reshape(-1,self.n,self.n)
        return (target/target.sum((-1,-2),keepdim=True)).sqrt()*.05**.5

def field_loss(z,target): return .5*(z-target).abs().square().sum((-1,-2))

@torch.no_grad()
def evaluate(model,x,y,theta=None,objective='ce'):
    batch=min(64,max(2,3000000//model.m**2))
    allp=[]; losses=[]
    for a,b in zip(x.split(batch),y.split(batch)):
        z=model.fields(a,theta)
        p=z.abs().square().flatten(1)@model.detector
        allp.append(p)
        if objective=='field_mse': losses.append(field_loss(z,model.target_field(b)))
        else:
            total=p.sum(1).clamp_min(1e-12)
            correct=p[torch.arange(len(b)),b].clamp_min(1e-12)
            losses.append(-torch.log(correct/total)-.1*torch.log(total))
    p=torch.cat(allp); pred=p.argmax(1)
    return dict(accuracy=float((pred==y).float().mean()),loss=float(torch.cat(losses).mean()),
        detector_efficiency=float(p.sum(1).mean()/model.power_scale),
        correct_detector_fraction=float(p[torch.arange(len(y)),y].mean()/model.power_scale),
        confusion=confusion_matrix(y.numpy(),pred.numpy(),labels=range(10)).tolist()),p

class Bench:
    """Only detector numbers reach the feedback controller."""
    def __init__(self,model,objective,seed):
        self.model=model; self.objective=objective; self.gen=torch.Generator().manual_seed(seed+3000)
        self.settings=0; self.exposures=0
    @torch.no_grad()
    def measure(self,x,y,theta):
        z=self.model.fields(x,theta)
        if self.objective=='ce':
            p=z.abs().square().flatten(1)@self.model.detector
            read=torch.poisson(p*PHOTONS,generator=self.gen)/PHOTONS
        else:
            # Balanced dark port error field. Read one integrated photodiode per sample.
            target=self.model.target_field(y)
            e=(z-target)/2**.5
            power=e.abs().square().sum((-1,-2))
            read=torch.poisson(power*PHOTONS,generator=self.gen)/PHOTONS
        self.settings+=1; self.exposures+=len(x)
        return read
    def measured_loss(self,x,y,theta):
        r=self.measure(x,y,theta)
        return loss_fn(r,y) if self.objective=='ce' else r.mean()

def train(kind,method,seed,objective='ce'):
    x,y,split,_=data(); m=NonlinearWave(seed=seed,kind=kind)
    theta0=m.theta.detach().clone(); gen=torch.Generator().manual_seed(seed+1000)
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    bench=Bench(m,objective,seed)
    steps=CONFIG['epochs'] if method=='adam' else CONFIG['spsa_steps']
    theta=m.theta.detach().clone(); mom=torch.zeros_like(theta); var=torch.zeros_like(theta)
    history=[]; best=float('inf'); start=time.perf_counter()
    train_ids=torch.tensor(split['train']); trainx=x[train_ids]; trainy=y[train_ids]
    for step in range(steps+1):
        if step and method=='adam':
            for ix in train_ids[torch.randperm(len(train_ids),generator=gen)].split(48):
                opt.zero_grad()
                z=m.fields(x[ix]); p=z.abs().square().flatten(1)@m.detector
                loss=loss_fn(p,y[ix]) if objective=='ce' else field_loss(z,m.target_field(y[ix])).mean()
                loss.backward(); opt.step()
            theta=m.theta.detach().clone()
        elif step:
            ix=torch.randint(len(train_ids),(CONFIG['spsa_batch'],),generator=gen)
            a,b=trainx[ix],trainy[ix]
            c=.06/(1+step/1000)**.101; grad=torch.zeros_like(theta)
            for _ in range(CONFIG['spsa_directions']):
                delta=torch.randint(2,theta.shape,generator=gen)*2-1
                plus=bench.measured_loss(a,b,theta+c*delta)
                minus=bench.measured_loss(a,b,theta-c*delta)
                grad+=(plus-minus)/(2*c)*delta/CONFIG['spsa_directions']
            mom=.9*mom+.1*grad; var=.999*var+.001*grad.square()
            lr=.025/(1+step/2000)**.6
            theta-=lr*(mom/(1-.9**step))/((var/(1-.999**step)).sqrt()+1e-8)
        interval=5 if method=='adam' else 100
        if step%interval==0 or step==steps:
            row=dict(step=step)
            for key in ['train','val']:
                if method=='spsa':
                    r=bench.measure(x[split[key]],y[split[key]],theta)
                    if objective=='ce':
                        row[key]=dict(loss=float(loss_fn(r,y[split[key]])),accuracy=float((r.argmax(1)==y[split[key]]).float().mean()))
                    else: row[key]=dict(loss=float(r.mean()))
                else: row[key]=evaluate(m,x[split[key]],y[split[key]],theta,objective)[0]
            if row['val']['loss']<best:
                best=row['val']['loss']; best_theta=theta.clone(); selected=step
            history.append(row)
            if step==0 or step==steps or step%(20 if method=='adam' else 1000)==0:
                print(kind,method,objective,seed,step,row['val'],flush=True)
    metrics,p=evaluate(m,x[split['test']],y[split['test']],best_theta,objective)
    result=dict(kind=kind,method=method,objective=objective,seed=seed,selected_step=selected,
        test=metrics,history=history,steps=steps,wall_seconds=time.perf_counter()-start,
        input_power_W=CONFIG['input_power_W'],photons_per_unit_input_at_readout=PHOTONS,
        train_settings=2*CONFIG['spsa_directions']*steps if method=='spsa' else None,
        train_exposures=2*CONFIG['spsa_directions']*steps*CONFIG['spsa_batch'] if method=='spsa' else None,
        all_feedback_settings=bench.settings,all_feedback_exposures=bench.exposures)
    dest=OUT/'results'/f'{kind}_{method}_{objective}_seed{seed}'; dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'model.npz',theta=best_theta.numpy(),initial_theta=theta0.numpy(),test_powers=p.numpy())
    save_json(dest/'metrics.json',result)

def checks():
    rng=np.random.default_rng(18); m=NonlinearWave(sub=2,padding=3,dtype=torch.float64)
    z=torch.tensor(rng.normal(size=(2,64,64))+1j*rng.normal(size=(2,64,64)),dtype=torch.complex128)*.01
    z.requires_grad_(True); q=torch.tensor(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
    f=m.activate(z)
    # Real Frechet adjoint, dL=2Re(q^H df), including conjugate coupling.
    beta=CONFIG['input_power_W']/m.dx**2/CONFIG['saturation_intensity_W_m2']
    s=beta*abs(z)**2
    t=m.transmission(CONFIG['input_power_W']*abs(z)**2/m.dx**2); a=t.sqrt()
    da=CONFIG['saturable_loss']*beta/(2*a*(1+s)**2)
    expected=2*(a*q+2*da*z*(q.conj()*z).real)
    loss=2*(q.conj()*f).real.sum(); grad=torch.autograd.grad(loss,z)[0]
    adjerr=float(((grad-expected).norm()/grad.norm()).detach())
    residual=float((m.activate(2*z)-2*m.activate(z)).norm().detach()/(2*m.activate(z)).norm().detach())
    assert adjerr<1e-10 and residual>1e-4
    assert float((f.abs().square().sum()/z.abs().square().sum()).detach())<=1
    target=z.detach()*.3+.002j
    error=(f-target)/np.sqrt(2); bright=(f+target)/np.sqrt(2)
    l=field_loss(f,target)
    mse_error=float((l-error.abs().square().sum((-1,-2))).abs().max().detach())
    energy_error=float((error.abs().square().sum((-1,-2))+bright.abs().square().sum((-1,-2))-f.abs().square().sum((-1,-2))-target.abs().square().sum((-1,-2))).abs().max().detach())
    assert mse_error<1e-12 and energy_error<1e-12
    # Same continuous, uniform irradiance must give the same SA response across grids.
    gains=[]
    for sub in [1,2,4,8]:
        w=NonlinearWave(sub=sub)
        u=torch.ones(1,w.n,w.n,dtype=torch.complex64)/w.n
        gains.append(float(w.activate(u).abs().square().sum()))
    assert max(gains)-min(gains)<1e-6
    x,y,split,_=data(); xd=x[:3].double(); yd=y[:3]
    d=torch.tensor(rng.normal(size=m.theta.shape)); d/=d.norm(); eps=1e-5
    loss=loss_fn(m(xd),yd); gradient=torch.autograd.grad(loss,m.theta)[0]
    fd=(loss_fn(m(xd,m.theta+eps*d),yd)-loss_fn(m(xd,m.theta-eps*d),yd))/(2*eps)
    true=(gradient*d).sum(); fderr=float((abs(fd-true)/abs(true)).detach())
    assert fderr<1e-5
    with torch.no_grad():
        encoded=m.input_field(xd).to(torch.complex128)
        base=m.propagate_encoded(encoded)
        phased=m.propagate_encoded(encoded*np.exp(.7j))
        phase_covariance=float((phased-np.exp(.7j)*base).norm()/base.norm())
    assert phase_covariance<1e-10
    save_json(OUT/'results/checks.json',dict(sa_adjoint_relative_error=adjerr,homogeneity_violation=residual,
        interferometric_mse_error=mse_error,beamsplitter_energy_error=energy_error,
        refinement_uniform_transmissions=gains,network_gradient_relative_error=fderr,
        global_phase_covariance_relative_error=phase_covariance,status='PASS'))

def diagnose():
    x,y,split,_=data(); xt,yt=x[split['test']],y[split['test']]
    all_ref=[]
    for file in sorted((OUT/'results').glob('*/model.npz')):
        run=json.loads((file.parent/'metrics.json').read_text(encoding='utf-8'))
        theta=torch.tensor(np.load(file)['theta'])
        cases=[(4,3)]
        if run['seed']==0: cases+=[(8,3),(4,4)]
        for sub,pad in cases:
            m=NonlinearWave(sub=sub,padding=pad,kind=run['kind']); m.theta.data.copy_(theta)
            met,p=evaluate(m,xt,yt,objective=run['objective'])
            np.save(file.parent/f'power_sub{sub}_pad{pad}.npy',p.numpy())
            all_ref.append(dict(run=file.parent.name,subpixels=sub,padding=pad,**met))
        print('refined',file.parent.name,flush=True)
    save_json(OUT/'results/refinement.json',all_ref)
    # Fixed-parameter diagnostic, including absorber removal and input power sensitivity.
    chosen=OUT/'results/sa_adam_ce_seed0/model.npz'; theta=torch.tensor(np.load(chosen)['theta'])
    response=[]
    for kind in ['linear','fixed_loss','sa']:
        for scale in [.25,.5,1.,2.,4.]:
            m=NonlinearWave(sub=4,padding=3,kind=kind,power_scale=scale);m.theta.data.copy_(theta)
            met,p=evaluate(m,xt,yt)
            response.append(dict(kind=kind,input_power_scale=scale,**met))
    save_json(OUT/'results/frozen_device_response.json',response)
    m=NonlinearWave(sub=4,padding=3);m.theta.data.copy_(theta)
    with torch.no_grad():
        chosen_ids=[next(i for i in split['test'] if int(y[i])==c) for c in range(10)]
        z,trace=m.fields(x[chosen_ids],trace=True)
        stages={name:u.abs().square().numpy() for name,u in trace}
        stats=[]
        for name,u in trace:
            I=CONFIG['input_power_W']*u.abs().square()/m.dx**2
            stats.append(dict(stage=name,mean_power_W=float(I.sum((-1,-2)).mean()*m.dx**2),
                max_intensity_W_m2=float(I.max()),median_intensity_W_m2=float(I.median())))
        np.savez_compressed(OUT/'results/optical_path_fields.npz',ids=chosen_ids,labels=y[chosen_ids].numpy(),**stages)
    save_json(OUT/'results/power_budget_examples.json',stats)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',default='all',choices=['all','checks','train','diagnostics']);args=ap.parse_args()
    (OUT/'results').mkdir(parents=True,exist_ok=True)
    save_json(OUT/'config.json',dict(**CONFIG,readout_photons_per_unit_input=PHOTONS))
    if args.stage in ['all','checks']:checks()
    if args.stage in ['all','train']:
        for kind in ['linear','fixed_loss','sa']:
            for seed in CONFIG['seeds']:train(kind,'adam',seed)
        for kind in ['linear','sa']:
            for seed in CONFIG['seeds']:train(kind,'spsa',seed)
        for method in ['adam','spsa']:train('sa',method,0,'field_mse')
    if args.stage in ['all','diagnostics']:diagnose()

if __name__=='__main__':main()
