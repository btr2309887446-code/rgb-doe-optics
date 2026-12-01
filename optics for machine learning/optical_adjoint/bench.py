"""Optical plant. Its public measurement calls return camera counts only."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"readout_optimization"))
from readouts import Optics, DEVICE, PHOTONS, save_json, load_json
import numpy as np

OUT=HERE/"results"
P0=64e-6
HOLO_PHOTONS=PHOTONS*100  # metrology ND=0.01; ordinary ROI ND=0.0001
PITCH=4e-6


def basis(n=64):
    t=(torch.arange(n,device=DEVICE)+.5)/n
    return torch.cos(torch.pi*torch.arange(24,device=DEVICE)[:,None]*t)


def phase_masks(theta,n):
    b=basis()
    phi=b.T@theta@b
    return torch.exp(1j*phi).repeat_interleave(n//64,-2).repeat_interleave(n//64,-1)


class CameraBench:
    def __init__(self,seed=0,sub=2,layers=3,absorbers=True,noise=True,repeats=1,
                 drift=0.,offset=0.,read_noise=0.):
        self._model=Optics("C",0,sub)
        self.layers=layers
        self.absorbers=absorbers
        self.n=self._model.n
        self.noise,self.repeats=noise,repeats
        self.drift,self.offset,self.read_noise=drift,offset,read_noise
        self._rng=torch.Generator(device=DEVICE).manual_seed(seed)
        self.ledger=dict(main=0,reference=0,reverse=0,frames=0)
        self.reference=1/self.n  # uniform plane; unit total reference power
        self.ports=self._model.detector

    def _count(self,means):
        summed=means*self.repeats
        if not self.noise:
            return means
        result=torch.poisson(summed.clamp_min(0),generator=self._rng)
        if self.read_noise:
            result+=self.read_noise*self.repeats**.5*torch.randn(result.shape,device=DEVICE,generator=self._rng)
        return result/self.repeats

    def _hologram(self,field,back=False):
        # One combiner output. Each phase exposure includes its 50:50 splitting loss.
        if back and self.offset:
            field=(1-self.offset)*field+self.offset*F.pad(field[...,:-1],(1,0))
        ref=self.reference
        shifts=torch.arange(4,device=DEVICE)[:,None,None,None]*(torch.pi/2)
        if self.drift:
            shifts=shifts+self.drift*torch.randn((4,len(field),1,1),device=DEVICE,generator=self._rng)
        wave=ref*torch.exp(1j*shifts)
        return self._count(.5*HOLO_PHOTONS*(field[None]+wave).abs().square())

    def _forward(self,x,masks,record):
        m=self._model
        u=m.input_field(x)
        post,sensors=[],[]
        for i in range(self.layers):
            a=u*masks[i]
            if record:
                post.append(self._hologram(a))
            u=m.propagate(a)
            if record:
                sensors.append(self._hologram(u))
            if self.absorbers and i+1<self.layers:
                u=m.activate(u)
        return u.abs().square().flatten(1)@self.ports,post,sensors

    def direct(self,x,masks,average=1):
        p,_,_=self._forward(x,masks,False)
        self.ledger["main"]+=len(x)*average*self.repeats
        self.ledger["frames"]+=len(x)*average*self.repeats
        return self._count(p*PHOTONS*average)/average

    def ordinary_repeats(self,x,masks,shots):
        powers,_,_=self._forward(x,masks,False)
        frames=len(x)*shots*self.repeats
        self.ledger["main"]+=frames
        self.ledger["frames"]+=frames
        return self._count((powers*PHOTONS).expand(shots,-1,-1))

    def forward_frames(self,x,masks):
        p,post,sensors=self._forward(x,masks,True)
        h=len(x)*8*self.layers*self.repeats
        self.ledger["main"]+=h+len(x)*self.repeats
        self.ledger["frames"]+=h+len(x)*self.repeats
        self.ledger["reference"]+=h
        return post,sensors,self._count(PHOTONS*p)

    def reverse_frames(self,command):
        # Physically the reciprocal segment, with the same (symmetric) ASM kernel.
        # No conjugate-transpose kernel or digital adjoint is supplied to the controller.
        frames=len(command)*4*self.repeats
        self.ledger["frames"]+=frames
        self.ledger["reverse"]+=frames
        self.ledger["reference"]+=frames
        return self._hologram(self._model.propagate(command),back=True)


def calibrate_film(noise=True):
    from scipy.optimize import least_squares
    rng=np.random.default_rng(5187)
    intensities=np.geomspace(10.,8e4,80)
    actual=.60-.15/(1+intensities/2000)
    # Photometry of a fixed illuminated patch; incident flux scales with irradiance.
    incident=2e5*intensities/2000
    trans=(rng.poisson(incident*actual*32)/np.maximum(rng.poisson(incident*32),1)
           if noise else actual)
    def residual(p):
        return (p[0]-p[1]/(1+intensities/p[2])-trans)*np.sqrt(incident)
    fit=least_squares(residual,[.58,.13,1600],bounds=([.3,0,100],[1,.3,20000])).x
    return fit.tolist()


