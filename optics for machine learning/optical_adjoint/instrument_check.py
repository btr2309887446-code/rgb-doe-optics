"""Orientation, signed phase, gain, reciprocity and independent directional controls."""
import numpy as np
import torch
from bench import CameraBench, DEVICE, OUT, save_json, phase_masks, calibrate_film
from controller import recover, gradient, loss_from_counts
from calibration import initial
from readouts import data


@torch.no_grad()
def run():
    cam=CameraBench(12,noise=False)
    t=torch.arange(64,device=DEVICE)
    u=torch.exp(-((t[:,None]-17)**2+(t[None,:]-38)**2)/20)*torch.exp(1j*(.31*t[:,None]-.13*t[None,:]))
    u=(u/u.norm())[None]
    def hologram(field):
        return recover(cam._hologram(field),cam.reference)
    h=hologram(u)
    amplitude_error=float((h-u).norm()/u.norm())
    assert amplitude_error<1e-5
    mirror_error=float((h-u.flip(-1)).norm()/u.norm())
    assert mirror_error>1
    q=u.roll((9,-6),(-2,-1))*torch.exp(torch.tensor(.71j,device=DEVICE))
    # A known launch pattern in each direction. Compare the bilinear overlap.
    def segment(cmd):
        return recover(cam.reverse_frames(cmd),cam.reference)
    fwd,back=segment(u),segment(q.conj()).conj()
    lhs=(q.conj()*fwd).sum()
    rhs=(back.conj()*u).sum()
    reciprocity=float((lhs-rhs).abs()/lhs.abs())
    assert reciprocity<1e-4
    gain=3.7
    amp=float((gain*segment(q.conj())-segment(gain*q.conj())).norm()/gain)
    assert amp<1e-5
    signed=float((hologram(1j*u)-1j*h).norm())
    assert signed<1e-5
    x,y,split,_=data()
    ids=split["train"][100:180]
    th=initial(12)
    masks=phase_masks(th,64)
    film=calibrate_film()
    checks={}
    for name,kw in [("paired",{}),("shuffled",{}),("drift",dict(drift=.15)),
                    ("shift",dict(offset=.25)),("read",dict(read_noise=5.))]:
        noisy=CameraBench(104,**kw)
        expected=CameraBench(104,noise=False)
        verify=CameraBench(333)
        cosines=[]
        drops=[]
        for k in np.array_split(ids,10):
            xx,yy=x[k].to(DEVICE),y[k].to(DEVICE)
            g,_=gradient(noisy,xx,yy,th,film,name=="shuffled")
            g0,_=gradient(expected,xx,yy,th,calibrate_film(False))
            cosines.append(float(torch.nn.functional.cosine_similarity(g.flatten(),g0.flatten(),dim=0)))
            before=loss_from_counts(verify.direct(xx,masks,average=2048),yy).mean()
            after=loss_from_counts(verify.direct(xx,phase_masks(th-.08*g/g.norm(),64),average=2048),yy).mean()
            drops.append(float(before-after))
        checks[name]=dict(cosine=cosines,loss_decrease=drops,lower_fraction=float(np.mean(np.array(drops)>0)),
                          measurement_ledger=noisy.ledger,verification_ledger=verify.ledger)
    save_json(OUT/"instrument.json",dict(field_relative_error=amplitude_error,
              mirror_error=mirror_error,quarter_turn_error=signed,reciprocity_relative_error=reciprocity,
              injection_scale_error=amp,batches=checks))


if __name__=="__main__":
    run()

