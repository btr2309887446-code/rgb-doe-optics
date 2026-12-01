"""Measured-field controller; no propagation, internal simulator fields or autodiff calls."""
import torch
from bench import DEVICE, PHOTONS, HOLO_PHOTONS, P0, phase_masks, basis


def recover(frames,reference):
    return torch.complex(frames[0]-frames[2],frames[1]-frames[3])/(2*HOLO_PHOTONS*reference)


def loss_from_counts(counts,y):
    a,b=counts.chunk(2,-1)
    scores=(a-b)/(a+b+1)
    return (torch.nn.functional.cross_entropy(10*scores,y,reduction="none")
            -.1*torch.log((counts.sum(-1)/PHOTONS).clamp_min(1e-12)))


def output_error(counts,y,z,ports):
    a,b=counts.chunk(2,-1)
    den=a+b+1
    residual=(10*(a-b)/den).softmax(-1)
    residual.scatter_add_(1,y[:,None],-torch.ones_like(y[:,None],dtype=residual.dtype))
    slope=10*torch.cat((residual*(2*b+1)/den.square(),-residual*(2*a+1)/den.square()),1)
    slope=(slope-.1/counts.sum(1,keepdim=True).clamp_min(1))*PHOTONS
    return (slope@ports.T).reshape_as(z)*z


def gradient(bench,x,y,theta,film,shuffle=False):
    masks=phase_masks(theta,bench.n)
    post,sensors,counts=bench.forward_frames(x,masks)
    fields=[recover(frame,bench.reference) for frame in post]
    exits=[recover(frame,bench.reference) for frame in sensors]
    q=output_error(counts,y,exits[-1],bench.ports)
    gradients=[]
    b=basis()
    for i in reversed(range(bench.layers)):
        scale=q.abs().square().sum((-1,-2),keepdim=True).sqrt().clamp_min(1e-12)
        frames=bench.reverse_frames(q.conj()/scale)
        received=recover(frames,bench.reference).conj()*scale
        # Wrong-pair control: swap the returned field and its physical gain together.
        if shuffle:
            received=received.roll(1,0)
        pixel=-2*(received.conj()*fields[i]).imag.mean(0)
        block=bench.n//64
        pixel=pixel.reshape(64,block,64,block).sum((1,3))
        gradients.append(b@pixel@b.T)
        if i:
            q=masks[i].conj()*received
            if bench.absorbers:
                u=exits[i-1]
                factor=P0/(256e-6/bench.n)**2
                asymptote,depth,isat=film
                t=1+factor*u.abs().square()/isat
                amp=(asymptote-depth/t).sqrt()
                twice_derivative=(depth*factor/isat)/(amp*t.square())
                q=amp*q+twice_derivative*u*(u.conj()*q).real
    return torch.stack(gradients[::-1]),loss_from_counts(counts,y).mean()


