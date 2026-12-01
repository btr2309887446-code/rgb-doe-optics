"""Matched-grid scalar propagation. Fresnel kernel is exactly separable on the same mesh."""
from model import *
import torch
DEV='cuda' if torch.cuda.is_available() else 'cpu'
def setup(sub,width):
    dx=P/sub; n=round(width*1e-3/dx); x=grid(n,dx); X,Y=basis(x)
    ix=np.flatnonzero(abs(x)<(N*PX+dx)/2); cut=slice(ix[0],ix[-1]+1)
    return x,dx,X,Y,norms(X,Y,dx),cut,weights(x[cut],dx)
def fresnel(path,nm,sub,width):
    x,dx,X,Y,pin,cut,W=setup(sub,width); wl=nm*1e-9; f=np.fft.fftfreq(len(x),dx)
    u=np.vstack([X,Y]); stop=abs(x)<.0032
    for a,b,z in path:
        lens=stop*np.exp(-1j*np.pi*(a+b*nm/560.5)/wl*x*x)
        u=np.fft.ifft(np.fft.fft(u*lens)*np.exp(-1j*np.pi*wl*z*f*f))
    u=u[:,cut];return images(u[:8],u[8:],W,pin)
def delta_k(q,wl):
    return (-2*np.pi/wl)*q/(1+torch.sqrt(1-q))
@torch.inference_mode()
def angular(path,nm,indices,sub,width):
    x,dx,X,Y,pin,cut,W=setup(sub,width); n=len(x); wl=nm*1e-9
    f=torch.fft.fftfreq(n,dx,device=DEV,dtype=torch.float64); x2=torch.as_tensor(x*x,device=DEV)
    if 2*(wl/(2*dx))**2>=1:raise ValueError('grid contains evanescent modes')
    dk=torch.empty((n,n),device=DEV,dtype=torch.float32)
    for j in range(0,n,192):dk[j:j+192]=delta_k((f[j:j+192,None]**2+f**2)*wl**2,wl)
    lenses=[(torch.exp((-1j*np.pi*(a+b*nm/560.5)/wl)*x2)*(x2<.0032**2)).to(torch.complex64) for a,b,_ in path]
    X=torch.as_tensor(X,device=DEV,dtype=torch.complex64); Y=torch.as_tensor(Y,device=DEV,dtype=torch.complex64)
    # Reuse kernels across inputs when VRAM allows. Larger grids synthesize them in strips.
    mem=torch.cuda.mem_get_info()[0] if DEV=='cuda' else 0
    cache=len(indices)>1 and n*n*8*(len(path)+5)<mem*.85
    def phasor(d,z):
        t=d*z; return torch.polar(torch.ones_like(t),t)
    kernels=[phasor(dk,z) for _,_,z in path] if cache else []
    out=[]
    for i in indices:
        u=torch.zeros((n,n),device=DEV,dtype=torch.complex64)
        for k,l,c in TERMS[i]:u.addcmul_(Y[l,:,None],X[k,None,:],value=c)
        for j,(_,_,z) in enumerate(path):
            u.mul_(lenses[j]).mul_(lenses[j][:,None]); s=torch.fft.fft2(u); del u
            if cache:s.mul_(kernels[j])
            else:
                for h in range(0,n,192):s[h:h+192].mul_(phasor(dk[h:h+192],z))
            u=torch.fft.ifft2(s);del s
        v=u[cut,cut].abs().square().cpu().numpy(); del u
        out.append(W@v@W.T/pin[i])
    return np.array(out)
