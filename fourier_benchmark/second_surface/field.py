from protocol import *
from propagate import setup, torch, DEV, delta_k
import time

@torch.inference_mode()
def images(r,nm,ids,sub,width,plane=None,h2=0.,foot=False):
    x,dx,X,Y,pin,cut,W=setup(sub,width); n=len(x); wl=nm*1e-9
    u2=torch.as_tensor(x*x,device=DEV); stop=u2<.0032**2
    f=torch.fft.fftfreq(n,dx,dtype=torch.float64,device=DEV); assert 2*(wl/(2*dx))**2<1
    dk=torch.empty((n,n),dtype=torch.float32,device=DEV)
    for j in range(0,n,192):dk[j:j+192]=delta_k(wl**2*(f[j:j+192,None]**2+f**2),wl)
    path=np.array(r['path']);lenses=[(stop*torch.exp(-1j*np.pi*(a+b*nm/560.5)/wl*u2)).to(torch.complex64) for a,b,z in path]
    cache=DEV=='cuda' and n*n*8*(len(path)+7)<torch.cuda.mem_get_info()[0]*.85
    def kernel(d,z):
        t=d*z;return torch.polar(torch.ones_like(t),t)
    kernels=[kernel(dk,z) for a,b,z in path] if cache else []
    extra=None
    if r['h']:
        extra=torch.empty((n,n),dtype=torch.complex64,device=DEV)
        sampled=torch.as_tensor(((np.floor((x+m.L/2)/m.P)+.5)*m.P-m.L/2)**2,device=DEV)
        axis=sampled if r['surface']=='silica' else u2
        for j in range(0,n,192):
            opd=r['h']*(axis[j:j+192,None]+axis)**2
            if r['surface']=='silica':opd=torch.round(opd/(index(r['center'])-1)/16e-9)*16e-9*(index(nm)-1)
            extra[j:j+192]=torch.exp((2j*np.pi/wl)*opd)
    mask2=None
    if h2:
        assert plane is not None and 1<=plane<len(path)
        mask2=torch.empty_like(extra)
        for j in range(0,n,192):
            rr=sampled[j:j+192,None]+sampled
            height=torch.round(h2*rr.square()/((index(r['center'])-1)*16e-9))*16e-9
            mask2[j:j+192]=torch.exp((2j*np.pi/wl)*(index(nm)-1)*height)
    power=[]; trace=[]
    for i in ids:
        if i<6:bx,by,t,p=X,Y,m.TERMS[i],pin[i]
        else:
            bx,by,t=blind_basis(x,i-6);p=norm(bx,by,t,dx)
        bx=torch.as_tensor(bx,device=DEV,dtype=torch.complex64);by=torch.as_tensor(by,device=DEV,dtype=torch.complex64)
        u=torch.zeros((n,n),device=DEV,dtype=torch.complex64)
        for k,l,c in t:u.addcmul_(by[l,:,None],bx[k,None,:],value=c)
        if extra is not None:u.mul_(extra)
        flux=[]
        for j,(_,_,z) in enumerate(path):
            u.mul_(lenses[j]).mul_(lenses[j][:,None]);
            if foot:
                intensity=u.abs().square();px=intensity.sum(0,dtype=torch.float64);py=intensity.sum(1,dtype=torch.float64);total=px.sum();flux.append([float(torch.sqrt(((px+py)*u2).sum()/total))*1e3,float(total)*dx*dx/p]);del intensity,px,py
            if mask2 is not None and j==plane:u.mul_(mask2)
            s=torch.fft.fft2(u);del u
            if cache:s.mul_(kernels[j])
            else:
                for k in range(0,n,192):s[k:k+192].mul_(kernel(dk[k:k+192],z))
            u=torch.fft.ifft2(s);del s
        power.append(W@u[cut,cut].abs().square().cpu().numpy()@W.T/p);trace.append(flux);del u
    return np.array(power),np.array(trace)

