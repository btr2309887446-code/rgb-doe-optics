"""Matched-model ablations. All powers are fractions of incident power. Lengths in SI."""
import sys, json, csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from propagate import setup, delta_k, torch, DEV
from model import OUT, K, P, Z, L, NAMES, TERMS, read, rel, score, np

REF=np.load(OUT/'reference.npy'); CASES=read('prescriptions.json')

def quartic_opd(path, nm):
    # Paraxial axial ray starting at x0=1 unit, slope 0. Only the fourth-order OPD coefficient is used.
    height, slope, coeff = 1.,0.,0.
    for a,b,z in path:
        slope -= (a+b*nm/560.5)*height
        coeff += z*slope**4/8
        height += z*slope
    return coeff

@torch.inference_mode()
def transfer(path,nm,indices,sub,width,mode='exact',opd=0.,halfstop=.0032):
    x,dx,X,Y,pin,cut,W=setup(sub,width); n=len(x); wl=nm*1e-9; k=2*np.pi/wl
    xx=torch.as_tensor(x,device=DEV);x2=xx**2; stop=xx.abs()<halfstop
    f=torch.fft.fftfreq(n,dx,dtype=torch.float64,device=DEV); dk=torch.empty((n,n),dtype=torch.float32,device=DEV)
    for j in range(0,n,192):
        q=wl**2*(f[j:j+192,None]**2+f**2)
        dk[j:j+192]=delta_k(q,wl) if mode=='exact' else -k*(q/2+q*q/8)
    X=torch.as_tensor(X,device=DEV,dtype=torch.complex64);Y=torch.as_tensor(Y,device=DEV,dtype=torch.complex64)
    for i in indices:
        u=torch.zeros((n,n),device=DEV,dtype=torch.complex64)
        for h,g,c in TERMS[i]:u.addcmul_(Y[g,:,None],X[h,None,:],value=c)
        if opd:
            for h in range(0,n,192):u[h:h+192]*=torch.exp(1j*k*opd*(x2[h:h+192,None]+x2)**2).to(u.dtype)
        remaining=[]
        for a,b,z in path:
            lens=(torch.exp((-1j*np.pi*(a+b*nm/560.5)/wl)*x2)*stop).to(u.dtype)
            u.mul_(lens).mul_(lens[:,None]);remaining.append(float(torch.linalg.vector_norm(u,dtype=torch.complex128))**2*dx**2/pin[i]);s=torch.fft.fft2(u);del u
            for h in range(0,n,192):
                t=dk[h:h+192]*z;s[h:h+192].mul_(torch.polar(torch.ones_like(t),t))
            u=torch.fft.ifft2(s);del s
        cam=W@u[cut,cut].abs().square().cpu().numpy()@W.T/pin[i];del u
        yield i,cam,remaining

def saved(b,w,method,i,sub,width):
    with np.load(OUT/'power'/b/'archive'/f'{w:.8f}_{method}_s{sub}_w{width:g}.npz') as f:return f['power'][i].astype(float)

def details(a,r):
    x0=K*5/L; step=K/.00008; details=[]
    for order in (-1,0,1):
        mask=(Z[None,:]-x0-order*step)**2+Z[:,None]**2<(30e-6)**2
        def moments(im):
            p=im*mask;total=p.sum();cx=(p*Z).sum()/total;cy=(p*Z[:,None]).sum()/total
            rms=np.sqrt((p*((Z-cx)**2+(Z[:,None]-cy)**2)).sum()/total)
            return [float(total),float(cx*1e6),float(rms*1e6)]
        details.append(dict(order=order,reference=moments(r),observed=moments(a),sq_error_share=float(np.sum((a[mask]-r[mask])**2)/np.sum((a-r)**2))))
    return details

def main():
    rows=[];diag={};proc=[]
    for b,waves,center in [('narrow',[488.,560.5,633.],560.5),('visible',[380.,580.,780.],580.)]:
        path=CASES[b]['archive']['physical'];h=quartic_opd(path,center);worst=waves[-1]
        for w in waves:
            configs=[('fixed_quartic','exact',h,.0032,4,8.,list(range(6)))]
            if w==worst:
                configs.extend([('original_trace','exact',0,.0032,4,8.,[2]),('fourth_order_kernel','fourth',0,.0032,4,8.,[2]),('wide_stop','exact',0,.004,4,9.6,[2]),('fixed_quartic_fine','exact',h,.0032,5,8.,[2])]);diag[b]={}
                for m in ['asm','fresnel']:
                    a=saved(b,w,m,2,4,8.);diag[b][m]=details(a,REF[2]);diag[b][m+'_l2']=rel(REF[2],a);diag[b][m+'_eff']=float(a.sum())
            for title,mode,opd,stop,sub,width,indices in configs:
                for i,img,remaining in transfer(path,w,indices,sub,width,mode,opd,stop):
                    base=saved(b,w,'asm',i,sub,width); per=score(REF[i],img,i);orig=score(REF[i],base,i)
                    rows.append(dict(band=b,nm=w,input=NAMES[i],case=title,sub=sub,width_mm=width,opd_m_inverse3=opd,original_l2=orig['l2'],l2=per['l2'],peak_um=per['peak_um'],eff=per['eff'],change_from_exact=rel(base,img),survival=remaining[-1],least_transmitting_stage=int(np.argmax(-np.diff([1.]+remaining)))+1))
                    if title=='original_trace':assert rel(base,img)<1e-5
                    if title in ('wide_stop','original_trace','fourth_order_kernel'):proc.append(dict(band=b,nm=w,case=title,remaining=remaining))
                print(b,w,title,flush=True)
                (HERE/'details.json').write_text(json.dumps(dict(order_statistics=diag,power_trace=proc),indent=2))
                with (HERE/'trials.csv').open('w',newline='') as f:
                    cw=csv.DictWriter(f,fieldnames=rows[0]);cw.writeheader();cw.writerows(rows)
if __name__=='__main__':main()
