"""Frozen inputs, pixel-integrated Fourier reference and finite-camera scores (SI)."""
from pathlib import Path
import json, hashlib, os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'output'/'宽带计算汇报_20261201'
if not (OLD/'数据'/'处方.json').is_file():
    OLD=ROOT/'baseline'
OUT=ROOT/'run'; OUT.mkdir(exist_ok=True)
L=.0032; P=L/1024; PX=5e-6; K=560.5e-9*.020; N=128
Z=(np.arange(N)+.5-N/2)*PX
NAMES=['slits','bars160','bars80','asym','dual','rot30']
TERMS=[[(0,0,1)],[(1,0,1)],[(2,0,1)],[(3,1,1),(4,2,.62)],[(1,0,2/3),(2,0,1/3)],[(5,0,.5),(6,3,.25),(7,4,.25)]]
WAVES={'narrow':np.linspace(488,633,65),'visible':np.unique(np.r_[np.arange(380.,781.,5),560.5])}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(name,obj):
    dest=OUT/name; dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(dest)
def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def grid(n,dx):return (np.arange(n)+.5-n/2)*dx
def basis(x):
    cell=(np.floor((x+L/2)/P)+.5)*P-L/2
    g=(abs(x)<L/2)*np.exp(-(x/.001)**2); r=g*np.exp(2j*np.pi*5*cell/L)
    t=2*np.pi*cell/.00016; h=t*np.cos(np.pi/6); v=t*np.sin(np.pi/6)
    X=np.array([abs(abs(cell)-.00034)<.000065,.5+.5*np.cos(t),.5+.5*np.cos(2*t),np.exp(-((cell+.00031)/.00018)**2),np.exp(-((cell-.00026)/.00012)**2),np.ones_like(x),np.exp(1j*h),np.exp(-1j*h)])*r
    Y=np.array([np.ones_like(x),np.exp(-((cell-.00018)/.00012)**2),np.exp(-((cell+.00025)/.00022)**2),np.exp(1j*v),np.exp(-1j*v)])*g
    return X,Y
def norms(X,Y,dx):
    gx=X.conj()@X.T*dx; gy=Y.conj()@Y.T*dx
    return np.array([sum(c*d*gx[i,k]*gy[j,l] for i,j,c in ts for k,l,d in ts).real for ts in TERMS])
def weights(x,dx):
    return np.maximum(0,np.minimum((Z+PX/2)[:,None],x+dx/2)-np.maximum((Z-PX/2)[:,None],x-dx/2))
def images(X,Y,W,pin):
    return np.array([W@abs(sum(c*Y[j,:,None]*X[i,None,:] for i,j,c in ts))**2@W.T/p for ts,p in zip(TERMS,pin)])
def reference(sub):
    dx=P/sub; x=grid(1024*sub,dx); X,Y=basis(x); pin=norms(X,Y,dx)
    dz=PX/sub; z=grid(N*sub,dz); parts=[]
    for zz in np.array_split(z,max(1,len(z)//64)):
        parts.append(np.vstack([X,Y])@np.exp(-2j*np.pi*x[:,None]*zz/K)*(dx/np.sqrt(K)))
    uv=np.hstack(parts);return images(uv[:8],uv[8:],weights(z,dz),pin)
def centers(i):
    carrier=K*5/L; f=K/.00016
    if i==5:return [(carrier+f*np.cos(np.pi/6),f*np.sin(np.pi/6))]
    return [(carrier+j*f,0.) for j in ([1,2] if i==4 else [1] if i==1 else [2] if i==2 else [0])]
def masks(i):
    # Predeclared +/- 30 um disks isolate orders 70 um apart; global maximum for non-gratings.
    return [((Z[None,:]-x)**2+(Z[:,None]-y)**2<=(30e-6)**2) if i not in (0,3) else np.ones((N,N),bool) for x,y in centers(i)]
def peaks(a,m):
    mx=a[m].max();return np.argwhere(m & (a>=mx*(1-2e-6)))
def offsets(a,b,i):return [float(cdist(peaks(a,m),peaks(b,m)).min()*5) for m in masks(i)]
def rel(a,b):return float(np.linalg.norm(b-a)/np.linalg.norm(a))
def score(a,b,i):
    assert np.isfinite(b).all() and b.min()>=0 and 0<b.sum()<1.002
    ds=offsets(a,b,i); m=masks(i); r=lambda x:float(x[m[0]].sum()/x[m[1]].sum())
    e=rel(a,b);return dict(l2=e,peak_um=max(ds),peak1_um=ds[0],peak2_um=ds[1] if i==4 else '',eff=float(b.sum()),shape_l1=float(abs(b/b.sum()-a/a.sum()).sum()),dual_ratio=r(b) if i==4 else '',dual_ref=r(a) if i==4 else '',grid_pass=e<=.1 and max(ds)<=5)
