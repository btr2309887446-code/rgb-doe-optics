"""Frozen experiment parameters; all distances are in SI except the indicated units."""
from pathlib import Path
import sys, hashlib, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import model as m
import numpy as np
BASE=m.read('prescriptions.json'); REF=np.load(m.OUT/'reference.npy')
BAND={'N1':'narrow','N0':'narrow','N2':'narrow','V1':'visible','V2':'visible'}
CENTER={'narrow':560.5,'visible':580.}
TRAIN={'narrow':[488.,524.25,560.5,596.75,633.], 'visible':[380.,480.,580.,680.,780.]}
# (period in microns, azimuth in degrees); positive orders are both scored.
BLIND=[[(141.3,17.),(87.7,-41.)],[(119.1,68.),(73.9,13.)]]
PROTOCOL=dict(train_nm=TRAIN,train_inputs=m.NAMES[:4],regression=m.NAMES,blind=BLIND,
              design='3 relay translations times 3 power offsets (first lens for narrow; second relay exit lens for visible); matched 9 trials per arm',
              shift_fractions=[-.8,0,.8],power_offsets_m_inv=[-.012,0,.012],
              surface='unwrapped fused silica relief, sampled 3.125 um, fixed 16 nm height steps, conditional; fixed axial prediction h',
              production=[4,8.],fine=[5,8.],wide=[4,9.6],critical_l2=[.09,.11],
              verdict='abs pixel L2 <=0.10 AND peak <=5um; both refinements <=1% and no peak-pixel change or verdict flip',
              objective='minimum maximum whole-image relative L2 over 5 wavelengths x 4 inputs, peak violations ranked first')
def recipe(tag,s=0.,d=0.):
    b=BAND[tag]; p=np.array(BASE[b]['archive']['physical']); orig=p.copy()
    j=np.flatnonzero((p[:-1,1]==0)&(p[1:,1]==0))[-1]
    move=s*min(p[j-1,2],p[j+1,2]); p[j-1,2]+=move; p[j+1,2]-=move
    p[0 if b=='narrow' else j+1,0]+=d
    assert np.min(p[:,2])>0 and abs(p[:,2].sum()-orig[:,2].sum())<1e-14
    h=0.
    if tag in ('N1','N2','V2'):
        y,v=1.,0.
        for a,k,z in orig:
            v-=(a+k*CENTER[b]/560.5)*y; h+=z*v**4/8; y+=z*v
    return dict(tag=tag,shift=s,power_offset=d,path=p.tolist(),h=h,center=CENTER[b],
                surface='ideal' if tag=='N1' else 'silica' if h else 'none')
def index(nm):
    t=(nm*.001)**2
    return np.sqrt(1+sum(B*t/(t-C*C) for B,C in zip([.6961663,.4079426,.8974794],[.0684043,.1162414,9.896161])))
def blind_basis(x,i):
    cell=(np.floor((x+m.L/2)/m.P)+.5)*m.P-m.L/2
    g=(abs(x)<m.L/2)*np.exp(-(x/.001)**2); r=g*np.exp(2j*np.pi*5*cell/m.L)
    X=[r];Y=[g];terms=[(0,0,.5)]
    for (period,ang),amp in zip(BLIND[i],[.30,.20]):
        k=2*np.pi/(period*1e-6); th=np.deg2rad(ang)
        for sign in (1,-1):
            X.append(r*np.exp(1j*sign*k*np.cos(th)*cell));Y.append(g*np.exp(1j*sign*k*np.sin(th)*cell));terms.append((len(X)-1,len(Y)-1,amp/2))
    return np.array(X),np.array(Y),terms
def norm(X,Y,t,dx):
    a=X.conj()@X.T*dx;b=Y.conj()@Y.T*dx
    return sum(c*d*a[i,k]*b[j,l] for i,j,c in t for k,l,d in t).real
def blind_ref(i,sub):
    dx=m.P/sub;x=m.grid(1024*sub,dx);X,Y,t=blind_basis(x,i); pin=norm(X,Y,t,dx)
    dz=m.PX/sub;z=m.grid(128*sub,dz);xy=np.vstack([X,Y]); W=m.weights(z,dz)
    freq=np.hstack([xy@np.exp(-2j*np.pi*x[:,None]*v/m.K)*(dx/np.sqrt(m.K)) for v in np.array_split(z,len(z)//64)])
    A,B=np.split(freq,2); return W@abs(sum(c*B[j,:,None]*A[k,None,:] for k,j,c in t))**2@W.T/pin
def masks(i):
    if i<6:return m.masks(i)
    out=[]
    for period,angle in BLIND[i-6]:
        ds=m.K/(period*1e-6);a=np.deg2rad(angle);cx=m.K*5/m.L+ds*np.cos(a);cy=ds*np.sin(a)
        out.append((m.Z[None,:]-cx)**2+(m.Z[:,None]-cy)**2<=(30e-6)**2)
    return out
def offsets(a,b,i):return [float(m.cdist(m.peaks(a,v),m.peaks(b,v)).min()*5) for v in masks(i)]
def score(a,b,i):
    if i<6:return m.score(a,b,i)
    assert np.isfinite(b).all() and b.min()>=0 and 0<b.sum()<1.002
    v=offsets(a,b,i);e=m.rel(a,b); u,w=masks(i);ratio=lambda im:float(im[u].sum()/im[w].sum())
    return dict(l2=e,peak_um=max(v),peak1_um=v[0],peak2_um=v[1],eff=float(b.sum()),shape_l1=float(abs(b/b.sum()-a/a.sum()).sum()),dual_ratio=ratio(b),dual_ref=ratio(a),grid_pass=e<=.1 and max(v)<=5)
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
