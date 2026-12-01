"""SI units, except input wavelength in nm. Fixed-length positive physical paths."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import json,re
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"数据"
R0=560.5; B0=.020; K=R0*1e-9*B0
BANDS={"narrow":(488,633,4),"visible":(380,780,8)}

def archived():
    text=(DATA/"原报告工作说明.md").read_text(encoding="utf-8-sig").replace("−","-")
    rows=re.findall(r'^\| H\d+ \| ([-\d.]+) \| ([-\d.]+) \| ([-\d.]+) \|',text,re.M)
    assert len(rows)==12
    x=np.asarray(rows,float); x[:,2]*=.001
    return {"narrow":x[:4],"visible":x[4:]}

def matrix(p,wl):
    r=np.asarray(wl)/R0
    A,B,C,D=1.,0.,0.,1.
    for a,b,z in p:
        C,D=C-(a+b*r)*A,D-(a+b*r)*B
        A,B=A+z*C,B+z*D
    return A,B,C,D

def physical(p):
    route=[]
    for i,(a,b,z) in enumerate(p):
        route.append((f"H{i+1}",a,b,z if z>0 else -z/2))
        if z<0:
            d=-z
            route.extend([(f"R{i+1}a",1/d,0,2*d),(f"R{i+1}b",1/d,0,d/2)])
    return np.array([q[1:] for q in route])

def extrema(p,lo,hi):
    # Centering the polynomial avoids ill-conditioned differentiation in nm.
    t=Polynomial([0,1]); r=((hi+lo)/2+(hi-lo)/2*t)/R0
    A,B,C,D=[Polynomial([x]) for x in (1,0,0,1)]
    for a,b,z in p:
        C,D=C-(a+b*r)*A,D-(a+b*r)*B
        A,B=A+z*C,B+z*D
    e=r*B/B0-1
    ts=[-1,1]+[float(x.real) for x in e.deriv().roots() if abs(x.imag)<1e-8 and abs(x.real)<1]
    i=np.argmax(np.abs(e(ts if isinstance(ts,np.ndarray) else np.array(ts))))
    return float(abs(e(ts[i]))), float((hi+lo)/2+(hi-lo)/2*ts[i])

def fit(old,lo,hi,n,relay):
    cost=np.ones(n); sign=np.ones(n)
    if relay: cost[-3:-1]=3; sign[-3:-1]=-1
    length=physical(old)[:,2].sum()
    wl=(lo+hi)/2+(hi-lo)/2*np.cos(np.pi*np.arange(41)/40)
    def decode(v):
        raw=np.exp(np.r_[v[2*n:],0])
        distance=.003+(length-.003*n)*raw/raw.sum()
        return np.column_stack((v[:n]*60,v[n:2*n]*60,sign*distance/cost))
    def fun(v):
        A,B,_,_=matrix(decode(v),wl)
        return np.r_[A*75,wl/R0*B/B0-1]
    if n==len(old):
        d=np.abs(old[:,2])*np.where(old[:,2]<0,3,1)
        h=np.log((d[:-1]-.003)/(d[-1]-.003))
        v=np.r_[old[:,0]/60,old[:,1]/60,h]
    else:
        v=np.r_[np.full(n,.35),np.zeros(n),np.zeros(n-1)]
    bounds=(np.r_[np.full(2*n,-1.6),np.full(n-1,-5)],np.r_[np.full(2*n,1.6),np.full(n-1,5)])
    best=None
    for j in range(4):
        start=v.copy()
        if j>=2 and not relay:
            lengths=decode(start)[:,2]; front=lengths[:-1].sum(); back=lengths[-1]
            p2=(front+back-B0)/(front*back); p1=(1-back*p2)/B0
            start[:2*n]=0; start[0]=p1/60; start[n-1]=p2/60
        if j%2: start+=np.random.default_rng(791+n).normal(0,.12,len(v))
        start=np.clip(start,bounds[0]+1e-6,bounds[1]-1e-6)
        res=least_squares(fun,start,jac="cs",bounds=bounds,max_nfev=230,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        if best is None or res.cost<best.cost:best=res
    return decode(best.x),float(best.cost)

def run():
    out={}
    for band,(lo,hi,n) in BANDS.items():
        old=archived()[band]
        group={}
        for name in ["archive","two","bare","relay"]:
            if name=="archive": p,cost=old,None
            else:p,cost=fit(old,lo,hi,2 if name=="two" else n,name=="relay")
            wl=np.linspace(lo,hi,1001)
            assert np.max(np.abs(np.array(matrix(p,wl))-np.array(matrix(physical(p),wl))))<1e-8
            err,peak=extrema(p,lo,hi)
            group[name]=dict(effective=p.tolist(),physical=physical(p).tolist(),
                 length_mm=1000*physical(p)[:,2].sum(),scale_max=err,scale_worst_nm=peak,
                 scale_lower=1/np.cosh(len(p)*np.arccosh((hi+lo)/(hi-lo))),cost=cost,
                 max_A=float(abs(matrix(p,wl)[0]).max()))
            print(band,name,err,peak,flush=True)
        out[band]=group
        (DATA/"处方.json").write_text(json.dumps(out,indent=2),encoding="utf8")
if __name__=="__main__":run()


