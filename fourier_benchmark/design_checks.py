"""Verify archived fits, physical/effective matrices and continuous scale bounds."""
from model import *
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(OLD/'复现'))
import prescription as design
def check():
    rows=[]
    for b,ds in read('prescriptions.json').items():
        lo,hi,n=design.BANDS[b]; old=np.asarray(ds['archive']['effective']);wl=np.linspace(lo,hi,10001)
        for name,g in ds.items():
            p=np.array(g['effective']);path=np.array(g['physical']);m=np.array(design.matrix(path,wl));eff=np.array(design.matrix(p,wl));dif=float(abs(m-eff).max())
            scale=abs(wl*1e-9*m[1]/K-1);upper=g['scale_max'];lower=g['scale_lower']
            assert dif<1e-8 and scale.max()<=upper+1e-8 and upper+1e-10>=lower and abs(p[:,:2]).max()<=96.000001
            if name!='archive':
                fit,cost=design.fit(old,lo,hi,len(p),name=='relay');delta=float(abs(fit-p).max());assert delta<1e-8
            else:delta=None
            rows.append(dict(band=b,design=name,layers=len(p),relay_lenses=len(path)-len(p),parameters=3*len(p)-1,physical_length_mm=float(path[:,2].sum()*1000),min_gap_mm=float(path[:,2].min()*1000),scale_lower=lower,scale_max=upper,worst_scale_nm=g['scale_worst_nm'],grid_scale_max=float(scale.max()),physical_matrix_diff=dif,max_abs_A=float(abs(m[0]).max()),refit_max_param_delta=delta))
    dump('design_checks.json',rows)
if __name__=='__main__':check()
