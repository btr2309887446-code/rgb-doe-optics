"""Scientific figure generated exclusively from the archived camera and reference arrays."""
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
fig,axes=plt.subplots(1,3,figsize=(10.8,3.6),layout='constrained'); ref=refs[2]; sim=archived(780)[2]; x=b.m.Z*1e6;cx=b.m.K*5/b.m.L*1e6; keepx=np.abs(x-cx)<32;keepy=np.abs(x)<32; ext=[x[keepx][0]-2.5,x[keepx][-1]+2.5,x[keepy][0]-2.5,x[keepy][-1]+2.5];a=100*ref[np.ix_(keepy,keepx)];s=100*sim[np.ix_(keepy,keepx)];v=max(a.max(),s.max());
for ax,im,title in zip(axes[:2],[a,s],['Digital reference','Frozen optics, 780 nm']):
    mesh=ax.imshow(im,origin='lower',extent=ext,interpolation='nearest',cmap='magma',vmin=0,vmax=v);ax.set_title(title)
fig.colorbar(mesh,ax=axes[:2],label='Incident power per pixel (%)',shrink=.8);lim=abs(s-a).max();mesh=axes[2].imshow(s-a,origin='lower',extent=ext,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest');axes[2].set_title('Camera minus reference');fig.colorbar(mesh,ax=axes[2],label='Difference (percentage points)',shrink=.8)
for ax in axes:ax.set_xlabel('Camera x (μm)')
axes[0].set_ylabel('Camera y (μm)');fig.suptitle('Central order of the 80 μm grating • 5 μm pixels');fig.savefig(D/'red_residual.png',dpi=160)
