from model import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
def pilot_plot():
    r=np.load(OUT/'reference.npy')[2]; saved=np.load(OUT/'pilot_4_8.0.npz');f=saved['fresnel'];a=saved['angular']
    fig,axes=plt.subplots(2,3,figsize=(12,6.7),layout='constrained');vmax=max(x.max() for x in (r,f,a));ext=[-320,320,-320,320]
    for ax,img,title in zip(axes[0],(r,f,a),('Digital reference','Fresnel','Angular spectrum')):
        im=ax.imshow(img,origin='lower',extent=ext,cmap='magma',vmin=0,vmax=vmax);ax.set(xlabel='X (um)',ylabel='Y (um)',title=title,xlim=(-180,210),ylim=(-48,48),aspect=2.1)
    fig.colorbar(im,ax=list(axes[0]),label='Pixel power / input power',shrink=.8)
    x=Z*1e6;profs=[img.sum(0) for img in (r,f,a)]
    for title,v in zip(('Reference','Fresnel','Angular'),profs):axes[1,0].plot(x,v,label=title)
    axes[1,0].set(xlim=(-180,210),xlabel='X (um)',ylabel='Column power / input power',title='Column sums');axes[1,0].legend(fontsize=8)
    for title,v in zip(('Fresnel','Angular'),profs[1:]):axes[1,1].plot(x,v-profs[0],label=title)
    axes[1,1].axhline(0,color='.5',lw=.7);axes[1,1].set(xlim=(-180,210),xlabel='X (um)',ylabel='Signed power difference',title='Residual from digital reference');axes[1,1].legend(fontsize=8)
    j=(x>110)&(x<200);y=(x>-20)&(x<20);diff=(a-r)[np.ix_(y,j)];v=abs(diff).max()
    im=axes[1,2].imshow(diff,origin='lower',extent=(x[j][0]-2.5,x[j][-1]+2.5,x[y][0]-2.5,x[y][-1]+2.5),vmin=-v,vmax=v,cmap='coolwarm');axes[1,2].set(xlabel='X (um)',ylabel='Y (um)',title='Angular residual at +1 order');fig.colorbar(im,ax=axes[1,2],shrink=.7)
    fig.suptitle('Visible archived design / 560.5 nm / 80 um grating / same 0.78125 um grid');fig.savefig(OUT/'pilot.png',dpi=180);plt.close(fig)
def spectra_plot(groups):
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained',sharex='col',sharey='row')
    for col,b in enumerate(('narrow','visible')):
        for row,method in enumerate(('fresnel','asm')):
            ax=axes[row,col];data=groups[b,'archive',method]
            for name in NAMES:
                rr=sorted((r for r in data if r['input']==name),key=lambda r:r['nm'])
                ax.plot([r['nm'] for r in rr],[100*r['l2'] for r in rr],label=name,lw=1.5)
            ax.axhline(10,color='black',ls='--',lw=.8);ax.set(title=f'{b} / {method}',xlabel='Wavelength (nm)',ylabel='Relative power error (%)');ax.grid(alpha=.2)
    axes[0,0].legend(ncol=2,fontsize=8);fig.savefig(OUT/'wavelengths.png',dpi=170);plt.close(fig)
if __name__=='__main__':pilot_plot()
