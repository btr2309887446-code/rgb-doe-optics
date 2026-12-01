from model import *
import sys, ast, subprocess, platform, time, shutil
sys.dont_write_bytecode=True
sys.path.insert(0,str(OLD/'复现'))
import prescription as design
from propagate import delta_k,torch,DEV,angular,fresnel

def independent():
    vendor=ROOT/'vendor'/'waveprop'; rev='84c3e7dd50c7193e4c069a7581740ecbf33a3167'
    assert subprocess.check_output(['git','-C',vendor,'rev-parse','HEAD'],text=True).strip()==rev
    # Load three unchanged CPU functions from the pinned project without its training dependencies.
    env={'np':np}; hashes={}
    for name,funcs in [('util.py',{'sample_points'}),('rs.py',{'free_space_impulse_response','direct_integration'})]:
        source=vendor/'waveprop'/name; hashes[name]=sha(source); tree=ast.parse(source.read_text(encoding='utf8'))
        tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in funcs];assert len(tree.body)==len(funcs)
        exec(compile(tree,str(source),'exec'),env)
    n=96; pad=384; dx=.5e-6; wl=560.5e-9; z=150e-6; xx=(np.arange(n)-n//2)*dx
    inp=np.exp(-(xx[:,None]**2+xx**2)/(5e-6)**2)*(1+.25j*np.sin(2*np.pi*xx/9e-6)); ix=np.arange(32,65,4)
    direct=env['direct_integration'](inp,wl,dx,z,xx[ix],xx[ix])*np.exp(-2j*np.pi*z/wl)
    u=torch.zeros((pad,pad),dtype=torch.complex64,device=DEV); start=(pad-n)//2;u[start:start+n,start:start+n]=torch.as_tensor(inp,device=DEV)
    f=torch.fft.fftfreq(pad,dx,dtype=torch.float64,device=DEV); d=delta_k((f[:,None]**2+f**2)*wl**2,wl).float()
    obs=torch.fft.ifft2(torch.fft.fft2(u)*torch.exp(1j*z*d)).cpu().numpy()[np.ix_(ix+start,ix+start)]
    return dict(commit=rev,source_sha256=hashes,field_relative_l2=rel(direct,obs),points=len(ix)**2)

def prepare():
    ref8=reference(8);ref=reference(16);np.save(OUT/'reference.npy',ref)
    rc=[rel(a,b) for a,b in zip(ref,ref8)]; peaks_check={}
    for i in (1,2,4,5):
        errors=[]
        for c,m in zip(centers(i),masks(i)):
            yy,xx=peaks(ref[i],m).T
            errors.append(float(np.min(np.hypot(Z[xx]-c[0],Z[yy]-c[1]))*1e6))
        peaks_check[NAMES[i]]=errors
    indep=independent(); dump('validation.json',dict(reference_change=rc,analytic_peak_um=peaks_check,direct=indep))
    assert max(rc)<.005 and max(max(e) for e in peaks_check.values())<5 and indep['field_relative_l2']<.001
    orig=json.loads((OLD/'数据'/'处方.json').read_text(encoding='utf8')); out={}
    for band,group in orig.items():
        lo,hi,n=design.BANDS[band]; old=np.array(group['archive']['effective']);out[band]={}
        for name,g in group.items():out[band][name]=dict(g)
        for count in (3,4):
            if count==n:continue
            p,cost=design.fit(old,lo,hi,count,False);path=design.physical(p);err,worst=design.extrema(p,lo,hi)
            out[band][f'bare{count}']=dict(effective=p.tolist(),physical=path.tolist(),length_mm=1000*path[:,2].sum(),scale_max=err,scale_worst_nm=worst,scale_lower=1/np.cosh(count*np.arccosh((hi+lo)/(hi-lo))),cost=cost)
        for name,g in out[band].items():
            p=np.array(g['effective']);path=np.array(g['physical']);assert np.all(path[:,2]>0) and abs(path[:,2].sum()*1000-group['archive']['length_mm'])<1e-5
            g.update(parameters=3*len(p)-1,relay_lenses=len(path)-len(p),sha256=hashlib.sha256(np.asarray(path,dtype='<f8').tobytes()).hexdigest())
    dump('prescriptions.json',out)
    from scipy import __version__ as scipy_version
    checkout=subprocess.run(['git','-C',ROOT,'rev-parse','HEAD'],text=True,capture_output=True)
    dump('environment.json',dict(python=sys.version,system=platform.platform(),numpy=np.__version__,scipy=scipy_version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),git=checkout.stdout.strip() if checkout.returncode==0 else None,archive_sources={str(s.relative_to(OLD)):sha(s) for s in [OLD/'复现'/'prescription.py',OLD/'数据'/'处方.json',OLD/'数据'/'protocol.json']},validation=sha(OUT/'validation.json')))
    print('Validated reference and independent kernel.',rc,indep,flush=True)
    path=out['visible']['archive']['physical']; rows=[]; prev=None
    for sub,width in [(1,6.4),(2,6.4),(3,6.4),(4,6.4),(4,8.0),(4,9.6)]:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        a=angular(path,560.5,[2],sub,width)[0]; f=fresnel(path,560.5,sub,width)[2]; sec=time.monotonic()-start
        pathout=OUT/f'pilot_{sub}_{width}.npz';np.savez_compressed(pathout,angular=a,fresnel=f)
        row=dict(sub=sub,width=width,sec=sec,mib=torch.cuda.max_memory_allocated()/2**20,l2=rel(ref[2],a),fresnel_l2=rel(ref[2],f),change=rel(a,prev) if prev is not None else None,peak_change=offsets(prev,a,2) if prev is not None else None);rows.append(row);dump('pilot.json',rows);prev=a;print(row,flush=True)
if __name__=='__main__':prepare()
