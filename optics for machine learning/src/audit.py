"""Independent numerical and saved-artifact checks; raises on failures."""
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.optimize import linprog
from optical_ml import ROOT, Wave, torch, save_json

R=ROOT/'results'

def main():
    ds=np.load(R/'dataset.npz')
    train,val,test=[ds[k] for k in ['train','val','test']]
    assert (len(train),len(val),len(test))==(1149,288,360)
    assert len(set(train)|set(val)|set(test))==1797
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert np.max(abs((ds['amplitude']**2).sum((1,2))-1))<1e-6
    report={'split_disjoint':True,'input_energy_error':float(np.max(abs((ds['amplitude']**2).sum((1,2))-1)))}
    hashes=[hashlib.sha256(a.tobytes()).hexdigest() for a in ds['intensity']]
    report['exact_image_duplicates_across_train_and_test']=len(set(hashes[i] for i in train)&set(hashes[i] for i in test))
    assert report['exact_image_duplicates_across_train_and_test']==0
    saved=[]
    for f in sorted(R.glob('*/model.npz')):
        run=json.loads((f.parent/'metrics.json').read_text(encoding='utf-8'))
        arr=np.load(f); theta=arr['theta']; p=arr['test_powers']
        assert p.shape==(360,10) and np.isfinite(theta).all() and np.isfinite(p).all()
        assert (p>=0).all() and p.sum(1).max()<1.00001
        accuracy=float((p.argmax(1)==ds['labels'][test]).mean())
        assert abs(accuracy-run['test']['accuracy'])<1e-7
        assert np.array(run['test']['confusion']).sum()==360
        assert abs(float(p.sum(1).mean())-run['test']['detector_efficiency'])<1e-6
        best=min(run['history'],key=lambda row:row['val']['loss'])
        assert best['step']==run.get('selected_step',run.get('selected_epoch'))
        if 'spsa' in f.parent.name:
            assert run['train_pattern_settings']==2*run['directions']*run['steps']
            assert run['train_sample_exposures']==run['train_pattern_settings']*run['batch_size']
        if f.parent.name.startswith('modal'):
            # NumPy independent replay, no PyTorch model forward call.
            u=ds['amplitude'][test].astype(np.complex128)
            for phase in theta:
                u=np.fft.fft2(u*np.exp(1j*phase),norm='ortho')
            powers=(abs(u).reshape(len(u),64)**2)[:,:60].reshape(len(u),10,6).sum(-1)
            err=float(np.max(abs(powers-p)))
            assert err<2e-6,err
        else:
            model=Wave(dtype=torch.float64)
            model.theta.data.copy_(torch.tensor(theta,dtype=torch.float64))
            with torch.no_grad():
                powers=model(torch.tensor(ds['amplitude'][test[:20]],dtype=torch.float64)).numpy()
            err=float(np.max(abs(powers-p[:20])))
            assert err<2e-6,err
        saved.append(dict(model=f.parent.name,accuracy=accuracy,replay_max_error=err))
    report['saved_models']=saved
    # Analytic propagation of a tilted plane wave, and finite-aperture adjoint.
    w=Wave(dtype=torch.float64)
    m=w.m; pitch=w.dx; wl=w.wavelength*1e-9; k=2*np.pi/wl
    xx,yy=np.meshgrid(np.arange(m),np.arange(m),indexing='xy')
    field=np.exp(2j*np.pi*(3*xx-2*yy)/m)
    kz=np.sqrt(k*k-(2*np.pi*3/(m*pitch))**2-(2*np.pi*2/(m*pitch))**2)
    expected=field*np.exp(1j*w.z*(kz-k))
    got=np.fft.ifft2(np.fft.fft2(field)*w.kernel.numpy())
    report['plane_wave_relative_error']=float(np.linalg.norm(got-expected)/np.linalg.norm(expected))
    assert report['plane_wave_relative_error']<1e-9
    rng=np.random.default_rng(72)
    a=rng.normal(size=(32,32))+1j*rng.normal(size=(32,32))
    b=rng.normal(size=(32,32))+1j*rng.normal(size=(32,32))
    def op(u,h):
        v=np.pad(u,((w.pad,w.pad),)*2)
        v=np.fft.ifft2(np.fft.fft2(v)*h)
        return v[w.pad:w.pad+w.n,w.pad:w.pad+w.n]
    pa=op(a,w.kernel.numpy()); atb=op(b,w.kernel.numpy().conj())
    report['finite_aperture_adjoint_relative_error']=float(abs(np.vdot(pa,b)-np.vdot(a,atb))/abs(np.vdot(pa,b)))
    assert report['finite_aperture_adjoint_relative_error']<1e-10
    assert np.linalg.norm(pa)<=np.linalg.norm(a)*(1+1e-12)
    # Verify the finite 3-bit quadratic no-go via linear feasibility as well.
    bipolar=np.array([[2*((i>>j)&1)-1 for j in range(3)] for i in range(8)])
    target=bipolar.prod(1)
    phi=np.column_stack([np.ones(8),bipolar,bipolar[:,0]*bipolar[:,1],bipolar[:,0]*bipolar[:,2],bipolar[:,1]*bipolar[:,2]])
    lp=linprog(np.zeros(phi.shape[1]),A_ub=-target[:,None]*phi,b_ub=-np.ones(8),bounds=[(None,None)]*phi.shape[1],method='highs')
    assert lp.status==2
    report['three_bit_parity_quadratic_strict_separator']='infeasible (also proved analytically)'
    manifest=json.loads((R/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for doc in ['数学可行性与实验方案.md','模拟结果报告.md','README.md','结果浏览.html']:
        assert (ROOT/doc).stat().st_size>300
    report['manifest_files_verified']=len(manifest)
    report['status']='PASS'
    save_json(R/'audit.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
