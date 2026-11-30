"""Verify saved nonlinear results and create a complete project checksum inventory."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import hashlib, json, re
import numpy as np
import torch
from nonlinear_ml import ROOT, OUT, CONFIG, PHOTONS, NonlinearWave, evaluate, data, field_loss
from optical_ml import save_json

def main():
    x,y,split,_=data(); verified=[]
    files=sorted((OUT/'results').glob('*/model.npz'))
    assert len(files)==17,len(files)
    initial={}
    for file in files:
        r=json.loads((file.parent/'metrics.json').read_text(encoding='utf-8'));a=np.load(file)
        t=a['theta'];p=a['test_powers']
        assert t.shape==(3,8,8) and p.shape==(360,10)
        assert np.isfinite(t).all() and np.isfinite(p).all() and p.min()>=0 and p.sum(1).max()<1.000001
        assert abs((p.argmax(1)==y[split['test']].numpy()).mean()-r['test']['accuracy'])<1e-7
        assert min(r['history'],key=lambda v:v['val']['loss'])['step']==r['selected_step']
        if r['objective']=='ce':
            seed=r['seed']
            if seed in initial:assert np.array_equal(a['initial_theta'],initial[seed])
            else:initial[seed]=a['initial_theta']
        if r['method']=='spsa':
            assert r['train_settings']==24000 and r['train_exposures']==576000
            assert r['all_feedback_exposures']>=r['train_exposures']
            if r['objective']=='field_mse':
                assert all(set(v['val'])=={'loss'} for v in r['history'])
        m=NonlinearWave(kind=r['kind']);m.theta.data.copy_(torch.tensor(t))
        met,replay=evaluate(m,x[split['test'][:12]],y[split['test'][:12]],objective=r['objective'])
        err=float(abs(replay.numpy()-p[:12]).max());assert err<2e-6
        # Verify passive energy flow using already encoded fields, without hidden normalization.
        with torch.no_grad():
            _,trace=m.fields(x[split['test'][:12]],trace=True)
            energies=[u.abs().square().sum((-1,-2)).numpy() for name,u in trace]
        max_increase=max(float((b-a).max()) for a,b in zip(energies,energies[1:]));assert max_increase<2e-6
        verified.append(dict(run=file.parent.name,replay_max_error=err,max_energy_increase=max_increase))
    ck=json.loads((OUT/'results/checks.json').read_text());assert ck['status']=='PASS'
    # A field loss depends on the reference phase, while label-free prediction does not.
    m=NonlinearWave(sub=4,padding=3)
    m.theta.data.copy_(torch.tensor(np.load(OUT/'results/sa_spsa_field_mse_seed0/model.npz')['theta']))
    with torch.no_grad():
        z=m.fields(x[split['test'][:12]]);target=m.target_field(y[split['test'][:12]])
        phase_loss=[float(field_loss(z,target*complex(np.exp(1j*phase))).mean()) for phase in [0,.1,.5,1.,np.pi]]
    save_json(OUT/'results/reference_phase_sensitivity.json',dict(phase_radians=[0,.1,.5,1.,float(np.pi)],mean_error_power=phase_loss,examples=12))
    assert abs(PHOTONS-CONFIG['input_power_W']*CONFIG['exposure_s']*CONFIG['readout_transmission']/(6.62607015e-34*299792458/532e-9))<1e-8
    # Check local preview links/images and nonempty human-readable outputs.
    page=(OUT/'非线性结果浏览.html').read_text(encoding='utf-8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):
        if not link.startswith(('https:','http:','#')):assert (OUT/link).exists(),link
    for name in ['光学元件与完整学习过程.md','非线性模拟结果报告.md']:
        assert (OUT/name).stat().st_size>5000
    save_json(OUT/'results/audit.json',dict(status='PASS',verified_models=verified,
        checks=ck,reference_phase_sensitivity_recorded=True,preview_local_links_verified=True,
        absolute_power_calibration_verified=True))
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name not in ['manifest.json','audit.json'] and p.suffix!='.log'}
    save_json(ROOT/'results/manifest.json',manifest)
    print(json.dumps(dict(status='PASS',nonlinear_runs=len(verified),manifest_files=len(manifest)),indent=2))

if __name__=='__main__':main()
