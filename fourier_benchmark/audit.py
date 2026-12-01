"""Read-only end-to-end audit of hashes, coverage, and independent metric recalculation."""
from model import *
import csv,itertools

def csvrows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def audit():
    env=read('environment.json');progress=read('resume.json');protocol=read('protocol.json');ref=np.load(OUT/'reference.npy')
    assert not progress['pending'] and sha(OUT/'reference.npy')==protocol['reference_hash'] and sha(OUT/'prescriptions.json')==protocol['prescription_hash']
    for name,h in env['archive_sources'].items():assert sha(OLD/name)==h
    for name,h in progress['code_hash'].items():assert sha(ROOT/name)==h
    manifest=csvrows('manifest.csv');metrics=csvrows('metrics.csv');g={r['file']:r for r in manifest}
    assert len(g)==len(manifest)==progress['complete_files'] and len(metrics)==len(g)*6==progress['metric_rows']
    for path,h in g.items():assert sha(OUT/path)==h['sha256'],path
    for method in ['asm','fresnel']:
        main=[r for r in metrics if r['method']==method and r['grid']=='production' and r['design']=='archive'];actual={(r['band'],float(r['nm']),r['input']) for r in main}
        expected={(b,float(w),i) for b,wl in WAVES.items() for w in wl for i in NAMES};assert actual==expected and len(main)==882
    for key,rows in itertools.groupby(sorted(metrics,key=lambda r:r['raw_file']),key=lambda r:r['raw_file']):
        with np.load(OUT/key) as saved:
            a=saved['power']; assert len(a)==6
            for i,r in enumerate(rows):
                idx=int(r['array_index']);assert NAMES[idx]==r['input'] and g[key]['recipe']==r['recipe_sha256']
                v=a[idx].astype(float);err=np.sqrt(np.square(v-ref[idx]).sum()/np.square(ref[idx]).sum())
                assert abs(err-float(r['l2']))<1e-9 and abs(v.sum()-float(r['eff']))<2e-6
    assert (OUT/'测试报告.md').exists() and (OUT/'pilot.png').is_file();print(f'AUDIT PASS: {len(manifest)} checkpoints, {len(metrics)} power images, 882 unique pairs per model on archive designs.')
if __name__=='__main__':audit()
