from engine import *
import csv, platform, os

OUT=HERE/'results';OUT.mkdir(exist_ok=True)
def write(name,value):
    p=OUT/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def frozen(name,value):
    p=OUT/name
    if p.exists():assert json.loads(p.read_text(encoding='utf8'))==value, f'Changed frozen record {p}'
    else:write(name,value)
FP=sha({str(f.relative_to(HERE.parent)):m.sha(f) for f in [HERE/'protocol.py',HERE/'engine.py',HERE/'run.py',HERE.parent/'model.py',HERE.parent/'propagate.py',m.OUT/'reference.npy',m.OUT/'prescriptions.json']})
def job(r,w,ids,sub=4,width=8.):
    ids=list(ids);tag=r['tag']; key=sha([FP,r]);p=OUT/'power'/tag/key[:12]/f'{w:.8f}_{sub}_{width:g}_{"".join(map(str,ids))}.npz'
    if not p.exists():
        t=time.monotonic();torch.cuda.reset_peak_memory_stats(); power,trace=images(r,w,ids,sub,width)
        assert power.shape==(len(ids),128,128) and np.isfinite(power).all() and power.min()>=0
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,power=power,trace=trace,ids=ids,key=key,sec=time.monotonic()-t,mib=torch.cuda.max_memory_allocated()/2**20)
        tmp.replace(p)
    with np.load(p) as d:
        assert str(d['key'])==key and list(d['ids'])==ids
        return d['power'],d['trace'],str(p.relative_to(OUT))
def archive(b,w):
    with np.load(m.OUT/'power'/b/'archive'/f'{w:.8f}_asm_s4_w8.npz') as f:return f['power'].astype(float)
def train(tag):
    trials=[];best=None;b=BAND[tag]
    for s in PROTOCOL['shift_fractions']:
        for d in PROTOCOL['power_offsets_m_inv']:
            r=recipe(tag,s,d); vals=[]
            for w in TRAIN[b]:
                imgs,_,_=job(r,w,range(4));vals.extend(score(REF[i],im,i) for i,im in enumerate(imgs))
            key=(max(0,max(v['peak_um'] for v in vals)-5),max(v['l2'] for v in vals),sum(v['l2'] for v in vals)/len(vals))
            trials.append(dict(recipe=r,objective=key));print('design',tag,s,d,key,flush=True)
            if best is None or key<best[0]:best=key,r
    write(tag+'_design.json',trials);return best[1]
def run():
    assert DEV=='cuda';frozen('protocol.json',dict(protocol=PROTOCOL,code_data_hash=FP));write('environment.json',dict(python=sys.version,system=platform.platform(),torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda))
    # Reproduce an archived field before any selection; check implementation of the ideal correction too.
    for tag in ('N0','V1'):
        b=BAND[tag];w=TRAIN[b][-1];a,_,_=job(recipe(tag),w,[2]);assert m.rel(archive(b,w)[2],a[0])<1e-5
    rr={};rr['N1']=recipe('N1');frozen('N1_frozen.json',rr['N1'])
    for w in m.WAVES['narrow']:
        a,_,_=job(rr['N1'],w,range(6))
        if w==633:assert abs(m.rel(REF[2],a[2])-.094843774)<1e-5
        print('N1',w,flush=True)
    for tag in ('N0','N2','V1','V2'):
        p=OUT/(tag+'_frozen.json');rr[tag]=json.loads(p.read_text()) if p.exists() else train(tag);frozen(p.name,rr[tag])
    # All candidates frozen before any new blind score.
    refs=list(REF); errors=[]
    for i in range(2):
        a=blind_ref(i,16);errors.append(m.rel(a,blind_ref(i,8)));refs.append(a)
    assert max(errors)<.005;np.save(OUT/'references.npy',refs);write('blind_quadrature.json',errors)
    def table(name,rows):
        tmp=OUT/(name+'.tmp');
        with tmp.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        tmp.replace(OUT/name)
    for b in ('narrow','visible'):
        base=recipe('N0' if b=='narrow' else 'V1');base['tag']='baseline_'+b
        for w in m.WAVES[b]:job(base,w,[6,7])
    metrics=[];checks=[]
    for tag,r in rr.items():
        b=BAND[tag];base=recipe('N0' if b=='narrow' else 'V1');base['tag']='baseline_'+b;group=[]; waves=m.WAVES[b]
        for w in waves:
            old=np.concatenate([archive(b,w),job(base,w,[6,7])[0]])
            for ids in (range(6),[6,7]):
                a,trace,path=job(r,w,ids)
                for ix,i in enumerate(ids):
                    v=score(refs[i],a[ix],i);o=score(refs[i],old[i],i); row=dict(tag=tag,nm=w,i=i,file=path,array_index=ix,**v,original_l2=o['l2'],original_peak=o['peak_um'],original_eff=o['eff'],original_shape_l1=o['shape_l1'],original_dual_ratio=o['dual_ratio'],loss11=(trace[ix,0]-trace[ix,1]) if trace.shape[1] else '')
                    group.append(row)
        metrics+=group;table('metrics.csv',metrics)
        points={waves[0],waves[-1],CENTER[b]};
        for sel in (group,[v for v in group if v['i']<6]):
            points.add(max(sel,key=lambda v:v['l2'])['nm'])
        for w in waves:
            target=[v for v in group if v['nm']==w and (w in points or .09<=v['l2']<=.11)]
            if not target:continue
            ids=[v['i'] for v in target]; products=[job(r,w,ids,sub,width) for sub,width in [(5,8.),(4,9.6)]]
            for ix,v in enumerate(target):
                i=v['i'];
                with np.load(OUT/v['file']) as f:org=f['power'][v['array_index']]
                row=dict(tag=tag,nm=w,i=i); stable=True
                for label,(data,_,path) in zip(['fine','wide'],products):
                    a=data[ix];z=score(refs[i],a,i);change=m.rel(org,a);shift=max(offsets(org,a,i));stable &= change<=.01 and shift==0 and z['grid_pass']==v['grid_pass'];row.update({label+'_l2':z['l2'],label+'_change':change,label+'_shift':shift,label+'_file':path,label+'_index':ix})
                row['stable']=stable;checks.append(row)
        table('checks.csv',checks); print('evaluated',tag,len(group),flush=True)
    assert len(metrics)==8*(3*65+2*82);write('complete.json',dict(candidates=list(rr),metrics=len(metrics),checks=len(checks),code=FP))
if __name__=='__main__':run()
