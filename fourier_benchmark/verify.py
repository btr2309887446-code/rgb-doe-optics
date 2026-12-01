"""Check discretization and window independently; resume from each saved detector array."""
from sweep import *
import csv

def fresh_scores(b,d,method,waves):
    result={}
    for w in waves:
        a=obtain(b,d,w,method);result[float(w)]=[score(ref,obs,i) for i,(ref,obs) in enumerate(zip(REF,a))]
    return result
def worst(rows,field):return max(rows,key=lambda w:max(s[field] for s in rows[w]))
def choose(b,d,method):
    waves=WAVES[b]; points=list(waves) if method=='fresnel' or d=='archive' else checkpoints(b,d,'fresnel')
    rows=fresh_scores(b,d,method,points)
    targets={float(waves[0]),float(waves[-1]),float((waves[0]+waves[-1])/2),worst(rows,'peak_um'),worst(rows,'l2')}
    # Test all measured wavelengths for candidate angular checks. On full sweeps also check
    # the closest result on either side of the 10% boundary, and each input's L2 maximum.
    if method=='asm' and d!='archive':targets.update(points)
    if d=='archive' or method=='fresnel':
        for i in range(6):targets.add(max(rows,key=lambda w:rows[w][i]['l2']))
        for above in (True,False):
            gaps=[(abs(r['l2']-.1),w) for w,ss in rows.items() for r in ss if (r['l2']>=.1)==above]
            if gaps:targets.add(min(gaps)[1])
    return sorted(targets)
def compare(b,d,w,method):
    base=obtain(b,d,w,method);fine=obtain(b,d,w,method,5,WIDTH);wide=obtain(b,d,w,method,SUB,9.6)
    rows=[]
    for i,(ref,a,f,v) in enumerate(zip(REF,base,fine,wide)):
        sampling=rel(f,a);window=rel(v,a);dp=max(offsets(a,f,i));dw=max(offsets(a,v,i))
        sb,sf,sw=[score(ref,img,i) for img in (a,f,v)]
        stable=sampling<=.01 and window<=.01 and max(dp,dw)==0
        crosses=len({z['grid_pass'] for z in [sb,sf,sw]})>1
        rows.append(dict(band=b,design=d,nm=w,method=method,input=NAMES[i],sampling_change=sampling,window_change=window,sampling_peak_um=dp,window_peak_um=dw,base_l2=sb['l2'],fine_l2=sf['l2'],wide_l2=sw['l2'],fine_peak_um=sf['peak_um'],wide_peak_um=sw['peak_um'],crosses=crosses,stable=stable and not crosses))
    return rows
def write_csv(path,rows):
    temp=path.with_suffix('.tmp');
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(path)
def main_verify(method,which):
    data=read('prescriptions.json'); rows=[]
    for b,ds in data.items():
        for d in ds:
            if (which=='main')!=(d=='archive'):continue
            targets=choose(b,d,method);print(method,b,d,len(targets),'check wavelengths',flush=True)
            for w in targets:
                rows.extend(compare(b,d,w,method));write_csv(OUT/f'checks_{method}_{which}.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('method',choices=['asm','fresnel']);ap.add_argument('which',choices=['main','candidates']);a=ap.parse_args();main_verify(a.method,a.which)
