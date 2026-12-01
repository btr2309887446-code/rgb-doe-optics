"""Supplement only: retain preregistered decisions; use identical physical windows."""
from memory_safe import run,limited
from report import OUT,rows,load,images
from protocol import *
import csv

def main():
    run.images=limited; ref=np.load(OUT/'references.npy'); out=[]
    old=rows('checks.csv'); production=rows('metrics.csv');metrics={(v['tag'],float(v['nm']),int(v['i'])):v for v in production}
    for tag in ('N1','N2'):
        p=load(tag+'_frozen.json'); relevant=[v for v in old if v['tag']==tag and v['stable']=='False'];
        for w in sorted({float(v['nm']) for v in relevant}):
            g=[v for v in relevant if float(v['nm'])==w]; ids=[int(v['i']) for v in g]; cams,_,f=run.job(p,w,ids,6,8.)
            for j,(i,v) in enumerate(zip(ids,g)):
                a=images(v['fine_file'])[int(v['fine_index'])]; b=cams[j]; d=m.rel(a,b); z=score(ref[i],b,i);shift=max(offsets(a,b,i)); flag=score(ref[i],a,i)['grid_pass']==z['grid_pass'];
                out.append(dict(tag=tag,nm=w,i=i,production=metrics[(tag,w,i)]['l2'],fine=v['fine_l2'],finer=z['l2'],change_5_to_6=d,peak_shift=shift,grid_pass=z['grid_pass'],stable_5_to_6=d<=.01 and shift==0 and flag,raw_file=f,array_index=j));
            print(tag,w,flush=True)
    with (OUT/'extra_narrow.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
    text=['','## 窄带补充加密（不改预登记判定）','', '仅对 N1/N2 首次未稳定项在 8 mm 窗口从每 PB 像素 5 点继续加至 6 点。此处不替代首轮 4→5 点检验，也未在 6 点网格另做扩窗。','']
    for tag in ('N1','N2'):
        g=[v for v in out if v['tag']==tag];text.append(f"- {tag}：{sum(v['stable_5_to_6'] for v in g)}/{len(g)} 项通过相邻网格的向量、峰移及判定一致检验；6 点网格误差最高 {max(v['finer'] for v in g):.2%}，全部工况的 5→6 点最大向量变化 {max(v['change_5_to_6'] for v in g):.2%}。")
    (OUT/'补充加密.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':main()
