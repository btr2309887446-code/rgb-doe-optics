"""Local follow-up. Freeze trial list before collecting new results; never select on the eight-input check."""
from probe import *
def main():
    for tag,params in [('N2',[(.96,-.030),(.94,-.036),(.98,-.024)]),('V2',[(.65,-.030),(.50,-.036),(.35,-.042)])]:
        p=get(D/(tag+'_selected.json'));params=[(p['h'],p['d'])]+params;ws=p['waves'];screen=[]
        for h,d in params:
            v=sum((calc(tag,d,h,w,[2]) for w in (ws[0],ws[-1])),[]);screen.append(dict(h=h,d=d,scores=v));print(tag,h,d,[round(z['l2']*100,2) for z in v],flush=True)
        put(tag+'_local_screen.json',screen);b=min(screen,key=lambda t:(max(0,max(v['peak'] for v in t['scores'])-5),max(v['l2'] for v in t['scores'])));d,h=b['d'],b['h'];put(tag+'_local_selected.json',dict(d=d,h=h,waves=ws));v=sum((calc(tag,d,h,w,list(range(8))) for w in ws),[]);put(tag+'_local_check.json',v); worst=max(v,key=lambda z:z['l2']); w,i=worst['nm'],worst['i']; orig=np.load(D/'cache'/worst['file'])['power'][i]; res=[]
        for sub,width in [(5,8.),(4,9.6)]:
            z=calc(tag,d,h,w,[i],sub,width)[0];a=np.load(D/'cache'/z['file'])['power'][0];res.append(dict(**z,sub=sub,width=width,vector_change=base.m.rel(orig,a),peak_shift=max(base.offsets(orig,a,i))))
        put(tag+'_local_grid.json',res);print(worst,res,flush=True)
if __name__=='__main__':main()
