"""Independent check of resolution_baseline.json. Uses none of the repo's analysis code."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats
O=Path('/home/mauricio/projects/cafl4ds/outputs'); L=O/'p125/ladder'
A={'dino_simsiam':dict(idx=['p125/ladder/dino_simsiam_p9e-5'],seed=['p114/ladder/dino_simsiam_iid']),
   'mae_je':dict(idx=['p125/ladder/mae_je','p125/ladder_ft/mae_je'],seed=['p114/ladder/mae_je_iid']),
   'dino_dino':dict(idx=['p125/ladder/dino_dino','p125/ladder_ft/dino_dino'],seed=['p114/ladder/dino_dino_iid']),
   'mae':dict(idx=[],seed=['p114/ladder/mae'])}
J=json.load(open('/home/mauricio/projects/cafl4ds/outputs/p130/baseline/resolution_baseline.json'))['arms']
def one(arm):
    rng=np.random.default_rng(1); cache={}
    def ld(p):
        if p not in cache: cache[p]=dict(np.load(p)) if p.exists() else {}
        return cache[p]
    d=A[arm]; dirs=[(O/x,1) for x in d['idx']]+[(O/x,0) for x in d['seed']]
    pool=ld(dirs[0][0]/'pool.npz'); strat=json.load(open(dirs[0][0]/'summary.json'))['stratum_names']; strat={v:int(k) for k,v in strat.items()} if isinstance(strat,dict) else {v:i for i,v in enumerate(strat)}
    def get(kind,s,key):
        for p,off in dirs:
            r=ld(p/f'{kind}_s{s-off}_end.npz')
            if key in r: return r[key].astype(float).mean(0)
    out=[]
    for task in ['scene','presence_cell:traffic light']:
        pos=pool['pos|'+task]; lab=pool['labels|'+task][pos]; st=pool['stratum'][pos]
        for rung in ['knn','linear','ft10','ft100']:
            key=f'{task}|{rung}'
            fl=next(ld(p/'floor.npz')[key].astype(float).mean(0) for p,_ in dirs if key in ld(p/'floor.npz'))
            W=np.array([r for s in range(1,6) if (r:=get('walk',s,key)) is not None]); I=np.array([r for s in range(1,16) if (r:=get('iid',s,key)) is not None])
            for sl,nm in [('pooled',None),('daytime','daytime'),('dawn_dusk','dawn/dusk'),('night','night')]:
                m=np.ones(len(lab),bool) if nm is None else st==strat[nm]; y=lab[m]; cl=np.unique(y)
                w=np.stack([np.mean([(y==c)/ (y==c).sum() for c in cl],axis=0)])[0]  # per-frame weight of the balanced mean
                for con in ('gain','walk_minus_iid'):
                    a=W[:,m]; b=None if con=='gain' else I[:,m]
                    D=(a.mean(0)-(fl[m] if b is None else b.mean(0))); est=float((w*D).sum())
                    arms=[a] if b is None else [a,b]
                    cv=lambda x: sum((w[y==c]**2).sum()*x[y==c].var(ddof=1) for c in cl)   # frames resampled within class
                    flip=[sum((w[y==c]**2).sum()*z[:,y==c].var(axis=0,ddof=1).mean() for c in cl) for z in arms]
                    shared=max(cv(D)-sum(f/len(z) for f,z in zip(flip,arms)),0)
                    sc=[(z*w).sum(1) for z in arms]; spread=[max(x.var(ddof=1),f) for x,f in zip(sc,flip)]
                    n=5; V=shared+sum(s/n for s in spread)
                    # threshold simulated: draw the estimate and each arm's estimated spread, test with Satterthwaite df
                    B=20000; e=rng.standard_normal(B)*V**.5; q=[s*rng.chisquare(n-1,B)/(n-1)/n for s in spread]
                    v=shared+sum(q); df=v**2/sum(x**2/(n-1) for x in q); t=stats.t.ppf(.975,np.minimum(df,1e6))*np.sqrt(v)
                    pw=lambda dl: np.mean(np.abs(dl+e)>t); lo,hi=0,20*V**.5
                    for _ in range(40):
                        mid=(lo+hi)/2; lo,hi=(mid,hi) if pw(mid)<.8 else (lo,mid)
                    # model-free: random halves of the frames, within class; half the RMS gap is the frames' SD at the seeds read
                    g=[]
                    for _ in range(300):
                        h=np.zeros(len(y),bool)
                        for c in cl:
                            ix=rng.permutation(np.flatnonzero(y==c)); h[ix[:len(ix)//2]]=True
                        f=lambda k: np.mean([D[k&(y==c)].mean() for c in cl]); g.append(f(h)-f(~h))
                    half=np.sqrt(np.mean(np.square(g)))/2
                    ref=J[arm]['referee'][f'{con}|{key}|{sl}']; nz=ref['noise']
                    fr=np.sqrt(nz['sd_frame']**2+sum(x**2/len(z) for x,z in zip(nz['sd_flip'],arms)))
                    out.append((arm,con,key,sl,[len(z) for z in arms],100*est,100*ref['observed']['delta'],100*hi,100*ref['at']['5']['mdd'],100*half,100*fr))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: R=[r for x in ex.map(one,A) for r in x]
    e=np.array([r[5:] for r in R]); print('cells',len(R),'| max |observed - agent|',abs(e[:,0]-e[:,1]).max())
    rr=e[:,2]/e[:,3]; print('MDD mine/agent: min %.3f median %.3f max %.3f'%(rr.min(),np.median(rr),rr.max()))
    h=e[:,4]/e[:,5]; print('frame SD, random halves/agent: min %.3f median %.3f max %.3f'%(h.min(),np.median(h),h.max()))
    wmi=[r for r in R if r[1]!='gain']; print('walk-IID cells',len(wmi),'reaching 5-seed MDD',sum(abs(r[6])>=r[8] for r in wmi)); g=[r for r in R if r[1]=='gain']; print('gain cells',len(g),'reaching',sum(abs(r[6])>=r[8] for r in g))
    print({(r[0],r[2],r[1]):r[4] for r in R if r[3]=='pooled' and 'scene' in r[2] and r[1]!='gain'})
    for r in R:
        if r[3]=='pooled' and r[0]=='dino_simsiam': print(r[1],r[2],[round(float(x),2) for x in r[5:]])
