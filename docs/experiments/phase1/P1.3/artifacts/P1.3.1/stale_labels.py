"""Pilot for Question 2: a linear head fitted on DAY labels, scored on NIGHT frames of BDD val, against the same head fitted on as many night labels.

Frozen DINO, and the five walk ends of DINO-init DINO and DINO-init SimSiam (3e-5) from P1.2.5, on the saved features in outputs/p12tuned/. C is
cross-validated inside the head's own frames; three subsamples per fit; margins count frames and drives. Exploratory, designed after P1.2.5's results.
Usage: stale_labels.py <workers>. Writes stale_labels.json beside itself; stale_labels_controls.py adds the controls."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import json,sys,time,warnings,numpy as np; warnings.filterwarnings('ignore')
from math import sqrt
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import StratifiedKFold
O='/home/mauricio/projects/cafl4ds/outputs/p12tuned/'; _z=np.load(O+'pools/val.npz'); Z={k:_z[k] for k in _z.files if 'sub' not in k and 'size_cell' not in k}; ST=Z['stratum']; FIT=Z['fit']; Cs=[1e-4,1e-3,3e-3,1e-2,3e-2,.1,1.]
T={'scene':'scene','traffic light':'presence_cell:traffic light','large vehicle':'large_cell:car,bus,truck:0.02','bus':'presence_cell:bus','pedestrian':'presence_cell:pedestrian'}
ARMS={'frozen DINO':['dino'],'DINO+DINO':[f'p125__drive__dino_dino_walk__s{s}__final' for s in range(1,6)],'DINO+SimSiam 3e-5':[f'p125__drive__dino_simsiam_walk__s{s}__final' for s in range(1,6)]}
def sets(t):
    y=Z[f'labels|{t}']; cs=np.unique(y[Z[f'query|{t}']]); n=min(300,*[int(((ST[FIT]==g)&(y[FIT]==c)).sum()) for g in (0,2) for c in cs])
    pick=lambda g,s: np.concatenate([np.random.default_rng(10*s+g).permutation(FIT[(ST[FIT]==g)&(y[FIT]==c)])[:n] for c in cs])
    q=Z[f'query|{t}']; return y,cs,n,{g:[pick(g,s) for s in range(3)] for g in (0,2)},q
def job(a):
    n,t,r=a; y,cs,_,F,q=sets(t); x=np.load(f'{O}features/val/{n}/{r}.npy').astype(np.float32); out={}
    def fit(tr,te,C): m,d=x[tr].mean(0),x[tr].std(0); d[d==0]=1; return LR(C=C,max_iter=500).fit((x[tr]-m)/d,y[tr]).predict((x[te]-m)/d)
    for g in (0,2):
        s0=F[g][0]; cv=[np.mean([np.mean([(p[y[s0[b]]==c]==c).mean() for c in cs]) for a_,b in StratifiedKFold(5,shuffle=True,random_state=0).split(s0,y[s0]) for p in [fit(s0[a_],s0[b],C)]]) for C in Cs]
        C=Cs[int(np.argmax(cv))]; out[g]=np.mean([fit(s,q,C)==y[q] for s in F[g]],0)
    return n,t,r,out
def stat(y,cs,A,f):
    w=np.zeros(len(y))
    for c in cs: w[y==c]=100/(len(cs)*(y==c).sum())
    D=A-f; m=D.mean(0); vf=sum((w[y==c]*m[y==c]).var(ddof=1)*(y==c).sum() for c in cs); vs=(D@w).var(ddof=1)/len(D) if len(D)>1 else 0
    return float(m@w),1.96*sqrt(vf+vs)
if __name__=='__main__':
    t0=time.time(); jobs=[(n,t,r) for t in T.values() for v in ARMS.values() for n in v for r in ('mean','cls')]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: H={(n,t,r):o for n,t,r,o in ex.map(job,jobs)}
    rows=[]
    for tn,t in T.items():
        y,cs,n,_,q=sets(t); k=ST[q]==2; yy=y[q][k]; ba=lambda h: 100*np.mean([h[...,yy==c].mean() for c in cs])
        for r in ('mean','cls'):
            f=H[('dino',t,r)]; fd,fn=f[0][k],f[2][k]; c,ce=stat(yy,cs,fd[None],fn); row=dict(task=tn,readout=r,labels_per_class=n,night_frames=int(k.sum()),frozen_stale=ba(fd),frozen_fresh=ba(fn),cost_of_stale_frozen=[c,ce])
            for a,v in ARMS.items():
                if a=='frozen DINO': continue
                S=np.stack([H[(e,t,r)][0][k] for e in v]); N=np.stack([H[(e,t,r)][2][k] for e in v]); row[a]=dict(stale_gain=stat(yy,cs,S,fd),fresh_gain=stat(yy,cs,N,fn))
            rows.append(row); g=lambda x:'%+.1f±%.1f'%tuple(x)
            print(f"{tn:14s}{r:5s}n/class {n} | frozen: fresh {ba(fn):.1f} stale {ba(fd):.1f} cost {g(row['cost_of_stale_frozen'])} | "+' | '.join(f"{a}: gain with stale labels {g(row[a]['stale_gain'])}, fresh {g(row[a]['fresh_gain'])}" for a in list(ARMS)[1:]),flush=True)
    json.dump(rows,open(os.path.dirname(os.path.abspath(__file__))+'/stale_labels.json','w'),indent=1); print('%.0f s'%(time.time()-t0))
