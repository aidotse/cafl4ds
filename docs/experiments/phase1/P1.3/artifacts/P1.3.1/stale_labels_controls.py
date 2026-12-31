"""Controls for the stale-label pilot: checkpoints before and after the stream reaches night, shuffled and generic-photo drives, and one shared C. Day labels, night test frames."""
import stale_labels as S, numpy as np, sys, json
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression as LR
W='p125__drive__dino_dino_walk__s%d__'; Q='p125__drive__dino_simsiam_walk__s%d__'
A={**{f'DINO+DINO step {k}':[W%s+k for s in range(1,6)] for k in ('step00212','step00423','step00846','step01269','final')},'DINO+DINO shuffled':['p125__drive__dino_dino_iid__s%d__final'%s for s in (1,2,3)],
 **{f'SimSiam step {k}':[Q%s+k for s in range(1,6)] for k in ('step00423','step00846','step01269','final')},'SimSiam COCO':['p125__offdomain__dino_simsiam__coco__s%d__final'%s for s in range(3)],'SimSiam Places':['p125__offdomain__dino_simsiam__places365__s%d__final'%s for s in range(5)]}
import os,glob
F={os.path.basename(p) for p in glob.glob(S.O+'features/val/*')}
for k in ('SimSiam COCO','SimSiam Places'): A[k]=sorted(f for f in F if f.startswith('p125__offdomain__dino_simsiam__'+('coco' if 'COCO' in k else 'places365')))
def fixed(a):
    n,t,r=a; y,cs,_,Fi,q=S.sets(t); x=np.load(f'{S.O}features/val/{n}/{r}.npy').astype(np.float32); out={}
    for C in (.001,.01,.1):
        h=[]
        for s in Fi[0]: m,d=x[s].mean(0),x[s].std(0); d[d==0]=1; h.append(LR(C=C,max_iter=500).fit((x[s]-m)/d,y[s]).predict((x[q]-m)/d)==y[q])
        out[C]=np.mean(h,0)
    return n,out
if __name__=='__main__':
    out={}
    names=['dino']+sorted({n for v in A.values() for n in v}); assert set(names)<=F,set(names)-F
    with ProcessPoolExecutor(9) as ex:
        for tn in ('large vehicle','traffic light','scene'):
            t=S.T[tn]; y,cs,n,_,q=S.sets(t); k=S.ST[q]==2; yy=y[q][k]
            for r in ('mean','cls'):
                H={m:o[0][k] for m,_,_,o in ex.map(S.job,[(m,t,r) for m in names])}
                out[f'{tn}, {r}']={a:[round(v_,2) for v_ in S.stat(yy,cs,np.stack([H[m] for m in v]),H['dino'])] for a,v in A.items()}
                print(tn,r,'|',' | '.join(f"{a} {'%+.1f±%.1f'%S.stat(yy,cs,np.stack([H[m] for m in v]),H['dino'])}" for a,v in A.items()),flush=True)
        t=S.T['large vehicle']; y,cs,n,_,q=S.sets(t); k=S.ST[q]==2; yy=y[q][k]
        for r in ('mean','cls'):
            H=dict(ex.map(fixed,[(m,t,r) for m in ['dino']+A['DINO+DINO step final']]))
            for C in (.001,.01,.1): print('large vehicle',r,'one shared C',C,'frozen %.1f'%(100*np.mean([H['dino'][C][k][yy==c].mean() for c in cs])),'gain %+.1f±%.1f'%S.stat(yy,cs,np.stack([H[m][C][k] for m in A['DINO+DINO step final']]),H['dino'][C][k]),flush=True)
    json.dump({'what':'gain over frozen DINO on night frames with a day-label head, points, and its 95% margin','gains':out},open(os.path.dirname(os.path.abspath(__file__))+'/stale_labels_controls.json','w'),indent=1)
