"""The smallest gain the after-change test detects: probe fitted on labels of one light, scored on val frames of the other.

P1.2.5's (MAE: P1.2.2's repaired) five walk ends against their own frozen start, patch mean, 25 fits, C by P1.3.1's rule inside the fit frames.
BLIND: it stores the noise and the detectable gain only. The gains themselves are neither printed nor saved, since the test's rule is not fixed yet."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import json,sys,warnings,numpy as np; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import StratifiedKFold
from cafl4ds import resolution as rs
O="outputs/p12tuned/"; Z=dict(np.load(O+"pools/val.npz")); ST,FIT=Z["stratum"],Z["fit"]; CS=[1e-4,3e-4,1e-3,3e-3,.01,.03,.1,.3,1.]
T={"scene":"scene","traffic light":"presence_cell:traffic light","large vehicle":"large_cell:car,bus,truck:0.02","pedestrian":"presence_cell:pedestrian"}
ARMS={"DINO-init DINO":("dino","p125__drive__dino_dino_walk"),"DINO-init SimSiam 9e-5":("dino","p125__partG__drive__dino_simsiam_p9e-5_walk"),"DINO-init SimSiam 3e-5":("dino","p125__drive__dino_simsiam_walk"),"MAE-init JE":("mae","p125__drive__mae_je_walk"),"MAE":("mae","p122__confirm__drive__mae_walk")}
D={"day to night":(0,2),"night to day":(2,0)}
def frames(t,src,dst):
    y=Z[f"labels|{t}"]; q=Z[f"query|{t}"]; cs=np.unique(y[q]); q=q[ST[q]==dst]; pool=[FIT[(ST[FIT]==src)&(y[FIT]==c)] for c in cs]; n=min(500,*(p.size for p in pool))
    return y,cs,q,n,[np.concatenate([np.random.default_rng(100*s+7).permutation(p)[:n] for p in pool]) for s in range(25)]
def job(a):
    e,t,(src,dst)=a; y,cs,q,n,subs=frames(t,src,dst); x=np.load(f"{O}features/val/{e}/mean.npy").astype(np.float32)
    def fit(tr,te,C): m,d=x[tr].mean(0),x[tr].std(0); d[d==0]=1; return LR(C=C,max_iter=1000).fit((x[tr]-m)/d,y[tr]).predict((x[te]-m)/d)
    cv=np.zeros(len(CS))
    for s in subs[:3]:
        for i,j in StratifiedKFold(5,shuffle=True,random_state=0).split(s,y[s]):
            for k,C in enumerate(CS): p=fit(s[i],s[j],C); cv[k]+=np.mean([(p[y[s[j]]==c]==c).mean() for c in cs])
    C=CS[int(np.argmax(cv))]; return a,C,np.mean([fit(s,q,C)==y[q] for s in subs],0)
if __name__=="__main__":
    enc=sorted({b for b,_ in ARMS.values()}|{f"{w}__s{s}__final" for _,w in ARMS.values() for s in range(1,6)}); jobs=[(e,t,d) for t in T.values() for d in D.values() for e in enc]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: H={a:r for a,_,r in ex.map(job,jobs)}
    out={}
    for dn,d in D.items():
        for tn,t in T.items():
            y,cs,q,n,_=frames(t,*d); lab=y[q]
            for an,(b,w) in ARMS.items():
                z=rs.split_noise(np.stack([H[(f"{w}__s{s}__final",t,d)] for s in range(1,6)]),lab,floor=H[(b,t,d)])
                out[f"{dn}|{tn}|{an}"]={"frames":int(q.size),"rarest_class":int(min((lab==c).sum() for c in cs)),"labels_per_class":int(n),**{f"mdd_{k}_seeds":round(100*rs.rule_mdd(z,(k,)),2) for k in(3,5,10)},"mdd_5_seeds_holm4":round(100*rs.rule_mdd(z,(5,),alpha=.0125),2),"mdd_10_seeds_holm4":round(100*rs.rule_mdd(z,(10,),alpha=.0125),2),"interval_5":[round(100*v,2) for v in rs.mdd_interval(z,(5,))],"sd_frames":round(100*z.frames_part((5,))**.5,2),"sd_seeds":round(100*z.seeds_part((5,))**.5,2)}
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"gain_test_mdd.json"),"w"),indent=1)
    for dn in D:
        for tn in T:
            r=out[f"{dn}|{tn}|DINO-init DINO"]; print(dn,tn,r["frames"],r["rarest_class"],r["labels_per_class"],{a:(out[f"{dn}|{tn}|{a}"]["mdd_5_seeds"],out[f"{dn}|{tn}|{a}"]["mdd_5_seeds_holm4"]) for a in ARMS})
