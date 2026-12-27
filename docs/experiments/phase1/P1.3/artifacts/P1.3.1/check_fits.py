"""P1.3.1, Question 1: accuracy detectable effects on one fit against ten, sharing no code with cafl4ds."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; sys.argv=["x"]
exec(open(HERE + "check_scores.py").read().split('if __name__')[0])
def bal1(x,y): return np.mean([x[...,y==c].mean(-1) for c in np.unique(y)],axis=0)
C={}
def corr(arm,n,key):
    k=(arm,n,key)
    if k not in C: C[k]=np.load(f"{R}{arm}/{n}.npz")[key].astype(float)
    return C[k]
W=[f"walk_s{s}_end" for s in range(1,6)]; I=[f"iid_s{s}_end" for s in range(1,16)]
def m(arm,task,fits,rung="linear"):
    key=f"{task}|{rung}"; y=p["labels|"+task][p["pos|"+task]].astype(int); w=np.ones(len(y))
    g=lambda ns: np.stack([corr(arm,n,key)[fits].mean(0) for n in ns])
    A,B,F=g(W),g(I),g(["floor"])[0]; fw,fi=flips(A,y,w),flips(B,y,w)
    tw=max(bal(A,y,w).var(ddof=1),fw); ti=max(bal(B,y,w).var(ddof=1),fi)
    s1=max(bvar(A.mean(0)-F,y,w)-fw/5,0); s2=max(bvar(A.mean(0)-B.mean(0),y,w)-fw/5-fi/15,0)
    return 100*mdd(s1,[tw]),100*mdd(s2,[tw,ti])
print("detectable effect of accuracy, points: fit 0 | mean over single fits (range) | ten fits averaged")
for rung in ("linear","knn"):
  for arm in ("dino_simsiam","mae_je"):
    for task in TASKS:
        one=np.array([m(arm,task,[f],rung) for f in range(10)]); ten=m(arm,task,list(range(10)),rung)
        for c,n in enumerate(("gain","walk-iid")): print(f"  {rung:7s}{arm:13s}{task[:8]:9s}{n:9s} {one[0,c]:.2f} | {one[:,c].mean():.2f} ({one[:,c].min():.2f}-{one[:,c].max():.2f}) | {ten[c]:.2f}")
# the natural loss, per fit
y=p["labels|scene"][p["pos|scene"]].astype(int); day=p["stratum"][p["pos|scene"]]==0
from itertools import combinations
rng=np.random.default_rng(0)
def nat(arm,task,rung,fits,mask,yy):
    key=f"{task}|{rung}"; a=np.array([bal1(corr(arm,n,key)[fits].mean(0)[mask],yy[mask]) for n in W]); b=np.array([bal1(corr(arm,n,key)[fits].mean(0)[mask],yy[mask]) for n in I])
    d=a.mean()-b.mean(); z=np.r_[a,b]; idx=np.array(list(combinations(range(20),5))); s=z[idx].sum(1); nd=s/5-(z.sum()-s)/15
    x=np.stack([corr(arm,n,key)[fits].mean(0)[mask] for n in W]); q=np.stack([corr(arm,n,key)[fits].mean(0)[mask] for n in I]); w=np.ones(mask.sum()); yk=yy[mask]
    fw,fi=flips(x,yk,w),flips(q,yk,w); tw=max(a.var(ddof=1),fw)/5; ti=max(b.var(ddof=1),fi)/15; sh=max(bvar(x.mean(0)-q.mean(0),yk,w)-fw/5-fi/15,0)
    v=sh+tw+ti; df=v**2/(tw**2/4+ti**2/14); return 100*d,(np.abs(nd)>=abs(d)-1e-12).mean(),2*stats.t.sf(abs(d)/np.sqrt(v),df)
print("natural loss (MAE-init JE, daytime scene linear, end): points, seed-permutation p, count-once p")
for f in range(10): print("  fit",f,"%.2f  %.4f  %.4f"%nat("mae_je","scene","linear",[f],day,y))
print("  ten averaged  %.2f  %.4f  %.4f"%nat("mae_je","scene","linear",list(range(10)),day,y))
print("  nine others   %.2f  %.4f  %.4f"%nat("mae_je","scene","linear",list(range(1,10)),day,y))
