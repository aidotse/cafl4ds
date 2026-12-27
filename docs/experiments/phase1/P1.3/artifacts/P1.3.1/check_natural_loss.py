"""P1.3.1, Question 1: MAE-init JE natural loss on ten probe fits, sharing no code with cafl4ds. Writes q1_natural_loss.json."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; sys.argv=["x"]
src=open(HERE + "check_fits.py").read(); i=src.index('print("detectable'); j=src.index("# the natural loss, per fit"); k=src.index('print("natural loss'); exec(src[:i]+src[j:k])
import glob
c0=corr
def corr(arm,n,key):
    k=(arm,n,key)
    if k not in C:
        d=arm if glob.glob(f"{R}{arm}/{n}.npz") else arm+"_iid_mid"; C[k]=np.load(f"{R}{d}/{n}.npz")[key].astype(float)
    return C[k]
from math import comb
OUT = {}
for step in ("t00846","t01269","end"):
    W=[f"walk_s{s}_{step}" for s in range(1,6)]; I=[f"iid_s{s}_{step}" for s in range(6,16)]
    def nat2(fits,mask):
        key="scene|linear"; x=np.stack([corr("mae_je",n,key)[fits].mean(0)[mask] for n in W]); q=np.stack([corr("mae_je",n,key)[fits].mean(0)[mask] for n in I]); yk=y[mask]; w=np.ones(mask.sum())
        a,b=bal1(x,yk),bal1(q,yk); d=a.mean()-b.mean(); z=np.r_[a,b]; idx=np.array(list(combinations(range(15),5))); s=z[idx].sum(1); nd=s/5-(z.sum()-s)/10
        fw,fi=flips(x,yk,w),flips(q,yk,w); tw=max(a.var(ddof=1),fw)/5; ti=max(b.var(ddof=1),fi)/10; sh=max(bvar(x.mean(0)-q.mean(0),yk,w)-fw/5-fi/10,0); v=sh+tw+ti; df=v**2/(tw**2/4+ti**2/9)
        return 100*d,(np.abs(nd)>=abs(d)-1e-12).mean(),2*stats.t.sf(abs(d)/np.sqrt(v),df)
    per=[nat2([f],day) for f in range(10)]; t=nat2(list(range(10)),day)
    row = lambda v: {"points": round(float(v[0]), 3), "p_permutation": round(float(v[1]), 4), "p_count_once": round(float(v[2]), 4)}
    OUT[step] = {"per_fit": [row(x) for x in per], "ten_fits": row(t)}
import json
with open(HERE + "q1_natural_loss.json", "w") as f:
    json.dump({"what": "MAE-init JE, daytime scene, linear rung: five walks minus ten IID drives (seeds 6-15), in points of balanced accuracy, per probe-fit subsample and on ten averaged", **OUT}, f, indent=2)
    f.write("\n")
