"""Exploratory, after the data: does the log-loss's edge survive when each probe's confidence is recalibrated?"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; sys.argv=["x"]
src=open(HERE + "check_scores.py").read().split('if __name__')[0]; exec(src)
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(0)
def recal(P,y,half):
    L=np.log(np.clip(P,1e-6,1)); out=np.empty_like(P); w=np.zeros(len(y))
    for c in np.unique(y): w[y==c]=1/(y==c).sum()
    Ts=[]
    for a,b in ((half,~half),(~half,half)):
        def nll(lt): z=L[a]/np.exp(lt); z-=np.logaddexp.reduce(z,1,keepdims=True); return -(w[a]*z[np.arange(a.sum()),y[a]]).sum()
        T=np.exp(minimize_scalar(nll,bounds=(-2,4),method="bounded").x); z=L[b]/T; out[b]=np.exp(z-np.logaddexp.reduce(z,1,keepdims=True)); Ts.append(T)
    return out,np.mean(Ts)
key_r="linear"
for arm in ("dino_simsiam","mae_je","dino_dino","mae"):
    for task in TASKS:
        y=p["labels|"+task][p["pos|"+task]].astype(int); half=rng.random(len(y))<.5; Tm={}
        names=["floor"]+[f"walk_s{s}_end" for s in range(1,6)]+[f"iid_s{s}_end" for s in range(1,16)]+[f"dmg_{d}_s{s}_t00846" for d in ["dose0"]+DOSE[arm] for s in (1,2,3)]
        S={}
        for n in names:
            c,P=load(arm,n,f"{task}|{key_r}"); Q,Tm[n]=recal(P,y,half); a=scores(c,P,y); b=scores(c,Q,y); S[n]=(a,np.stack([a[0],b[1],b[2]]))
        for lab,ix in (("raw",0),("recalibrated",1)):
            g=lambda ns: np.stack([S[n][ix] for n in ns],1)
            D=dict(floor=S["floor"][ix],walk=g(names[1:6]),iid=g(names[6:21]),twin=g([f"dmg_dose0_s{s}_t00846" for s in (1,2,3)]),dmg=np.stack([g([f"dmg_{d}_s{s}_t00846" for s in (1,2,3)]) for d in DOSE[arm]],1))
            s=sens(D,y,np.ones(len(y)),np.arange(3),np.arange(5),np.arange(15),range(4)).reshape(3,2,4)
            print(f"{arm:13s}{task[:8]:9s}{lab:13s} rel brier {np.round(s[1]/s[0],2).tolist()} rel ll {np.round(s[2]/s[0],2).tolist()} | log-loss level floor {-S['floor'][ix][2].mean():.2f} twin {-D['twin'][2].mean():.2f} top dose {-D['dmg'][2][3].mean():.2f}")
        print("     temperature: floor %.2f twin %.2f doses %s"%(Tm["floor"],np.mean([Tm[f"dmg_dose0_s{s}_t00846"] for s in (1,2,3)]),np.round([np.mean([Tm[f"dmg_{d}_s{s}_t00846"] for s in (1,2,3)]) for d in DOSE[arm]],2)))
# natural loss: MAE-init JE, daytime scene, linear, walk minus IID
strat=p["stratum"][p["pos|scene"]]; y=p["labels|scene"][p["pos|scene"]].astype(int)
for v in np.unique(strat):
    m=strat==v; f=lambda n: scores(*load("mae_je",n,"scene|linear"),y)[:,m]; o=np.ones(m.sum())
    W=np.stack([f(f"walk_s{s}_end") for s in range(1,6)]); I=np.stack([f(f"iid_s{s}_end") for s in range(1,16)])
    dw=np.array([bal(x,y[m],o) for x in W]); di=np.array([bal(x,y[m],o) for x in I])
    print("stratum",v,"n",m.sum(),"walk-IID acc pts %.2f brier %.4f ll %.4f"%tuple((dw.mean(0)-di.mean(0))*[100,1,1]),"seed-t p",np.round(stats.ttest_ind(dw,di,equal_var=False).pvalue,3))
