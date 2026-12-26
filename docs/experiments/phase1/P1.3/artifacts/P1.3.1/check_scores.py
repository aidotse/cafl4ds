"""Independent check of P1.3.1 Question 1: shares no code with the repo's analysis. Fit 0, mean readout, all val frames."""
import numpy as np, itertools, sys, json
from scipy import stats, optimize
R="/home/mauricio/projects/cafl4ds/outputs/p131/q1/"
DOSE={"dino_simsiam":["noise0p5","noise0p65","noise0p75","noise0p875"],"mae_je":["noise0p3","noise0p4","noise0p5","noise0p65"],
      "dino_dino":["noise0p3","noise0p5","noise0p65","noise0p75"],"mae":["noise0p4","noise0p5","noise0p65","noise0p875"]}
TASKS=["scene","presence_cell:traffic light"]; RUNGS=["knn","linear"]; SC=["acc","brier","ll"]
QN=(np.arange(400)+.5)/400
p=np.load(R+"dino_simsiam/pool.npz",allow_pickle=True)
if len(sys.argv)>1: print({k:(p[k].shape,p[k].dtype) for k in p.files}); sys.exit()
def load(arm,name,key,fit=0):
    c=np.load(f"{R}{arm}/{name}.npz")[key][fit].astype(float); P=np.load(f"{R}{arm}/{name}.proba.npz")[key][fit].astype(float)
    return c,P
def scores(c,P,y):
    n=np.arange(len(y)); br=(P**2).sum(1)-2*P[n,y]+1
    return np.stack([c,-br,np.log(np.clip(P[n,y],1e-6,1))])
def bal(x,y,w):  # weighted class-balanced mean over last axis
    return np.mean([ (x[...,y==c]*w[y==c]).sum(-1)/w[y==c].sum() for c in np.unique(y)],axis=0)
def bvar(x,y,w,ddof=1):  # variance of balanced mean of per-frame values
    out=0;K=len(np.unique(y))
    for c in np.unique(y):
        m=y==c; n=w[m].sum(); mu=(x[m]*w[m]).sum()/n; out+=((w[m]*(x[m]-mu)**2).sum()/(n-ddof))/n/K**2
    return out
def flips(X,y,w):
    v=X.var(0,ddof=1);K=len(np.unique(y)); return sum((v[y==c]*w[y==c]).sum()/w[y==c].sum()**2 for c in np.unique(y))/K**2
def mdd(shared,arms,n=5):
    v=shared+sum(a/n for a in arms); df=min(v**2/max(sum((a/n)**2/(n-1) for a in arms),1e-300),1e6); tc=stats.t.ppf(.975,df)
    q=tc*np.sqrt(stats.chi2.ppf(QN,df)/df)
    f=lambda d: np.mean(stats.norm.sf(q-d)+stats.norm.cdf(-q-d))-.8
    return optimize.brentq(f,.5,30)*np.sqrt(v)
def sens(D,y,w,di,wi,ii,doses):
    """[score, contrast*dose] sensitivities on image weights w and drive subsets"""
    out=[]
    for k in range(3):
        W=D["walk"][k][wi]; I=D["iid"][k][ii]; F=D["floor"][k]
        fw,fi=flips(W,y,w),flips(I,y,w); tw=max(bal(W,y,w).var(ddof=1),fw); ti=max(bal(I,y,w).var(ddof=1),fi)
        s1=max(bvar(W.mean(0)-F,y,w)-fw/len(W),0); s2=max(bvar(W.mean(0)-I.mean(0),y,w)-fw/len(W)-fi/len(I),0)
        m=[mdd(s1,[tw]),mdd(s2,[tw,ti])]
        sig=[bal((D["twin"][k][di]-D["dmg"][k][d][di]).mean(0),y,w) for d in doses]
        out.append([s/x for x in m for s in sig])
    return np.array(out)
res={}
cache={}
def get(arm,task,rung):
    key=f"{task}|{rung}"; y=None
    raw={n:load(arm,n,key) for n in ["floor"]+[f"walk_s{s}_end" for s in range(1,6)]+[f"iid_s{s}_end" for s in range(1,16)]+[f"dmg_{d}_s{s}_t00846" for d in ["dose0"]+DOSE[arm] for s in (1,2,3)]}
    y=p["labels|"+task][p["pos|"+task]].astype(int)
    assert all(len(c)==len(y) for c,_ in raw.values()) and all(np.array_equal(np.load(R+arm+"/pool.npz")[k],p[k]) for k in p.files)
    keep=y>=0; S={n:scores(c[keep],P[keep],y[keep]) for n,(c,P) in raw.items()}; y=y[keep]
    g=lambda names: np.stack([S[n] for n in names],1)
    return dict(floor=S["floor"],walk=g([f"walk_s{s}_end" for s in range(1,6)]),iid=g([f"iid_s{s}_end" for s in range(1,16)]),
        twin=g([f"dmg_dose0_s{s}_t00846" for s in (1,2,3)]),dmg=np.stack([g([f"dmg_{d}_s{s}_t00846" for s in (1,2,3)]) for d in DOSE[arm]],1)),y
if __name__=="__main__":
    rng=np.random.default_rng(1); G=40
    for rung in RUNGS:
        logs=[];jk={"img":[],"dmg":[],"walk":[],"iid":[]}
        for arm in ("dino_simsiam","mae_je","dino_dino","mae"):
            for task in TASKS:
                D,y=get(arm,task,rung); n=len(y); one=np.ones(n); A=(np.arange(3),np.arange(5),np.arange(15))
                s4=sens(D,y,one,*A,range(4)); base=s4.reshape(3,2,4)
                print(rung,arm,task[:8],"acc loss pts",np.round([100*bal((D["twin"][0]-D["dmg"][0][d]).mean(0),y,one) for d in range(4)],1),
                      "| rel brier",np.round(base[1]/base[0],2).tolist(),"| rel ll",np.round(base[2]/base[0],2).tolist())
                if arm not in ("dino_simsiam","mae_je"): continue
                L=lambda s: np.log(np.maximum(s[1:],1e-9)/np.maximum(s[:1],1e-9))
                L0=L(sens(D,y,one,*A,(0,1))); logs.append(L0.mean(1))
                g=rng.permutation(n)%G; J=np.stack([L(sens(D,y,(g!=i)*1.,*A,(0,1))).mean(1) for i in range(G)]); jk["img"].append((G-1)/G*((J-J.mean(0))**2).sum(0))
                for nm,pos,N in (("dmg",0,3),("walk",1,5),("iid",2,15)):
                    JJ=[]
                    for i in range(N):
                        B=list(A); B[pos]=np.delete(B[pos],i); JJ.append(L(sens(D,y,one,*B,(0,1))).mean(1))
                    JJ=np.stack(JJ); jk[nm].append((N-1)/N*((JJ-JJ.mean(0))**2).sum(0))
        m=np.mean(logs,0); v={k:np.sum(x,0)/len(logs)**2 for k,x in jk.items()}; se=np.sqrt(sum(v.values()))
        for i,sc in enumerate(("brier","log-loss")):
            print(f"== {rung} {sc}: average {np.exp(m[i]):.3f}, rough 95% [{np.exp(m[i]-2.2*se[i]):.2f}, {np.exp(m[i]+2.2*se[i]):.2f}]  parts",{k:round(float(np.sqrt(x[i])),3) for k,x in v.items()})
