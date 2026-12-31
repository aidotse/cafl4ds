"""Which part of DINO's step gives NaN in bf16 on the card? The whole step in bf16, then with single parts kept in fp32."""
import sys, torch
import habana_frameworks.torch.core as htcore  # noqa: F401
sys.path[:0]=['/workspace','/workspace/scripts']
from hydra import initialize_config_dir, compose
import measure_cost as M, cafl4ds.ssl.dino as D
import torch.nn.functional as RealF
def fp32(f):
    def g(*a,**k):
        with torch.autocast('hpu',enabled=False): return f(*[t.float() if torch.is_tensor(t) and t.is_floating_point() else t for t in a],**k)
    return g
class FP:  # the loss's two softmaxes in fp32
    softmax=staticmethod(fp32(RealF.softmax)); log_softmax=staticmethod(fp32(RealF.log_softmax))
    def __getattr__(self,n): return getattr(RealF,n)
def views32(f):
    def g(x):
        with torch.autocast('hpu',enabled=False): return f(x.float())
    return g
torch.manual_seed(0); x=torch.rand(8,3,224,224)
for keep in ((),('loss',),('crops',),('heads',),('loss','crops'),('loss','crops','heads'),('ALL',)):
    with initialize_config_dir('/workspace/cafl4ds/configs',version_base=None): c=compose('cost',overrides=['device=hpu','cost.arm=dino','cost.saver=none','encoder.input_size=[224,224]','encoder=vit_b16_dino','backbone=dino'])
    m=M.build_arm(c).method; m.train(); D.F=FP() if 'loss' in keep else RealF
    if 'crops' in keep: m.crops.forward=views32(m.crops.forward)
    if 'heads' in keep:
        for h in (m.student_head,m.teacher_head): h.bottleneck=views32(h.bottleneck); h.prototypes=views32(h.prototypes)
    seen=[]
    def hook(n):
        def f(_m,_i,o):
            o=o if torch.is_tensor(o) else (o[0] if isinstance(o,(list,tuple)) else None)
            if o is not None and not seen and not bool(torch.isfinite(o).all().cpu()): seen.append(n)
        return f
    hs=[k.register_forward_hook(hook(n)) for n,k in m.named_modules() if n]
    try:
        with torch.autocast('hpu',dtype=torch.bfloat16,enabled='ALL' not in keep): loss=m.training_step(x.to('hpu'))
        loss.backward(); g=sum(float((p.grad.float()**2).sum()) for p in m.parameters() if p.grad is not None)**.5
        print('BF16 fp32 for',keep or 'nothing','| loss %.4f grad %.4f'%(float(loss),g),'| first non-finite module output:',seen[:1] or 'none',flush=True)
    except Exception as err: print('BF16 fp32 for',keep,'ERROR',type(err).__name__,str(err)[:200],flush=True)
    D.F=RealF
