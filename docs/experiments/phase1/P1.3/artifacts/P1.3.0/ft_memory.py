"""Does a fine-tune at 384 px fit above batch 32? The project's own fine-tune, 25 steps on noise images; two classes, so that the batch is exact."""
import torch, time
import habana_frameworks.torch.core as htcore, habana_frameworks.torch.hpu as hpu  # noqa: F401
from cafl4ds import adaptation
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
W='/mnt/pr_2018_scaleout_workdir/cafl4ds/data/weights/dino_vitbase16_pretrain.pth'
x=torch.randint(0,256,(256,3,384,384),dtype=torch.uint8); y=torch.arange(256)%2
for bs in (32,64,128):
    e=MAEPretrainedViTEncoder(state_dict_path=W,img_size=224,patch_size=16,embed_dim=768,depth=12,num_heads=12,mlp_ratio=4.0,input_size=384); torch.hpu.reset_peak_memory_stats(); t=time.time()
    try: adaptation.fine_tune_predict(e,x,y,x[:8],adaptation.FineTuneRecipe(lr=1e-5,steps=25,batch_size=bs),seed=0,device='hpu'); r='RAN'
    except RuntimeError as err: r='FAILED '+str(err).replace('\n',' ')[:160]
    s=torch.hpu.memory_stats(); print('FTMEM batch',bs,r,'peak %.1f GB of %.1f'%(s['MaxInUse']/1e9,s['Limit']/1e9),'%.0f s'%(time.time()-t),flush=True)
