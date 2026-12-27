"""Independent check: which random numbers do MAE's masks get on the card, per seed, before and after the first health reading?"""
import sys, torch
sys.path.insert(0, "/workspace")
import habana_frameworks.torch as ht  # noqa: F401
from hydra import compose, initialize_config_dir
from scripts.run_deploy_harness import _live_method
from hydra.utils import instantiate
from cafl4ds.data.streams import StreamBatch  # noqa: F401
with initialize_config_dir("/workspace/cafl4ds/configs", version_base=None):
    c = compose("deploy", overrides=["backbone=mae", "data=attr_synthetic", "device=hpu", "img_size=32", "eval_every=1"])
src = instantiate(c.data); out = {}
for seed in (1, 2):
    c.seed = seed; torch.manual_seed(seed); m = _live_method(c).to("hpu"); s = instantiate(c.stream, source=src); mon = instantiate(c.monitor, eval_sets=s.eval_sets)
    x = next(iter(s)).images.to("hpu"); r = []
    for k in range(3):
        _, mask, _ = m.encoder.forward_encoder(x[:8], mask_ratio=0.75); r.append(mask.cpu()); cpu = torch.rand(3)
        if k == 0: mon.measure(m, 0)
    out[seed] = r
for k, w in enumerate(("before the first health reading", "1st batch after it", "2nd batch after it")): print("MASKS", w, "| seeds 1 and 2 identical:", torch.equal(out[1][k], out[2][k]))
