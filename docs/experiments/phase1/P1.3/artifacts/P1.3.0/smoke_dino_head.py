"""How flat DINO's head is on the long DINO-init DINO drive (P1.3.0, the smoke drives): the entropy of its outputs at saved checkpoints.

On 32 of BDD's val keyframes (224 px, one plain view, no crops), in nats, where ln 65,536 = 11.09 is an even output over all of them. *Target* is what
the student is trained towards: the teacher's output with the centre taken off, at the teacher's temperature. *Teacher without the centre* is the head
itself. Reads outputs/p130 and the share; run from the repo root, on CPU, about a minute. Writes smoke_dino_head.json beside itself."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from loguru import logger
from PIL import Image

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "scripts")]
import measure_cost  # noqa: E402

logger.remove()
torch.set_num_threads(4)
CHECKPOINTS = Path("outputs/p130/smoke_long/dino/checkpoints/s1")
VAL = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k/images/100k/val")

with initialize_config_dir(str(Path.cwd() / "cafl4ds/configs"), version_base=None):
    arm = ["cost.arm=dino", "cost.saver=none", "encoder.input_size=[224,224]", "encoder=vit_b16_dino", "backbone=dino"]
    method = measure_cost.build_arm(compose("cost", overrides=["device=cpu", *arm])).method.eval()
files = sorted(VAL.glob("*.jpg"))[::320][:32]
images = np.stack([np.asarray(Image.open(f).convert("RGB").resize((224, 224))) for f in files])
x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255


def entropy(logits: torch.Tensor, temperature: float) -> float:
    z = logits / temperature
    return round(float(-(z.softmax(-1) * z.log_softmax(-1)).sum(-1).mean()), 2)


rows = {}
for step in ("step00000", "step00800", "step07200", "step12000", "final"):
    method.load_state_dict(torch.load(CHECKPOINTS / f"{step}.pt", map_location="cpu", weights_only=False))
    with torch.no_grad():
        teacher = method.teacher_head(method._cls(method.encoder, x))
        student = method.student_head(method._cls(method.student, x))
    rows[step] = {
        "target": entropy(teacher - method.center, method.teacher_temp),
        "teacher_without_centre": entropy(teacher, method.teacher_temp),
        "student": entropy(student, method.student_temp),
    }
    print(step, rows[step], flush=True)
out = {"about": "entropy in nats, 32 val keyframes, one drive", "even_output": round(math.log(teacher.shape[1]), 2), "checkpoints": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
