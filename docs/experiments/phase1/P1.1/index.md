# P1.1 — learning to read degradation

Study-level summary of the P1.1 group (earn the right to read the loop): [P1.1.0](P1.1.0-summary.md) the
healthy-movement null, [P1.1.1](P1.1.1-summary.md) the reading protocol, [P1.1.2](P1.1.2-summary.md) the label-free lens
screen, [P1.1.3](P1.1.3-summary.md) the CKA drift deep dive, and [P1.1.4](P1.1.4-summary.md) the same tools rebuilt on
P1.3's setup. Detail lives in the substudy distillates linked here and, one level down, in the detail docs beside it
(`P1.1.{0,1,2,3,4}.md`).

## The value proposition

Phase 1 has to show that a self-supervised backbone, trained on a correlated stream of driving images, gets *worse*.
Correlated means the frames arrive in order, one driving condition after another. The catch is that every training run
moves the health instruments, healthy or not. A needle that moved is not evidence. P1.1 is the difference between "the
instruments moved" and "the backbone degraded". So before P1.3 and P1.4 can claim degradation, three things must exist.

- **A null.** How much does a healthy run move each instrument? Without it, no reading can be interpreted.
- **A rule for one run, with a referee.** A deployed monitor sees one drive, not a seed ensemble. It needs a rule to
    call an excursion, and a labelled accuracy channel of known power to say whether information was really lost.
- **A label-free reader.** A deployment has no labels. Without such a reader, degradation is seen only afterwards.

Both backbones start from the same MAE-pretrained ViT-B. MAE continues it with its own objective. The joint-embedding
backbone (JE) continues it with SimSiam, which makes JE a hybrid. A pure joint-embedding start (DINO) came later, in
P1.2.5.

**Two kinds of damage.** *Injected* damage is made on purpose, mid-drive. It is noise on the encoder's weights or
re-initialized blocks, at graded sizes, plus a knob that forces JE to collapse. It models no real failure. But its size
is known, so it can screen readers. *Natural* damage comes from training itself. Only two of P1.1's natural losses come
from the correlated stream, which is the effect Phase 1 is after. They are JE's walk at a higher learning rate, and
MAE-started JE forgetting daytime (P1.1.4). The others are a Phase-0 task switch and an MAE recipe that failed on BDD.

## Results

**Two label-side instruments, two roles.** The *referee* is P1.2's readout ladder (nearest-neighbour, linear probe and
short fine-tunes on held-out frames), read per driving regime on every saved checkpoint. It is expensive, and it judges
every degradation claim. The *canary* is a small labelled probe read live inside the drive. It is cheap and coarse. It
serves as an alarm, and needs only a modest upgrade (P1.3.1).

- **P1.1.0 — the null: a healthy drive is quiet, once it starts from a settled model.** A first, small model was still
    settling, and its "healthy movement" was that settling. From a pretrained ViT-B, warmed until its accuracy stops
    moving, a healthy drive barely moves anything. Against that null, correlation compresses JE's representation at no
    accuracy cost and leaves MAE essentially untouched at this horizon.
- **P1.1.1 — the rule works, and JE's compression is benign over a short drive.** A drive raises a false alarm about one
    time in ten per panel, a loose figure from fifteen healthy drives. The canary catches a sudden injected dent of ~6–8
    points and mostly misses one of ~3. Sizes in between were not tested. Slow forgetting, local to one regime, is
    likely harder to catch. The walk compresses JE's projector, a small head on top of the backbone. This undoes within
    ten steps of mixed data, so it reads as specialization, not collapse. A forced collapse of the same size, given the
    same pass, does not undo. A small dip in the backbone's rank (roughly, how many directions its features use) does
    not undo either. Over a full pass the walk does cost JE's nearest-neighbour read. Forced collapse also lowered the
    *backbone's* rank. But two other ways of collapsing the projector leave it in place, so projector and backbone are
    read as separate questions. One lead came with nothing injected: at a higher learning rate the walk itself costs JE
    accuracy. But the walk-specific part rests on one of three seeds.
- **P1.1.2 — one label-free MAE signal survives: CKA drift.** Every candidate was screened against injected damage of
    known size, and against re-initializing the top blocks, which moves the weights at no accuracy cost. Only CKA drift
    passes both. It measures how far the representation has moved from a certified start. It detects change, not
    quality. And at the output it also fires on healthy correlated drives.
- **P1.1.3 — natural forgetting is visible, in the middle of the network.** Three smarter ways of reading the output
    fall short. But Phase 0's one reliable MAE forgetting event, a task switch without replay, was re-run with saved
    models. The forgetting run drifts more than its healthy twin in the middle blocks, on every seed. At the output, the
    two cannot be told apart. A deployed monitor must read against healthy runs' bands, not a twin. Read that way, those
    blocks catch most forgetting runs, also when chosen without the run being scored. This rests on only five pairs.
- **P1.1.4 — the tools, rebuilt where P1.3 runs.** P1.2, run in parallel to this study, moved P1.3 to longer passes, new
    recipes, a DINO start, and forgetting read on the JE backbones. So P1.1's method was re-run there, on four arms.
    Every arm's label-side readers hold their false-alarm bars. A label-free reader passes on MAE and, provisionally, on
    DINO continued with its own objective. Neither has a surviving specificity control, one that shows a fire means lost
    information. On the JE arms no label-free reader passes, because a healthy walk moves them as far as injected
    damage. The label (the rule that turns a drive's alarms into a verdict) keeps geometry, information and trainability
    apart, and the verdicts barely depend on which label rule is chosen. A fine-tuning drop alone is a separate
    trainability signal: one healthy drive lost fine-tuning accuracy with its information intact.

**The gate P1.3 inherits.** P1.3 reads degradation on an arm, any of its four, only once both conditions hold:

1. The arm's label-side panels pass P1.1.4's false-alarm bars on the recipe P1.3 actually reads, re-fitted after
    retuning on its own shuffled controls (10 calibration seeds, 5 fresh).
1. The arm's per-regime and breadth held-out pools are sized from P1.1.4's power reads, with the 2-point past-regime
    target pre-registered.

A label-free reader is not part of the gate. P1.3 reads degradation through labels on every arm, and a passing
label-free reader adds a channel, not a replacement. On the JE arms, labels are the only channel until P1.6 builds one.

**Where this leaves Phase 1: everything sits at the edge of resolution.** Adapting gains about 2–4 points over the
frozen start (P1.2). The first natural forgetting the referee confirms on P1.3's setup is smaller. Once daytime is
behind the stream, the MAE-started hybrid's walk sits 1.4–1.8 points below its shuffled control on daytime scenes.
Averaged over ten probe fits, that is 0.8–1.3 points, and clear only before the end of the pass
([P1.3.1](../P1.3/P1.3.1.md#result-the-natural-loss)). And the referee resolves about 2 points, on its best rung and
largest slices. So after one pass at this horizon (frame count), gain, loss and resolution are the same size. One pass
cannot separate a real loss from noise. Pulling them apart is P1.3's job, through a longer horizon, dense checkpoints,
and held-out pools sized to the target in advance.

**What else P1.3, P1.4 and P1.6 inherit.**

- *Calibrations bind their setup.* P1.1.0–P1.1.3's numbers did not survive P1.2's change of recipe, start and horizon.
    Whenever a later study changes the setup, what it leans on is re-run there, or carried as provisional.
- *MAE (P1.3's plasticity arm):* CKA drift in blocks 4–11, read against a matched control and as the candidate
    single-drive alarm, scored out of sample on P1.3's drives (per-block features; mask two readings after a reset).
    Healthy drives test only its false alarms. Its sensitivity there needs a natural MAE loss, from an ablation;
    otherwise it stays untested.
- *JE collapse (P1.4):* the projector suite calls collapse. Backbone rank is read beside it, to ask whether collapse has
    reached the encoder. P1.4 runs the collapse knobs as an ablation on P1.3's JE arms, against the referee, and
    re-tests the higher-lr walk per seed.
- *The label-free channel (P1.6):* a JE reader scored against the walk's own healthy spread rather than the shuffled
    control, and specificity anchors for MAE's and DINO-init DINO's passing readers, prototyped on P1.3's checkpoints.
- *The label (P1.3.1):* frozen before P1.3's data, with `trainability` beside it and a size floor in points. P1.3.1 also
    weighs letting the referee decide which damage branches count as damaged.

**The limits.** P1.1.0–P1.1.3's drives are short. Every MAE reading there carries the undersized decoder that P1.2.2
found. The readers were screened on injected damage, one shallow Phase-0 forgetting event, and one natural MAE failure
on BDD that a recipe change confounds. No label-free reader yet has a specificity check that survived. A few of P1.1.4's
rules were settled after the results, each reported beside its alternatives.

## The one-line takeaway

We can now read a drive on the setup P1.3 runs. We have a quiet null, a single-drive rule, a held-out referee sized to
the losses that matter, and a label the referee upholds. Label-free readers exist on MAE and, provisionally, DINO-init
DINO, both still without a specificity anchor. But for the joint-embedding backbones, where P1.3 reads forgetting, only
labels can call it yet.
