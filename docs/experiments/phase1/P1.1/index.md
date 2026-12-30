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
backbone (JE) continues it with SimSiam, which makes JE a hybrid. The pure joint-embedding start (DINO) is P1.2.5's.

**Two kinds of damage.** *Injected* damage is made on purpose, mid-drive. It is noise on the encoder's weights or
re-initialized blocks, at graded sizes, plus a knob that forces JE to collapse. It models no real failure. But its size
is known, so it can screen readers. *Natural* damage comes from training itself. P1.1 confirms two natural losses: a
Phase-0 task switch, and an MAE recipe that failed on BDD. Neither comes from the correlated stream, which is the effect
Phase 1 is after. For that there is one lead, JE's walk at a higher learning rate. It is read on the live canary at one
fixed probe setting only, and the part that belongs to the walk rests mostly on one seed of three. Whether that walk
loses information is open.

## Results

**Two label-side instruments, two roles.** The *referee* is P1.2's readout ladder (nearest-neighbour, linear probe and
short fine-tunes on held-out frames), read per driving regime on every saved checkpoint. It is expensive, and it judges
every degradation claim. The *canary* is a small labelled probe read live inside the drive. It is cheap and coarse. It
serves as an alarm, and needs only a modest upgrade (P1.3.1). The two also fit their linear probe differently: the
canary at one fixed setting for every drive, the referee at a setting tuned to each encoder, with many fits averaged.

- **P1.1.0 — the null: a healthy drive is quiet, once it starts from a settled model.** A first, small model was still
    settling, and its "healthy movement" was that settling. From a pretrained ViT-B, warmed until its accuracy stops
    moving, a healthy drive barely moves anything. Against that null, correlation compresses JE's representation at no
    accuracy cost and leaves MAE essentially untouched at this horizon.
- **P1.1.1 — the rule works, and JE's compression is benign over a short drive.** A drive raises a false alarm about one
    time in ten per panel, a loose figure from fifteen healthy drives. The canary catches a sudden, mid-sized injected
    dent, and its pooled reads mostly miss a small one. Both are sized on its own linear read, at its one fixed setting.
    Sizes in between were not tested. Slow forgetting, local to one regime, is likely harder to catch. The walk
    compresses JE's projector, a small head on top of the backbone. This undoes within ten steps of mixed data, so it
    reads as specialization, not collapse. A forced collapse of the same size, given the same pass, does not undo. A
    small dip in the backbone's rank (roughly, how many directions its features use) does not undo either. Over a full
    pass the walk may cost JE's nearest-neighbour read: a lead in P1.2, not established. Forced collapse also lowered
    the *backbone's* rank. But on DINO's objective, one way of collapsing the projector leaves it in place. So the
    projector calls collapse, and the backbone, read beside it, says how far it got. One lead came with nothing
    injected: at a higher learning rate the walk costs JE more canary accuracy than the control does. The walk-specific
    part rests on one of three seeds. And it is read at the canary's fixed setting only: on the control, a tuned probe
    shows no clear loss at that rate.
- **P1.1.2 — one label-free MAE signal survives: CKA drift.** Every candidate was screened against injected damage of
    known size, and against re-initializing the top blocks, which moves the weights at no accuracy cost. Only CKA drift
    passes both. It measures how far the representation has moved from a certified start. It detects change, not
    quality. And at the output it also fires on healthy correlated drives.
- **P1.1.3 — natural forgetting is visible, in the middle of the network.** Three smarter ways of reading the output
    fall short. But Phase 0's one reliable MAE forgetting event, a task switch without replay, was re-run with saved
    models. The forgetting is there however the probe is set. The forgetting run drifts more than its healthy twin in
    the middle blocks, on every seed. At the output, the two cannot be told apart. A deployed monitor must read against
    healthy runs' bands, not a twin. Read that way, those blocks catch most forgetting runs, also when chosen without
    the run being scored. This rests on only five pairs.
- **P1.1.4 — the tools, rebuilt where P1.3 runs.** P1.3 runs longer passes, other recipes and a DINO start. Forgetting
    is read there on DINO-init SimSiam and MAE-init JE (*the JE arms* below), and on DINO-init DINO. So P1.1.4 applies
    P1.1's method there, on four arms. Every arm's label-side readers hold their false-alarm bars. A label-free reader
    passes on MAE and, provisionally, on DINO continued with its own objective. Neither has a surviving specificity
    control, one that shows a fire means lost information. On the JE arms no label-free reader passes, because a healthy
    walk already leaves the shuffled drives' bands. The label (the rule that turns a drive's alarms into a verdict)
    keeps geometry, information and trainability apart, and the verdicts barely depend on which label rule is chosen. A
    fine-tuning drop alone is a separate trainability signal: one healthy drive lost fine-tuning accuracy with its
    information intact. P1.1.4 also shows that a probe held at one setting for every encoder can make a loss: read that
    way, one arm's walk seems to forget daytime, and with a tuned probe it does not.

**The gate P1.3 inherits.** P1.3 reads degradation on an arm, any of its four, only once both conditions hold:

1. The arm's label-side panels pass P1.1.4's false-alarm bars on the recipe P1.3 actually reads, re-fitted after
    retuning on its own shuffled controls (10 calibration seeds, 5 fresh).
1. The arm's per-regime and breadth held-out pools are sized from P1.1.4's power reads, with the 2-point past-regime
    target pre-registered.

A label-free reader is not part of the gate. P1.3 reads degradation through labels on every arm, and a passing
label-free reader adds a channel, not a replacement. On the JE arms, labels are the only channel until P1.6 builds one.

**Where this leaves Phase 1: everything sits at the edge of resolution.** The clear gains of adapting over the frozen
start are small (P1.2). They are about as large as the smallest effect the referee resolves, on its best rung and
largest slices. And forgetting is established only on a task switch without replay (P1.1.3), not yet from a driving
stream on P1.3's setup. Once a driving regime is behind the stream, no arm's walk sits clearly below its shuffled
control on the referee's linear read ([P1.1.4](P1.1.4-summary.md)). That does not show there is no loss. One pass at
this horizon (frame count) cannot separate a small loss from noise. Pulling them apart is P1.3's job, through a longer
horizon, dense checkpoints, and held-out pools sized to the target in advance.

**What else P1.3, P1.4 and P1.6 inherit.**

- *Calibrations bind their setup.* P1.1.0–P1.1.3's numbers hold for their own recipe, start and horizon only. Whenever a
    later study changes the setup, what it leans on is re-run there, or carried as provisional.
- *MAE (P1.3's plasticity arm):* CKA drift in blocks 4–11, read against a matched control and as the candidate
    single-drive alarm, scored out of sample on P1.3's drives (per-block features; mask the first few readings after a
    reset). Healthy drives test only its false alarms. Its sensitivity there needs a natural MAE loss, from an ablation;
    otherwise it stays untested.
- *Collapse, on any arm whose objective has a projector (P1.3, P1.4):* the projector suite calls it, against the arm's
    own healthy walks. Backbone rank is read beside it, to say how far the collapse got. The referee says what it costs
    ([the method](P1.1.1.md#projector-compression-and-forced-collapse-part-on-the-backbone-on-one-knob)). P1.4 runs the
    collapse knobs as an ablation on P1.3's drives, against the referee. Its main candidate for a natural collapse is
    P1.3.0's long drive; the higher-lr walk is a weaker lead.
- *The label-free channel (P1.6):* a JE reader scored against the walk's own healthy spread rather than the shuffled
    control, and specificity anchors for MAE's and DINO-init DINO's passing readers, prototyped on P1.3's checkpoints.
    On MAE-init JE that route has a lead: read per block, every noise-damaged branch lies farther out than any healthy
    walk.
- *The label (P1.3.1):* frozen before P1.3's data, with `trainability` beside it and a size floor in points. P1.3.1 also
    weighs letting the referee decide which damage branches count as damaged.

**The limits.** P1.1.0–P1.1.3's drives are short. Every MAE reading there carries the undersized decoder that P1.2.2
found. In all five substudies MAE's seeds shared their random masks on the card, so MAE's healthy range may be drawn too
narrow ([P1.3.0](../P1.3/P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)). The readers were screened on injected
damage, one shallow Phase-0 forgetting event, and one natural MAE failure on BDD that a recipe change confounds. No
label-free reader yet has a specificity check that survived. A few of P1.1.4's rules were settled after the results,
each reported beside its alternatives.

## The one-line takeaway

We can read a drive on the setup P1.3 runs. We have a quiet null, a single-drive rule, a held-out referee sized to the
losses that matter, and a label the referee upholds. Label-free readers exist on MAE and, provisionally, DINO-init DINO,
both still without a specificity anchor. But on the JE arms, two of the three where P1.3 reads forgetting, only labels
can call it yet.
