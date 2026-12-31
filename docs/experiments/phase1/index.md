# Phase 1 — Degradation Envelope

This is the landing page for Phase 1: it states the goal, the methodology, the exit gate, and indexes the studies the
phase is composed of. Detail lives one level down, in the per-study docs linked from the [Studies](#studies) table.

## Goal (from the [project plan](../../project-plan/index.md#plan))

The relevant part of the project plan architecture is the following open loop, the complement of the project's
[closed loop](../../project-plan/index.md#scope). The forward pipeline (data → filter → backbone → monitor) and the
intrinsic **fast** edge (the filter scores against the current backbone) are live; the **slow** edge (monitor re-aims
selection) is left **open** — health is read out and logged, not fed back. Closing that edge is Phase 3's job.

```
data stream → [selection filter] → SSL backbone (adapts online) → [health monitor]
                   ▲   ▲                                                │
     fast edge ────┘   └ ─ ─ ─ ─ ─ ─ slow edge (monitor → filter) ─ ─ ─ ┘
   (model→filter)
```

**Why this phase is the hinge.** The project's contribution is a *live loop* — a selection filter feeds a
self-supervised backbone, and a health monitor watches the backbone and re-aims the filter — under one governing
discipline: *you cannot close a loop to correct a pathology you have not first shown exists*. That discipline is what
sequences the whole plan. Phase 0 **calibrates** the health instruments, but only on *deliberately-broken* models at toy
scale; Phase 1 **demonstrates the phenomenon** those instruments were built for; Phase 2 studies which selection
criterion wins under the resulting dynamics; Phase 3 finally **closes the loop**. So Phase 1 is the make-or-break pivot,
and everything downstream is conditional on it. The distinction that matters: calibration proved only that a lit match
trips the smoke detector; Phase 1 asks whether the house actually catches fire when a backbone lives on a real,
correlated stream. That makes this a question of **existence, not measurement**.

The concrete job is to **map the degradation envelope of the coupled streaming loop** — to show that running a
self-supervised backbone on a correlated, single-pass stream actually does something measurable to its representation,
and that adapting is worth protecting from it. Concretely, two existential legs, both read against the Phase-0 gates:

- **(a) Adaptation beats frozen.** An online-adapting backbone must beat the frozen-backbone floor (**B5**). If it does
    not, there is nothing to protect.
- **(b) Streaming induces measurable degradation.** A correlated diet must move the health trajectory in a way the
    calibrated instruments catch — and the per-mode positive control (**PC**) must still fire.

The outcome is a gate based on a `pass` result for each of the gates above:

- **Go** — on real data, adaptation beats frozen and the stream degrades it → proceed to Phase 2.
- **No-Go** — adaptation does not beat frozen, or no degradation survives stress → reframe the project to
    *selection-for-efficiency* and say so plainly.

A third question, **(c) whether the selection knob moves health**, opens Phase 2. Swapping a cheap selection filter must
measurably shift the trajectory, evidence that the fast (model→filter) edge is a real lever, not a passive readout. It
needs (b)'s outcome first: a knob can only be shown to move a degradation that has been shown to exist. And Phase 2 runs
the stock filters as baselines for its own, so one set of runs serves both. Its own Go / No-Go then decides whether a
coupling exists ([project plan](../../project-plan/index.md#implementation)).

## Executive Summary

*Placeholder — written once the runs land. It will read as the Phase-0 index's does: the honest verdict on whether the
degradation exists, which legs passed on which data/init, and the load-bearing caveats Phase 2 must carry.*

## Methodology

**Open loop only, with no filter.** Phase 1 builds the loop with its filter slot and *builds* the health monitor, but it
does **not** close the *slow* edge (monitor→filter re-aiming) — that is Phase 3. The base filter is held fixed at no
filter, so every frame the stream delivers trains the backbone. We are not yet designing or swapping filters; we are
asking whether the system this loop creates has pathologies worth correcting. Swapping stock filters (reservoir / dedup
/ loss) to see whether selection moves those pathologies, and with it the *fast* edge (the filter scoring frames against
the adapting backbone), opens Phase 2. See [novelty.md](../../project-plan/novelty.md) (N-A) for the coupling claim
Phase 1 prepares.

**Two modes, prioritized — not symmetric.** Phase 1 reads degradation on the two backbone families Phase 0 calibrated,
and the priority between them follows the evidence, not balance.

- **Stability–plasticity (primary, P1.3).** The loop exists to protect what adaptation adds. A backbone that gains
    nothing has little to forget, and is read for the other side of the trade-off instead — plasticity: with a longer
    horizon, or read regime by regime, does it adapt at all? Phase 0 left forgetting on MAE as its open question. P1.2
    found no clear gain on MAE. One small gain passed its gate, on MAE's weights continued with SimSiam's objective, and
    on DINO's weights two reads are leads. So P1.3 reads plasticity on MAE, and forgetting on three arms. Two are
    trained with SimSiam's objective, DINO-init SimSiam and MAE-init JE (*the JE arms* on this page). The third is
    DINO-init DINO, the best-supported lead on a strong start: it reads above its own frozen start on both gate tasks,
    but it has no gate, so its gain is not established. Its encoder goes still late in a pass, so a loss is harder to
    show there
    ([P1.1.4](P1.1/P1.1.4.md#4-dino-init-dinos-tight-numbers-come-from-its-encoder-going-still-not-from-a-sharper-referee)).
    Either way the question is how far the envelope must be pushed before degradation shows; whether **selection**
    moves it is Phase 2's opening test.
- **Collapse (secondary, P1.4).** Already well calibrated, so the job is to confirm it *shows up* under the diet. It
    reads P1.3's joint-embedding drives, so both modes come off the same runs, each with its own reader.

The other two calibrated modes are **carried, not primary vehicles**: instability is a training-recipe *choice* (below),
and MAE representation-*quality* has no label-free internal reader, so Phase 1 only *provisions* for it (a labelled
canary or a JE projector) rather than chasing it.

**Read movement against the gate, never in isolation.** Every run logs the positive control and the frozen floor B5
beside the live arms, because a Phase-0 lesson is load-bearing here: **a signal is only interpretable against its
gate**. This is Phase 1's hardest new problem — the loop's raw instrument *movement* cannot, by itself, tell genuine
degradation from benign reorganization (a healthy backbone reorganizing has, e.g., a U-shaped RankMe dip;
[P0.1.0](../phase0/P0.1/P0.1.0.md), [P0.2.1](../phase0/P0.2/P0.2.1.md)). Producing that discrimination — a
healthy-movement null plus a protocol for reading movement against it — is a **named deliverable (P1.1)**, not an
assumption the mode studies get to make.

**Two labelled instruments judge information loss.** The *canary* is a small, fixed set of labelled BDD frames, never
trained on. At every checkpoint inside the drive, kNN and a linear probe predict the frames' scene from the frozen
encoder's features ([P1.1.0](P1.1/P1.1.0.md#the-setup)). It is cheap and live, but coarse: an alarm. The *referee* is
the readout ladder (kNN, linear probe and short fine-tunes on held-out frames), read per driving regime on saved
checkpoints after the drive. It is expensive, and it judges every degradation claim ([P1.1.4](P1.1/P1.1.4.md)). A
deployment would have no such labels; Phase 1 uses them to judge the label-free instruments.

**Initialization is a factor, not a fixed choice.** A from-scratch backbone is the degradation-sensitive setting and the
natural home for the demonstration; a fully-pretrained one sits in a good basin, adapts gently, and can **mask**
collapse into a false negative. The two carry different senses of "degradation" — *failing to form* good features
(collapse) vs. *eroding* ones it already had (forgetting) — and both are worth eliciting, so init is swept, never
locked.

**The backbones, and why.** Phase 1 keeps Phase 0's two families, because the failure modes are family-specific:
collapse belongs to joint-embedding methods, shortcut-driven quality loss to MAE, and forgetting can hit either. At BDD
scale both need a pretrained ViT-B start, chosen in stages.

- **MAE is pure throughout**: MAE's pretrained weights, continued with MAE's own objective.
- **JE begins as a hybrid.** [P1.1.0](P1.1/P1.1.0.md) starts it from MAE's weights too, continued with SimSiam. The
    reasons are practical: the pipeline stays label-free end to end (the other ViT-B start on hand was
    ImageNet-supervised), and both families share one start. The cost is a confound: a JE gain could come from switching
    the objective rather than from the data. [P1.2.4](P1.2/P1.2.4.md)'s off-domain controls exist to test it.
- **A stronger JE start joins it in P1.3.** [P1.2.5](P1.2/P1.2.5.md) adapted DINO's weights two ways, and neither passed
    a gate. Continued with DINO's own objective, the pure joint-embedding option, they read above their own frozen start
    on both gate tasks, by a small margin. That arm has no gate, because its collapse control did not meet the bar fixed
    for it before the data. Continued with SimSiam, the gate is read at the learning rate the recipe grid chose, and is
    inconclusive; at a gentler rate both tasks read above the start. So both are leads, and P1.3 tests them on fresh
    seeds. SimSiam switches the objective again, so attribution controls stay part of the claim. DINO's own objective
    never had such a control, and gets one before any claim about driving data. P1.3 runs both beside the MAE-started
    hybrid and MAE, as four equal arms over a longer horizon.
- **Which side of the stability–plasticity trade-off each family carries** is set by P1.2's evidence, not in advance
    (see the first bullet of *Two modes* above).

**What Phase 1's own studies changed.** Rules every later study inherits; the evidence is in each study's docs.

- **B5 is the off-the-shelf encoder**, untouched by the domain. A frozen *well* has already trained offline on BDD, so
    it answers a different question (P1.2.0).
- **Settle fresh SSL heads on the frozen encoder before adapting.** Random heads distort a pretrained encoder, and the
    resulting dip looks like a cost of adaptation (P1.2.0).
- **Size MAE's decoder to the encoder.** An undersized decoder damages a pretrained encoder's last blocks (P1.2.2).
- **Measure a gain against two floors, each read at its best layer.** Against the adapted model's own frozen start (what
    adaptation adds; the gate), and against the best frozen off-the-shelf backbone (whether freezing a better model
    would do as well). The first is safe only for a competent start: any training improves a random or weakened one
    (P1.2.0, P1.2.4). A deployment that freezes an encoder chooses its readout layer for free, so the floor is read at
    its best layer, and every adapted encoder by the same out-of-sample rule: a small selection set chooses too noisily,
    so P1.2.4 and P1.2.5 cross-fit on val. The symmetric read, both sides at their best layer, is primary. The standard
    read, both sides at their outputs, is reported beside it, with the conservative bound (the floor at its in-sample
    best layer).
- **Tune the linear probe for every encoder.** A linear probe has one setting, its regularization. One shared value
    overfits a frozen encoder more than an adapted one, and counts the difference as a gain. So each encoder, task and
    layer gets its own, chosen inside the labelled frames the probe fits on
    ([P1.3.1](P1.3/P1.3.1.md#the-probes-regularization)).
- **Read geometry and information separately.** kNN reads the distances the selection filter uses; a linear probe reads
    whether the information survives. They can disagree, and by objective: DINO's own moves both, along with the scene
    fine-tunes, while SimSiam's can raise the linear probe and cost kNN (P1.2.1, P1.2.5). kNN is not a quality gate: a
    reorganized geometry can be benign (P1.1.1). It is read as the selection filter's input, judged by whether selection
    gets worse. A fine-tune reads information plus trainability, how good a starting point the weights are. P1.1.4's
    label combines them: a drive is `degradation` when the linear read drops, or when kNN drops and a fine-tune read
    drops with it; `geometry` when kNN drops alone; and a fine-tune drop alone, with the linear and kNN reads quiet, is
    a separate `trainability` flag, never degradation. Each drop is against the arm's healthy bands, not its frozen
    start: what adapting costs against the frozen start is leg (a)'s ladder (P1.1.4).
- **Read every rung at every checkpoint, not only at the drive's end.** On scene, under SimSiam's objective at gentle
    settings, kNN gains early and erodes through a pass's late phase, so a single end-of-drive number is fragile; the
    fine-tune rungs can rise and erode with it (P1.2.5). A fine-tune rung needs tens of label draws, scored draw-aware,
    before it can carry a bar (P1.2.2, P1.2.4).
- **Choose a recipe on more than one rung, and on more than one seed.** A rate chosen on the linear rung spends kNN and
    fine-tuning unseen. The fine-tuning protections earn their place: without them a drive loses scene information, and
    scene's kNN and fine-tunes with it. Quality is judged on the linear and fine-tune rungs, with kNN as a constraint.
    And one seed and three seeds ranked the same two rates in opposite orders, neither by a gap the selection set could
    resolve (P1.2.5).
- **Read MAE's label-free drift in the middle blocks**, not at the output, where natural forgetting does not show
    (P1.1.3).
- **When the setup moves, re-run on the new one; don't inherit.** A calibrated number binds the setup it was measured
    on: the recipe, the start, the horizon, the data split. P1.1.0 to P1.1.3 calibrate their readers on a setup P1.3
    does not run, so P1.1.4 calibrates them on P1.3's. Before a study leans on an earlier result, check that its setup
    still matches. If it does not, re-run the result on the current setup, or carry it as provisional and say so.
- **The software stack is part of the setup, and it changed after P1.2.** Every Gaudi run through P1.2 used the Ubuntu
    22.04 image (PyTorch 2.10). From P1.3 on, runs use the Ubuntu 24.04 image (PyTorch 2.13); the old image is retired
    and kept only for comparison work. The two give different numbers at the same seed and settings, so do not compare a
    P1.3+ number directly against a P1.2 one (or an earlier one). Re-run the earlier number on the current image first.
    The verdicts hold; the exact values belong to their image. Which image backs which results is listed in
    [Developing](../../developing.md#which-image-backs-which-results).
- **Pre-register a few primary contrasts per question, and correct within each.** A *family* is the set of tests a
    correction controls together, and the larger it is, the stricter the bar each test must clear. Two of P1.2.5's
    families held 148 and 288 reads, with p-values from a bootstrap of 4,000 resamples. At that size Holm's strictest
    step asks for a p below about 0.0003, and such a bootstrap cannot give one below about 0.0005. So no read in them
    could pass, whatever the data (P1.2.5). From P1.3 on, each question names its few primary contrasts before the data,
    as a clinical trial names its primary endpoints, and is corrected on its own. Every other read is reported as
    description, with its interval. The bootstrap draws enough resamples to reach each family's corrected level.
- **From P1.3 on, the count-once test decides whether an effect is real.** It measures each source of chance and adds it
    once, then widens the margin of error for having few drives. The bootstrap, which decided in P1.2, counts some
    sources more than once and others less, so it can be too cautious or too eager. It is still reported beside the test
    ([P1.3.0](P1.3/P1.3.0.md#the-count-once-test)).
- **Judge degradation on the referee, not the canary.** The referee is the readout ladder, read per regime on held-out
    frames at every checkpoint. The in-drive canary is a cheap live alarm, too coarse to judge: on a past regime it can
    read the walk more favourably than the referee does, and it does not read the fine-tune rungs (P1.1.4). So from P1.2
    on, P1.1.4's label is read on the referee. The same label on the canary is the live alarm.
- **Read collapse in three steps: the projector, the backbone, the referee.** This holds for every arm whose objective
    has a projector, SimSiam's and DINO's. *The projector calls it:* its RankMe and uniformity, against the arm's own
    healthy walks at the same learning rate. *The backbone says how far it got.* Its RankMe is read beside the projector
    at every reading. It can follow later, or not at all, so a quiet backbone does not cancel the projector's alarm.
    *The referee says what it costs.* Whether a collapsed projector on an intact encoder costs anything is P1.4's
    question. The canary is no arbiter of collapse
    ([P1.1.1](P1.1/P1.1.1.md#projector-compression-and-forced-collapse-part-on-the-backbone-on-one-knob)).

**What Phase 1 carries in from Phase 0.** The [handover to Phase 1](../phase0/index.md#handover-to-phase-1) is the
operative to-do list; the load-bearing items:

- *Collapse* — anchor the health read to a **fixed, independently-certified healthy reference**, not a co-trained
    "healthy" arm that would drift with the very signal being read; the *principle* ports even though Phase 0's toy
    anchor and its firing numbers do not. Expect the target corner (correlated × single-pass) to **thin the collapse
    suite** — possibly to a single marginal reader — so budget a second reader and re-establish the bar at scale
    ([P0.2](../phase0/P0.2/index.md)).
- *Forgetting (MAE)* — MAE **resists**, and no cheap lever made its forgetting permanent
    ([P0.3](../phase0/P0.3/index.md)). So the question is whether **selection** and a hard-enough envelope (correlation
    × long horizon) move it, not whether it forgets spontaneously. Two cautions come with it, both from the literature.
    The **LR schedule** is itself a forgetting confound (re-warming manufactures it independently of the diet; Beyond
    Cosine Decay, CoLLAs 2025), so pin and sweep it. And a **frozen probe can understate** MAE: its features are built
    to be fine-tuned, and show their quality there more than under a linear classifier (He et al. 2022, the MAE paper).
    So corroborate with a fine-tune probe, not kNN / linear alone.
- *Forgetting (joint-embedding)* — read it via representation **drift**, not the reused collapse geometry
    ([P0.6](../phase0/P0.6/index.md)).
- *Instability* — the grad-norm early warning is optimizer/loss-contingent (raw MSE + SGD); pick the training recipe
    with that tradeoff in view ([P0.4](../phase0/P0.4/index.md)).
- *Representation quality (MAE)* — is **not** readable label-free from MAE internals; provision a labelled canary or a
    joint-embedding projector ([P0.5](../phase0/P0.5/index.md)).

**The substrate ladder, and why STL-10 is only a smoke-test.** STL-10 earns its place solely as the engineering
smoke-test (P1.0): Phase 0 showed it can host collapse but *cannot* induce forgetting even under a deliberate control,
so reading dynamics off it would be a class-blocking artifact at best and impossible at worst. Prior art adds a second
reason: the **tunnel effect** is *amplified* by few-class, low-resolution data (Masarczyk 2023), so a rank drop on
STL-10 is especially likely to be benign compression rather than genuine degradation. The scientific claim rests on
BDD's real correlation; the mid rung between them exists to **de-risk BDD** — so that a null there reads as "no
degradation" rather than "underpowered / mis-configured" (see [risks.md](../../project-plan/risks.md),
synthetic-correlation artifact).

## Exit Gate

Phase 1 exits when the degradation envelope has been mapped **on real data (BDD100K)** and both legs are resolved either
way:

- **Go** requires both legs on real BDD correlation — (a) adaptation beats B5, (b) streaming induces instrument-caught
    degradation with the PC firing — demonstrated in at least the primary vehicle (forgetting) or, failing that, cleanly
    in the secondary (collapse); with the loop's apparatus smoke-test passed beforehand, the degradation **corroborated
    downstream** on the referee (a linear drop, or a kNN drop with a fine-tune drop beside it; not just a moved needle),
    and the init-dependence of the effect characterized (for leg (a), across start quality — pretrained starts of
    differing strength (P1.2) plus a lightly pretrained one (P1.5), from-scratch excluded; for the degradation legs,
    P1.5's init sweep). We look hardest at forgetting, on the backbone whose adaptation gains are worth protecting, but
    degradation that manifests as collapse still counts.
- **No-Go** is a legitimate exit: adaptation does not beat B5, or no degradation survives stress, and the project
    reframes to selection-for-efficiency (the reframe is recorded, not buried).

Whether the selection knob moves the degradation, leg (c), is Phase 2's opening test, with its own Go / No-Go
([Handover](#handover-to-phase-2)).

## Studies

The ordering below follows the scientific dependency: build the loop ([P1.0](P1.0/index.md)), earn the right to *read*
it ([P1.1](P1.1/index.md)) and the right to *continue* ([P1.2](P1.2/index.md), the existential floor), then run the two
prioritized mode-dynamics studies up their substrate ladders to BDD (P1.3 stability–plasticity, primary; P1.4 collapse,
secondary), with a cross-cutting regime-and-downstream check (P1.5). The health-monitor track (P1.6) runs in parallel
with P1.3 and into Phase 2. The two existential legs map to studies as: **(a) → P1.2**, re-established on P1.3's setup;
**(b) → read inside P1.3 / P1.4**, landing on BDD via each study's top rung. Leg (c), the selection knob, opens Phase 2.

| ID | Study / sub-study | What it establishes | Status |
| -- | -- | -- | -- |
| P1.0.0 | [Loop-integration harness](P1.0/P1.0.0-summary.md) `[engineering]` | Motivation: nothing else in Phase 1 runs without one *working open loop*. Wire the stream, the selection filter, the SSL backbone, and the health monitor into one loop, consolidating the scattered Phase-0 pieces — B5 measured only at run-end (run_loop.py `adaptation_report`), a separate positive-control script per mode each emitting its own `comparison.json` — into **one multi-arm harness** that co-logs the **live / PC / B5** arms into a single **canonical `comparison.json`** (the base schema is owned here; later studies extend it but can always fall back to it). This goes beyond P0.1.0's ~30-step harness (P0.1.0; stream + backbone + logged instruments) by adding the filter and the monitor as *components* and PC/B5 as loop-integrated baselines; it assembles the known streaming-SSL harness (Purushwalkam's continuous-SSL setup 2022; Memory Storyboard 2025) — the novelty is the coupling, not the substrate. Default to Phase-0's proven **sequential same-seed arms** (each a `StreamingLoop.run()`, reused untouched; B5 = a frozen, measured-only arm), aligned post-hoc on the shared step index. Prove it on the full 2×2 **C×I** STL-10 smoke — the rig runs, instruments move in the right *direction*, the PC fires, nothing NaNs, **no degradation numbers** — plus a **long-horizon** resampled-image run that stays finite with flat memory (the no-blow-up / no-leak check). | ✅ **Built** (full C×I STL-10 smoke green — rig runs, live reproduces P0.1.0, PC fires, B5 frozen, finite + flat-memory) |
| P1.0.1 | [Arm-alignment divergence (same-seed vs shared-iterator)](P1.0/P1.0.1-summary.md) `[analysis]` | Motivation: the sequential same-seed arms rest on an unverified assumption — that re-seeding each arm reconstructs a **bit-identical** stream and keeps the arms' trajectories aligned for the post-hoc `zip` (the alignment method every Phase-0 PC already inherits). Test it against a **shared-iterator co-stepped** harness (the oracle — provably identical data by construction): measure (1) per-step **data identity** and (2) **health-trajectory divergence**, attributing any drift to stream *construction* vs. *in-arm* RNG (augmentation, MAE masking, dropout, BatchNorm). Retroactively certifies the Phase-0 comparison method; the co-stepped harness is retained as an optional oracle mode. Owns a number (divergence magnitude) — which is *why* it is a sub-study, not folded into the number-free P1.0.0. | ✅ **Complete** (same-seed `zip` certified — rebuild bit-identical, matched trajectory zero, in-arm-RNG control sensitive; oracle retained as optional mode) |
| P1.0.2 | [Deployment-prototype de-risker harness](P1.0/P1.0.2-summary.md) `[engineering]` | Motivation: the smoke (P1.0.0) and its certificate (P1.0.1) prove the loop *runs* on toy data, but nothing yet de-risks the **real substrate** the exit gate stands on — STL-10 is a smoke-test by construction (can't induce forgetting, amplifies benign tunnel-effect rank drop), so a BDD null is only interpretable once the ingestion + diet + logging are proven to run and read sensibly. Build a **deployment prototype** that takes the certified open loop onto **BDD100K** (images, not video) with a *meaningful, configurable* learning diet (default: correlated `(timeofday, weather)` era blocks walking a `day·clear → day·rain → dusk → night` shift, long-tailed, single-pass — the real-attribute analogue of the synthetic `class_blocked` knob), a **config-selected backbone** (`backbone=mae\|je`, one per run — same seed rebuilds the same regime by P1.0.1's certificate, so no precarious co-step), **optional** PC/B5 gate arms, and **Phase-0-informed multivariate logging**: the full instrument vector each checkpoint, label-free *and* labelled-canary channels (labels allowed — no deployment constraint yet), every signal tagged with its Phase-0 calibrated status via a code trust-map registry stamped into the artifact. Compute-agnostic core (one `device` knob spans cpu/cuda/hpu; `img_size` downscales to fit memory), hardware only at the existing edges (`docker/gaudi.env.Dockerfile`, `run_gaudi_dev.sh`). Reads **no degradation** — a two-tier validation (anyone-can-run wiring check + our sanity-of-readings pass); the diet's scientific adequacy and every degradation read stay P1.1 / P1.3 / P1.4. Primary deliverable = the **config + promoted logged-signal corpus**; the pipeline is the means. New entry point `scripts/run_deploy_harness.py` + `deploy.yaml`. | ✅ **Complete — both tiers green on real BDD100K** (BDD substrate + configurable regime diet + config-selected backbone + warm-well step + seed-ensemble drive + trust-annotated multivariate corpus with a label-tagged leg map; Tier-A green on the synthetic wiring check — no dataset or accelerator, the whole loop runs on a plain CPU in seconds — Tier-B sanity-of-readings green on the BDD100K val split on a Gaudi2 HPU (for throughput — the drive runs on CPU too, just slower) — three promoted 5-seed ensembles (warm/cold JE, warm MAE) over the 17-leg walk across BDD's 18 driving regimes, all finite, RankMe in range, drift accumulating, scene-canary above chance) |
| P1.1.0 | [Healthy-movement null + canary probe power](P1.1/P1.1.0-summary.md) `[engineering + new runs]` | Motivation: the degradation test (does streaming degrade the backbone?) cannot be interpreted without a null. Phase 0 showed that a healthy backbone also moves the needles, for benign reasons. Runs the BDD regime walk beside a **matched IID control** (same pool and step count, only the order shuffled), with warm JE and MAE × 5 seeds, so any gap is down to correlation alone. Records each instrument's healthy seed spread, the canary's probe power, and the effect of the well having seen the drive's frames; the well is the warmed-up model a drive starts from. Ships the instrument fixes later studies need: a larger probe set, drift anchored to the well, a canary stratified by time of day, grad norm, and a checkpoint at every regime boundary. Closes on *deep wells*, a pretrained ViT-B warmed to its accuracy plateau, after the from-scratch tiny ViT could not learn the canary. | ✅ **Complete** (from a settled, competent well the healthy null is quiet; correlation compresses JE's projector while the canary stays flat → P1.1.1's target; MAE's walk ≈ IID; the canary resolves a few points; no large familiarity effect; leg checkpoints kept locally) |
| P1.1.1 | [Reading protocol — degradation vs. benign reorganization](P1.1/P1.1.1-summary.md) `[analysis + new runs]` | Motivation: a null says how much healthy movement to expect, not how to call one excursion. Turns P1.1.0's null into a **single-trajectory rule**: one drive read against healthy bands, as a deployed monitor would read it. The labelled canary is the arbiter of information loss. Validated both ways: quiet on fresh healthy seeds, and firing on **surgical, dose-controlled damage** (weight noise or re-initialized blocks) injected mid-drive into both walk and IID, on both backbones. That damage is MAE's first degradation of known size, and the screen for P1.1.2. JE collapse gets its own reference, a **warm collapse dial** on the same ViT-B, because a 3-class canary survives heavy rank loss. A **recovery pass** after each drive tests whether the walk's compression undoes. | ✅ **Complete** (false alarms ≲10% per panel, with a wide interval, and ~20% per drive over both panels; the canary calls a sudden injected dent of ~7–9 points of its own linear read, at C = 1, on both backbones, walk ≈ IID, with no healing within the drive; JE's projector compression reads as benign specialization at this horizon: it undoes within 10 IID steps, while a size-matched forced collapse keeps most of its gap (audit C6); a ~7–12% deficit in backbone RankMe does not undo; forced collapse cuts *backbone* RankMe by 38%, but a projector collapse on DINO's objective, centring off, leaves it in place (P1.2.5), so projector and backbone are read separately; an unplanned lead, with nothing injected: at a higher lr the walk costs JE twice the control's canary loss, at C = 1 only; its walk-specific excess rests on 1 of 3 seeds (P1.1.3), and whether the walk loses information is open → P1.4) |
| P1.1.2 | [Candidate label-free lenses — layer-wise CKA + intrinsic dimension](P1.1/P1.1.2-summary.md) `[engineering + analysis]` | Motivation: the scalar instruments say *that* the representation moved. They do not say *where* in the network, or whether the move is low-dimensional compression. Calibrate two candidate lenses against P1.1.0's null and P1.1.1's controls, held to the same bar as any suite member (fire on degradation, stay quiet on benign reorganization) — **here, not via a Phase-0 re-open**. **CKA** (checkpoint-to-reference similarity, Kornblith 2019), read **per transformer block** to localize drift. Carry its reliability caveat (Davari 2023): it is sensitive to outliers and function-preserving shifts, so use the debiased estimator plus a complementary metric such as Procrustes. **Intrinsic dimension**: a 260-model comparison finds it the most reliable single label-free downstream proxy (Arputharaj et al., TMLR 2026; estimator: IdEst, ICML 2026), though its reliability too is moderated by architecture/objective. Reuse an existing estimator implementation where one exists; otherwise re-implement (e.g. TwoNN / MLE) under an independent code audit. Widened to the **label-free MAE reader search**. Phase 0 left MAE with no label-free quality reader (P0.5), so a downstream MAE study has no cheap way to tell that training is going off the rails. P1.1.1's MAE damage branches log the full label-free vector, so every candidate (these lenses, plus the existing loss / drift / geometry signals) is screened against damage of known size there. The screen is necessary, not sufficient. A reader that tracks surgical damage may only detect scrambled weights (the P0.5.3 trap), so certification waits for a natural MAE failure (P1.3). Both stay **analysis lenses, not Go/No-Go gates**, until they earn promotion. Intrinsic dimension then feeds P1.5's downstream-corroboration panel. | ✅ **Complete** (of every lens and logged signal, only CKA drift against the well both tracks injected MAE damage *and* stays quiet on a re-init-top-4 control, which moves the weights at no canary cost; it is a detector of change from a certified anchor, not a quality reader; Phase 0's MAE readers fail again, this time for a named reason, as do Procrustes, intrinsic dimension and cosine drift; per-block lenses localize but add no extra detections on surgical damage (natural forgetting needs them, P1.1.3); no JE reader, since the signals that see JE damage also fire on the healthy walk; CKA drift also fires on most healthy MAE walks and was faint on Phase 0's natural forgetting → P1.1.3) |
| P1.1.3 | [CKA drift deep dive — information loss vs benign adaptation](P1.1/P1.1.3-summary.md) `[analysis + new runs]` | Motivation: P1.1.2 leaves CKA drift as the one label-free MAE signal that tracks damage without reading the lever. The catch: as a detector of change from a certified anchor, it cannot tell information loss from healthy adaptation. It fires on most healthy MAE walks and on optimizer restarts. And on the same ViT-B, Phase 0's natural forgetting barely moved it, even read on the old task's images (P0.3.9). Tests whether it can become a usable reader, and under what assumptions: drift read only on the regimes the walk has left behind (where forgetting lives), a null calibrated on healthy walks rather than IID drives, the size and duration of the optimizer-restart jolt, and JE's lr-1e-4 walk, a candidate natural degradation on BDD. Also re-runs P0.3.9's seed-stable natural MAE forgetting with saved states, read per block with the debiased estimator: does natural information loss show anywhere, or does CKA drift detect only gross damage? CKA drift is already usable *comparatively* (a run against a matched control), as P1.3 can read it. | ✅ **Complete** (at the output, none of the single-drive fixes passes: past-regime drift is no better than pooled, a walk-aware null swallows injected damage, and on JE's lr-1e-4 walk, where the canary reads a loss at C = 1, drift does not move, at the backbone or the projector, beyond the learning rate's own effect; the restart jolt is brief on MAE and absent on JE; but natural forgetting shows: in P0.3.9's task switch (Imagenette → CIFAR-100, no replay), re-run with saved states, the forgetting arm drifts more than its healthy twin in blocks 4–11 on 5/5 seeds, a gap invisible at the output Phase 0 read; read as a single-drive panel, those blocks pass the injected-damage screen on BDD with a wider margin than the output, and catch 4/5 forgetting arms against healthy (replay) bands instead of their twin (also with the blocks chosen leave-one-pair-out, on only five pairs; P1.3 scores the panel on new data); the fix was where to read, not how to calibrate → P1.3 reads CKA drift in the middle blocks; P1.1.4 reads the panel on P1.3's MAE recipe, where it passes its screens, but its sensitivity to a natural loss there is untested) |
| P1.1.4 | [The reading foundation for P1.3's setup](P1.1/P1.1.4-summary.md) `[engineering + analysis + new runs]` | Motivation: P1.1 calibrated its readers on a setup that P1.3 does not run (P1.1 audit, D1–D5). P1.3 must not read degradation with uncalibrated tools. Rebuilds them, with P1.1's method unchanged, on P1.3's four arms (DINO-init SimSiam, DINO-init DINO, MAE-init JE, the repaired MAE). The parts: the healthy null and single-drive bands per arm; damage of known size on each arm (injected weight noise), with a label-free reader screen on P1.3's JE arms; a natural MAE failure (P1.2.1's recipe losing to its frozen start) to test P1.1.3's middle-block reader; and the referee's power on past regimes, which sizes P1.3's held-out pools. Gates P1.3's degradation reads, per arm. | ✅\* **Complete** (qualified: the gate is delivered, the label-free reader only in part; every arm's label-side panels hold their false-alarm bars, so P1.3 reads degradation through labels on all four arms, judged by the val referee; the label is the simplest rule the referee upholds, and the verdicts barely depend on it; a fine-tune drop alone is flagged as `trainability`; the referee failed every re-init control that the coarser in-drive canary passed; no health-vector signal that could be screened passes on any arm; per block, CKA drift and the middle-block panel pass on the repaired MAE and fire on its natural failure, though partly by reading the recipe change (which of the two passes hangs on a rule settled after the results; at least one does under every reading); the middle panel also passes on DINO-init DINO, provisionally; neither pass has a specificity anchor; none passes on the JE arms, where the healthy walk leaves the IID bands; with many probe fits averaged, the linear rung resolves past-regime losses to about the 2-point target on both times of day the stream leaves (daytime and dawn/dusk), and none is established on any arm; breadth's 1 point needs up to a few times val's pool on three tasks, and far more on bus) |
| P1.2.0 | [The readout ladder and the frozen floor, read on P1.1's artifacts](P1.2/P1.2.0-summary.md) `[engineering + analysis]` | Motivation: P1.2's question — does a backbone that keeps learning beat the same backbone frozen? — needs a floor and a measuring stick. The floor (**B5**) is the off-the-shelf MAE ViT-B/16, untouched by BDD. It is not the harness's frozen *well*, the warmed-up model P1.1's drives start from, which has already trained offline on BDD. Builds a readout ladder, ordered by how much each rung trains (kNN → linear → few-shot fine-tune at 10 / 100 labels per class), with seed × image bootstrap intervals. Reads it on B5, a random ViT-B, P1.1's wells and drive checkpoints, on 14,000 BDD-*train* frames those models never saw. Two side checks: was continued training's familiar early dip caused by bolting random SSL heads onto the pretrained encoder (a head-settle scout)? And is there a readout task with more headroom than the scene label? A scout, not the gate. | ✅ **Complete** (training the heads first on the frozen encoder removes JE's early kNN dip and much of MAE's; the rest is most likely the undersized MAE decoder P1.2.2 found; at 224 px most objects are smaller than one patch, so a full-frame object task mostly restates the scene; scene itself has little room, since a linear probe on the frozen encoder already matches an untuned full fine-tune; so a traffic-light task balanced against scene and time of day ("cell-balanced"), which reads intersection context and has about 11 points of room, joins it as co-primary readout; the squash does not handicap B5; on P1.1's models B5 wins every MAE rung on scene, and the linear probe and fine-tune against JE too, a recipe effect, not a verdict) |
| P1.2.1 | [The gate read — online adaptation vs B5 over one pass](P1.2/P1.2.1-summary.md) `[engineering + new runs]` | Motivation: P1.1's drive is short and starts from a well already trained offline, so it cannot answer whether adapting beats freezing. Drives a pretrained ViT-B over one full pass of BDD *train* (~1,750 steps, every frame new). It starts from the off-the-shelf encoder with its SSL heads settled while frozen, so step 0 *is* B5 and any difference is online adaptation. Two backbones, JE (MAE's weights continued with a joint-embedding objective, a hybrid) and MAE, each run the correlated walk × 5 seeds plus a shuffled (IID) control × 3. Read on the untouched BDD *val*, with scene and traffic light co-primary. Bars fixed before data: PASS if the primary rung (JE linear, MAE few-shot fine-tune) beats B5 on either task; FAIL if every rung on both tasks rules out a 2-point gain. | ✅\* **Complete** (qualified: JE reads INCONCLUSIVE, neither a clear pass nor a clear fail; MAE fails: JE's linear probe reads traffic light about a point above B5, on its bar's edge, and scene two points below, at the output and at best layers; its 100-shot fine-tune effects are small and split the same way, both clear at 40 label draws; all on a fixed domain (val shares train's distribution); MAE loses on every scene rung, more than half of it within 100 steps, a FAIL that holds at 40 label draws → P1.2.2; against IID the walk costs JE's scene kNN, at every time of day in the point estimates, and its 10-shot fine-tune with it: `degradation` by P1.1.4's label's second route, a kNN drop with a fine-tune drop beside it (it holds at 40 label draws uncorrected, but no walk − IID contrast survives a correction for the many read, so it is a lead), at the output only: read per block, the kNN cost sits in the last blocks and is unresolved at the layer each arm would be read from, so the selection filter's layer decides whether it sees it; P1.2.4's recipe removes the night loss against B5, but under it P1.2.5's walk reads below IID on kNN again, a lead that P1.1.4's ten further shuffled drives do not confirm) |
| P1.2.2 | [Why does adapting MAE lose to the frozen floor? A recipe diagnosis](P1.2/P1.2.2-summary.md) `[engineering + analysis + new runs]` | Motivation: MAE failed the gate and was the backbone P1.3 planned to build on, so settle whether continued MAE training loses on this data, or the recipe does. One arm per suspect, one seed each: a zero-lr pipeline check (must reproduce B5 exactly), lr ⅓× / 3×, a warmup, fine-tuning "protections" that keep the early layers near their pretrained state (layer-wise lr decay, no weight decay on norms and biases), and the MAE paper's 512-d × 8 decoder in place of ours; plus per-block probes. The best arm, chosen on a train-side selection set, is confirmed once at 5 seeds on val against P1.2.1's bars. | ✅ **Complete** (pure MAE, not the hybrid; our 64-d × 2 decoder was the culprit, most likely pushing the last blocks toward pixel detail; the paper's decoder + protections closes the loss to +0.001 on few-shot *k* = 100 (40 label draws) but gains nothing, and scene kNN stays slightly below B5 at every layer; so the pre-registered confirmation FAILs, on one pass over a fixed domain, and the FAIL holds at 40 label draws; MAE stays in the programme as one of P1.3's equal arms, opened by a second MAE pass) |
| P1.2.3 | Lightly pretrained start `[new substudy]` | Motivation: the exit gate asks how the adapt-vs-frozen answer depends on the starting model. It covers a lightly pretrained start. From-scratch is left out, because its frozen floor is a random network any training beats, and a from-scratch run of a strong method takes days. **Read inside P1.5**, which already sweeps init, including a lightly pretrained start, so its drives can also be read on the readout ladder: one set of runs, not two. The MAE ceiling test is P1.3's. | 🔲 **Not started** (read in P1.5 and P1.3) |
| P1.2.4 | [Is the gain from the stream, and can it grow? Attribution and widening](P1.2/P1.2.4-summary.md) `[engineering + new runs]` | Motivation: a gate only shows that a gain exists; the loop is worth building if the gain is worth protecting and comes from the stream. JE's gain could be generic: a joint-embedding objective makes MAE-pretrained features more linearly separable on any images. **Attribution** (does the gain need driving data?): JE trained identically on non-driving images, read on BDD val. COCO with street-object images removed is the matched control; Places365 with road and driving categories removed is the strict skeptic; some urban street content remains in both. Plus stronger frozen floors (DINO, ImageNet-supervised ViT-B). **Widening** (can the gain grow?): weight interpolation toward B5, a schedule and weight averaging, lr ⅓× / 3×, the protections; chosen on the selection set, confirmed once at 5 seeds. Post hoc: every read repeated with each encoder at its best layer, chosen on val by cross-fit, and a novelty measurement (how far each dataset sits from ImageNet), which tracks image contrast more than novelty. Pre-registered claim levels: Strong (the gain needs the driving data and beats the best frozen floor), Qualified, Weak. | ✅ **Complete** (no level assigned: the attribution is mixed and the best frozen floor not beaten, a pair its own table of levels does not cover; it falls between that table's Qualified and Weak, where Weak means that generic photos reproduce the gain, not what it means in P1.2.5's. Driving frames beat COCO on traffic light and just miss the bar against Places365; the protected recipe removes the scene loss, passes its gate on traffic light, by about a point, and gains on kNN and every fine-tune at the output, though most of those kNN and fine-tune gains are gone by the end of P1.2.5's repeat; it only matches the best frozen floor on scene, and on traffic light stays below it at the output and is level with it at the best layers; the two controls are equally novel and read alike, and whether driving frames are more novel than they are is open) |
| P1.2.5 | [Strong starts — DINO-init adaptation, the time-to-payoff curve and a wider task panel](P1.2/P1.2.5-summary.md) `[engineering + new runs]` | Motivation: P1.2's evidence rests on one weak start, the MAE-pretrained ViT-B continued with SimSiam ("MAE-init JE", a hybrid), which flatters adaptation. Does adapting the *best available* start, DINO, beat keeping it frozen, after how much stream, and on how many tasks? Two DINO-init arms (SimSiam, and DINO's own objective) gated against frozen DINO at 5 seeds, plus a time-to-payoff curve, a four-task panel, attribution under the fine-tuning protections, an ablation of those protections, and exploratory reads by object size and by regime. | ✅ **Complete** (Weak for strong starts, by the table fixed before the data: adaptation pays for the weak start (MAE-init) only. MAE-init JE passes its gate with the protections, on traffic light alone, by about a point, as in P1.2.4. No DINO-init gate passes: DINO-init DINO has none, because the canary stayed quiet in its collapse control (bar E), and DINO-init SimSiam is inconclusive at 9e-5, the rate its gate is read at. *Weak* says what was shown under the rules, not that strong starts do not gain. Two reads are leads for P1.3: DINO-init DINO reads about 1.5 points above its own frozen start on both gate tasks, with scene kNN and scene fine-tune gains beside it, and DINO-init SimSiam reads above it on both at 3e-5. With each side at its best layer only the traffic-light gains stay clear, and no arm beats the best frozen floor on the linear probe. DINO-init DINO had no generic-photo control. At 9e-5 DINO-init SimSiam also costs scene kNN at the output and the scene 100-shot fine-tune. Without the protections both starts lose scene information. P1.3 runs four equal arms) |
| P1.3.0 | [The testbed](P1.3/P1.3.0-summary.md) `[engineering]` | Motivation: P1.2's setup is too small, too short and too noisy for P1.3's effects. Builds camera-like streams from BDD100K's driving videos (reservations by driving session, a small set of streams that differ in regimes and order), long-horizon drives with full state, a VICReg term and the reader upgrades; certifies the new software image and measures costs ([design notes](P1.3/design.md#p130--the-testbed)). | ✅ **Complete** (the testbed stands: new image certified, video streams built, and a drive of 512,000 frames, from 2,767 clips, runs, stops and resumes; a gain over frozen is limited mostly by the luck of one probe fit and three label draws, so repeating the test sharpens it without new labels, except on small slices; a seed does not pin a drive, so only groups of drives are compared; on the long drive DINO-init SimSiam collapses at P1.2.5's recipe: real damage on scene, by its fine-tunes and by a linear read with a C of its own, which a fixed C hides; shuffling the same frames slows it and does not prevent it, a lead from one drive per order, so the recipe carries part of it and P1.3.2 opens there; DINO-init DINO's encoder holds while its head goes flat; MAE's seeds shared their masks on a card, checked in P1.3.1) |
| P1.3.1 | [The measurement setup](P1.3/P1.3.1-summary.md) `[analysis + new runs]` | Motivation: after one pass, the gains are about as small as the smallest effect the referee resolves, and no loss from the stream's order is established. Raises the referee's resolution before the main runs: continuous scores, tasks per arm, the fine-tune protocol and the label frozen beside a `trainability` flag, the input resolution and batch size (chosen together), the canary, the readout layer and the floors ([design notes](P1.3/design.md#p131--the-measurement-setup)). | 🔲 **Designed, awaiting runs** (Question 1 of 8 answered, first reads for Questions 2 and 5: averaging several probe fits sharpens the referee more than a new score does; on the all-conditions test only traffic light and large vehicle leave enough room to gain, while with labels from before a change of light all four tasks tried do; where the canary reads a past regime more kindly than the referee, its frames carry the difference, not its protocol, most likely by the luck of one draw) |
| P1.3.2 | Recipes `[new runs]` | Motivation: calibrations bind the recipe, so it is settled first. Tunes each arm on the new stream at a short horizon, including a VICReg ablation (should its terms join the protections?), the batch size and how each batch is composed, MAE's second pass and DINO's objective without its drift; hands on two recipes per arm ([design notes](P1.3/design.md#p132--recipes)). | 🔲 **Designed, awaiting runs** |
| P1.3.3 | The horizon `[new runs]` | Motivation: with the protections on, one pass gains a point or two and shows no clear loss of information. Long drives on every stream find how long adaptation needs to beat frozen by a margin worth having, and forgetting to show; they choose the recipe and become the campaign's discovery half ([design notes](P1.3/design.md#p133--the-horizon)). | 🔲 **Designed, awaiting runs** |
| P1.3.4 | The gate, the healthy null and the power read `[new runs + analysis]` | Motivation: calibrations bind their setup. Re-fits each arm's bands on P1.3's recipe (10 + 5 IID seeds), screens the pre-registered label-free readers, sizes pools and seeds at the full horizon, and pre-registers every claim as a few primary contrasts ([design notes](P1.3/design.md#p134--the-gate-the-healthy-null-and-the-power-read)). | 🔲 **Designed, awaiting runs** |
| P1.3.5 | Adaptation over the long horizon `[new runs]` | Motivation: leg (a) on P1.3's setup, and the plasticity side. The confirmation drives: the gain against two floors over the horizon, tracking, loss of plasticity, MAE's horizon, continuing against adapting once, attribution controls, and driving content against distance from ImageNet ([design notes](P1.3/design.md#p135--adaptation-over-the-long-horizon)). | 🔲 **Designed, awaiting runs** |
| P1.3.6 | Forgetting and the cost of correlation `[new runs + analysis]` | Motivation: leg (b). On the same drives: past-regime loss on DINO-init SimSiam, MAE-init JE and DINO-init DINO per stream, slice and rung, the cost of correlation by dose, recovery on re-exposure, positive controls, and MAE's and DINO-init DINO's label-free panels scored ([design notes](P1.3/design.md#p136--forgetting-and-the-cost-of-correlation)). | 🔲 **Designed, awaiting runs** |
| P1.4 | Collapse dynamics (secondary) — does the diet collapse a joint-embedding backbone? | Motivation: the secondary mode — collapse is already well calibrated, so the job is to confirm it *shows up* under the streaming diet. Predicted but not demonstrated: dimensional collapse strikes where augmentation variance exceeds data variance (Jing 2022), so a correlated diet is more susceptible, but no prior work shows collapse from a correlated stream, live, coupled to selection. Controls two confounds that collapse a backbone independent of the diet: streaming's small effective batch and model size (swept with P1.5). Shares its drives with P1.3's forgetting arms, so it may read collapse (projector and backbone rank) off P1.3's runs rather than run its own; on the same runs, the degradation test. Phase-0 caveat: in the correlated × single-pass corner the collapse suite thins to one marginal reader, so a second is budgeted. Main candidate, from P1.3.0: over 512,000 frames DINO-init SimSiam collapses at P1.2.5's recipe, and the walk ends worse on scene on every rung; the same frames shuffled collapse more slowly. That is one drive per order, so it needs seeds, and a contrast that separates what a batch holds from the order of the conditions. P1.1.1's JE walk at lr 1e-4 is the weaker lead: its loss is read at C = 1 only, the walk-specific excess rests on 1 of 3 seeds (P1.1.3), and whether it loses information is open. DINO-init DINO, one of P1.3's four equal arms, brings a second objective to read: as its learning rate rises it heads toward collapse, the projector first and the backbone only at the highest rate tried; against healthy bands, the projector called both forced collapses before the backbone moved (P1.2.5's Part E). **Collapse readers**, in the three steps of [*What Phase 1's own studies changed*](#methodology): the projector calls it, against the arm's own healthy walks at the same learning rate; backbone RankMe, read beside it at every reading, says whether it has reached the encoder, and a quiet backbone does not cancel the alarm, since one knob, DINO's centring off, collapses the projector with the backbone's rank intact (P1.2.5's Part E, P1.1 audit C4); the referee says what it costs, which is this study's question. **Ablation, no separate substudy:** the collapse knobs (P1.1.1's α-dial, stop-gradient off, DINO's centring off) as branches from P1.3's saved JE drives (P1.3 saves the optimizer and RNG state for them), each surface read against the referee's kNN and fine-tune rungs — does a projector collapse with an intact backbone cost anything downstream? A collapse null does not sink the phase if forgetting clears. | 🔲 **Not started** |
| P1.5 | Initialization × pressure regime map + downstream corroboration | Motivation: two cross-cutting checks the exit gate needs. **Init × pressure:** the coupling may be regime-specific — from-scratch is degradation-sensitive, while a fully-pretrained backbone sits in a good basin and can *mask* collapse. Sweep init {from-scratch, lightly-pretrained, fully-pretrained} against the pressure knobs (correlation, LR, model size, horizon, replay on/off) to locate onset, and report the init-dependence as a finding (failing to form features vs eroding them). Grounded in the tunnel effect (Masarczyk 2023): overparameterization, few classes and low resolution lengthen the compressing "tunnel", so toy regimes amplify benign rank drop. **Downstream corroboration:** confirm that health degradation tracks a real downstream drop (probe / kNN / few-shot), so we have moved the patient, not just the thermometer. Read a metric suite, not one needle: RankMe is necessary-but-not-sufficient (Garrido 2022); intrinsic dimension is a strong cross-model proxy (Arputharaj 2026), but within one run it read weight noise in P1.1.2, so it is not a within-run monitor. For MAE, weight the fine-tune probe. **The adaptation test at a lightly pretrained start (from P1.2.3):** a shrink-and-perturb dial between pretrained and random weights, at 2–3 levels, on DINO's weights, continued with SimSiam at every level. It varies start quality with the method and objective held fixed, which the P1.2 starts cannot. The objective is not the start's own: DINO's own objective reads above the fully pretrained start (P1.2.5, a lead, since it has no gate), but it also pulls the read encoder toward DINO's released student, a drift that starting the student as a copy of the teacher removes (certified at zero learning rate; its first drive at a real rate is P1.3's, P1.2.5). Whether the switch of objective matters at a shrunk start, and whether DINO's own objective joins the dial once P1.3 has tested the fix, is part of P1.5's design. Read on the readout ladder against two floors: the dial's own frozen start (does adaptation add anything to this start?) and the best frozen off-the-shelf backbone (is the adapted model still worse than simply freezing a good one?). A weak start can gain a lot against itself and still sit below the second. A generic-image control (COCO) at each level, because a shrunk start can recover generic features on any images. A controlled ablation for comparison, not a deployment scenario; P1.2.0's frozen random ViT-B is the dial's end point. Cross-cuts P1.3 / P1.4. | 🔲 **Not started** |
| P1.6 | Health-monitor track — label-free degradation readers for the closed loop | Motivation: the Phase-3 closed loop needs a live health signal, and its deployable form must be label-free. P1.1.4 found none on the JE arms (DINO-init SimSiam and MAE-init JE), two of the three arms where P1.3 reads forgetting, and the passes on MAE and DINO-init DINO lack a specificity anchor. This track builds them beside P1.3 and into Phase 2, so they are ready by Phase 3. Three deliverables, each screened by P1.1's method (injected damage of known size beside an undamaged twin, bars fixed in advance) and judged on the referee: **(1) The walk-referenced JE reader.** The failure it fixes: a healthy correlated walk already takes the JE arms outside the shuffled (IID) control's bands, on DINO-init SimSiam as far as injected damage does. So every reader that catches the damage there against those bands fires on healthy walks too (P1.1.4, Parts 2 and 3). Score instead against a reference built from the walk's own healthy spread (healthy walks at matched steps), or from its own path; per-block CKA drift is the first candidate. On MAE-init JE it has a head start, a lead read after the fact: all 12 damaged branches sit farther from the bands than any of the 5 healthy walks, so a threshold set on walks could tell them apart. Prototyped on P1.3's saved checkpoints and per-block features. **(2) A specificity anchor for the passing readers.** A natural information-preserving weight change, or a natural failure on the arm's own recipe, to show that a fire of MAE's middle-block reader, or of DINO-init DINO's, means lost information (P1.1 audit G9). **(3) Lead time.** Whether a passing reader flags a loss before the canary and the referee do. Starts once P1.3 has drives with checkpoints; P1.1.4 establishes no past-regime loss, so the first natural target has to come from P1.3's drives. Under all three: every reference so far is built from runs on the drive's own frames, which a deployed monitor does not have ([design notes](P1.6/design.md)). Enablement, not one of the exit gate's tests. | 🔲 **Not started** |

## Handover to Phase 2

This section collects what later phases must carry, and is completed when Phase 1 closes. The rules under *What Phase
1's own studies changed* (Methodology) carry forward as they stand. What follows are the open decisions and insights
Phase 1 hands on.

- **Phase 2 opens with the coupling test, leg (c).** Does swapping a stock filter (none, reservoir, dedup, the loss
    gate) at a matched budget move the health trajectory? It runs on the arms, streams and regimes where P1.3 shows
    degradation most clearly, read on the referee as P1.3 reads it, with replay at the same budget as a comparator if
    P1.3 finds forgetting. Its Go / No-Go decides whether a coupling exists, before the project's own filters are built.
    Three checks come with it. *What the loss gate selects:* raw MAE reconstruction error tracks image contrast, and on
    BDD it is lowest at night (0.113 against 0.242 by day), so the gate would drop night frames for being dark, not for
    being already learned ([P1.2.4](P1.2/P1.2.4.md#the-novelty-measurement-a4)). The test reports the night share it
    admits against the stream's own. *Dedup's layer:* dedup scores frames by embedding distance, so it reads at the
    output and at P1.3's chosen layer, a configuration of the test, not the filter's design. *Whether a geometry cost
    matters* (below).
- **The selection filter's embedding layer is not chosen, and Phase 1 is building the evidence for it.** The filter
    scores frames by embedding distances, and the pipeline takes them from the encoder's output by default. P1.2 found
    that the layer matters, for two reasons. A frozen encoder's neighbourhoods are sharper before its final
    normalisation, or a few blocks earlier. And adaptation's geometry costs sit in the last blocks. So the layer moves
    both the frozen baseline and the cost of adapting ([P1.2.5](P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)).
    P1.3 reads kNN at the output and at chosen layers, and the filter's design chooses on that evidence.
- **Whether a geometry cost matters is the filter's question.** Adaptation can reorganize the neighbourhoods kNN reads
    while the information a trained head reads survives. On P1.2.5's 9e-5 recipe the walk costs kNN against its shuffled
    control while both fine-tune alike, so P1.1.4's label, read on the referee, calls it `geometry` (a lead: it does not
    survive a correction for the many walk − IID contrasts read). Such a cost, a kNN drop with no fine-tune drop beside
    it, counts only if selection gets worse. The test is to run the filter on adapted and on frozen embeddings and
    compare what it picks. When a fine-tune rung drops with it, as on P1.2.1's hybrid, the label reads `degradation`
    instead, there a lead too.
- **The filter scores against a moving geometry.** The fast edge has the filter score frames against the current
    backbone, and within one pass that backbone's neighbourhoods move. Under SimSiam's objective scene kNN gains early
    and erodes late; under DINO's it builds through the drive ([P1.2.5](P1.2/P1.2.5.md#the-curve-b-time-to-payoff)). So
    what a criterion picks depends on when in the drive it picks, and on the objective. A comparison of criteria reads
    selection at every checkpoint, per objective.
- **How the payoff builds depends on the recipe.** DINO's own objective gains on traffic light early in the pass and on
    scene from about halfway, and builds until late in it. SimSiam on DINO's weights gains within the first hundred
    steps, and gives about half of its scene gain back by the end ([P1.2.5](P1.2/P1.2.5.md#the-curve-b-time-to-payoff)).
    A recipe whose gain saturates early would let a filter drop many of a stream's frames before the gain suffers, which
    is the selection-for-efficiency case. The catch: these are pooled reads over one pass, on two arms that passed no
    gate, and none shows whether more stream would pay.
- **A centring objective may need varied batches.** On BDD's correlated frames, DINO's centred training target goes
    near-uniform ([P1.2.5](P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). Whether that costs the objective
    anything below collapse is untested. If it does, how varied a batch the filter selects matters more for DINO's
    objective than for SimSiam's, another reason to compare criteria per objective.
- **Effects are the size of the instrument's resolution.** One pass of adaptation reads one to two points above the
    frozen start at best, and the referee resolves about as much
    ([P1.3 design notes](P1.3/design.md#why-the-setup-changes-first)). A comparison of selection criteria will face the
    same limit, so size its pools from the referee's power before reading.
- **Adaptation's benefit is shown on one weak start, on one task, on a fixed domain.** The one gain that passed its gate
    is MAE-init JE's with the protections: about a point on traffic light, in two sets of drives. By the table fixed
    before the data, P1.2's claim is *Weak for strong starts* ([P1.2.5](P1.2/P1.2.5.md)). On DINO's weights it hands on
    two leads, which P1.3 tests on fresh seeds. No arm beats the best frozen encoder on the linear probe, and driving
    data is not shown to be needed. Nor is any of this continuous learning yet: whether continuing beats adapting once
    is P1.3's pre-registered ablation ([P1.2 audit](P1.2/audit.md), D1). A loop built to protect continued learning
    rests on these answers. The lightly pretrained start is P1.5's, and which backbone carries the project waits on
    P1.3's four arms.
- **Until P1.6 delivers, degradation on the JE arms is read through labels.** No label-free reader passes on them
    ([P1.1.4](P1.1/P1.1.4.md)), so a comparison of criteria on those arms judges degradation on the referee, a labelled
    instrument a deployment would not have.
- **A deployed monitor has no healthy twin.** A twin is a matched healthy run to compare a drive against, and Phase 1's
    references all come from runs on the drive's own frames. A deployable label-free reader must hold on streams it was
    not fitted on, which is P1.6's test ([P1.6 design notes](P1.6/design.md)).
- **The filter may become a learning controller.** Beyond choosing frames, it could set how hard the backbone learns
    from them: the learning rate and the protections' strength, set live from the health monitor's reading. Concurrent
    student work proposes reinforcement learning for the learning rate (SAC against PPO). It is a hypothesis for Phases
    2 and 3, to be mapped onto the plan's novelty claims first. P1.3's runs supply its first evidence: what a change of
    rate buys and spends, per regime
    ([P1.3 design notes](P1.3/design.md#beyond-p13-the-filter-as-a-learning-controller)).

## Artifacts

*Conventions inherited from Phase 0, to be populated as runs land.* Each study's harness run is expected to write a
`comparison.json`-style artifact (gate verdict + per-`(instrument × surface)` series for the live / PC / B5 arms) into
its gitignored Hydra run dir; the runs that back a study's cited numbers are then promoted, tracked and slimmed, under
`<study-id>/artifacts/<substudy-id>/` (e.g. `P1.2/artifacts/P1.2.5/`), with the per-substudy listing living in each
study's own detail doc. The precise per-harness schema is fixed per study once its harness exists — see the Phase-0
[Artifacts](../phase0/index.md#artifacts) section for the policy this phase follows.
