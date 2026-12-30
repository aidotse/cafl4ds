# Audit — P1.2.x does adapting beat freezing? (2026-12-04)

Peer-review audit of the P1.2 sub-studies: **P1.2.0** (the readout ladder and the frozen floor), **P1.2.1** (the gate
read), **P1.2.2** (the MAE recipe diagnosis), **P1.2.4** (attribution and widening) and **P1.2.5** (strong starts, the
payoff curve and the wider task panel). P1.2.3 folded into P1.5 and P1.3 before any design, so there is nothing of it to
audit. The audit reads the detail docs ([`P1.2.0.md`](P1.2.0.md), [`.1`](P1.2.1.md), [`.2`](P1.2.2.md),
[`.4`](P1.2.4.md), [`.5`](P1.2.5.md)), their summaries, the study summary ([`index.md`](index.md)), the
[phase index](../index.md), and the promoted artifacts under
[`artifacts/`](https://github.com/aidotse/cafl4ds/tree/main/docs/experiments/phase1/P1.2/artifacts/).

The code was reviewed as it ran (commit `87643ae`, the tip of `feat/P1.2`); the files in scope are unchanged at
`d0ca808` for P1.2's settings. Every report was re-run from the raw outputs on the project share. Later studies enter
only as forward pointers, where a later result qualifies a P1.2 claim: P1.1.4's referee read of the same drives (F1),
its fourth P1.3 arm (C3), and P1.3's setup. The P1.1 audit handed this one P1.2.0's and P1.2.1's ceiling and MDD
citations, and P1.2.5's handover rows (P1.1 audit, F2); they are F2 here.

## Verdict

**P1.2's reports reproduce, and its central claim holds in a small form only. On the linear rung, one pass of adapting
on driving data beats the model's own frozen start by about a point, on one task, for the weak start. On the strong
start it leaves leads, the best of them DINO's own objective, at about 1.5 points.** Adapting is not shown to beat the
best frozen encoder, or to need driving data. Every report rebuilds from the raw ladders, to the digit or to float
noise. The splits are disjoint, the labels are right, and every gate bar was fixed before its data (three later records
do not match their docs, B2–B3).

**One setting of the linear rung is outside this audit's checks: the probe's regularization, C.** One value for every
probe, C = 1, overfits a frozen encoder more than an adapted one, so it credits adaptation with part of the difference.
This audit checks that C is the same for every encoder, not whether one value is fair to all. That is the P1.3.0 audit's
point ([A2](../P1.3/P1.3.0-audit.md#points-on-the-standard)). An *Issue* below quotes linear reads at C = 1. The
*Conclusions* and the Disposition quote them at a C chosen for each encoder, as P1.2's docs do
([how](P1.2.0.md#how-the-linear-rung-is-read)).

Three things weaken what was found, in decreasing order of weight.

- **The gain is measured against one readout of the frozen floor, not its best.** B5 is read at its final-normed output.
    Its scene information peaks earlier, and its kNN read is about 7 points higher just before the final norm (B1). A
    deployment that freezes an encoder chooses its readout layer for free.
- **One arm's results rest on a code confound, and one family of intervals is too narrow.** DINO-init DINO's read
    encoder drifts about 97% of the way to DINO's released *student* over the drive, whatever the learning rate, so its
    "gains" are not yet the objective's (A2). The fine-tune rungs' intervals omit the label-draw noise. That softens
    several secondary fine-tune claims and puts P1.2.2's pre-registered FAIL on the edge of its bar (A3).
- **The summaries say more than the detail docs.** "In every slice", "the protections leave the linear gain unchanged",
    "DINO's objective fails", "small objects" folded into the claim's scope, MAE "worse on everything", and P1.2.4's
    "Strong" (B2–B8). And the recipe P1.3 inherits for its DINO arm loses scene kNN and scene 100-shot fine-tuning
    within one pass. The index's paraphrase of the kNN rule reads that as a forgetting warning, P1.1.4's label of record
    does not, and the summaries report only the kNN cost (C1).

The structural question left open is whether *continuing* to learn beats *adapting once* (D1). On a fixed domain the two
cannot be told apart, so P1.2's claim is in-domain adaptation, as its docs already say.

*After remediation: every point is worked. By the table and the bars fixed before the data, P1.2's claim reads Weak for
strong starts: adaptation pays for the weak start only. What passed a gate is the MAE-started hybrid with the
protections, on traffic light alone, in two sets of drives; P1.2.1's recipe is INCONCLUSIVE. DINO-init DINO has no gate,
because the collapse control its gate depends on (bar E) was not met. DINO-init SimSiam's gate is INCONCLUSIVE at 9e-5,
the rate its grid chose. "Weak" says what was shown under the rules, not that strong starts do not gain. Two reads on
the DINO start are leads for P1.3 to test on fresh seeds. DINO-init DINO reads above its own frozen start on both tasks,
and above DINO's released student too, a proxy for its drift control (A2, B6). DINO-init SimSiam does at 3e-5, a rate
its gate is not read at. With both sides read at their best layers, both leads stay clear on traffic light and not on
scene. On the linear rung, no arm beats the best frozen encoder at its best layer (B1). P1.2.4 earns no claim level
(B2). P1.2.2's FAIL holds on firm ground at 40 label draws, the draw noise counted (A3). Of the secondary fine-tune
effects, read the same way, one does not survive the draw noise, two gains that three draws hide appear (P1.2.4's
10-shot rungs), and the protected repeat's fading by the end holds. P1.2 closes ✅\*, with three qualifiers
(Disposition).*

## Strengths

- **Everything reproduces.** Three independent re-runs rebuilt every promoted report from the raw ladders. P1.2.0 and
    P1.2.2 match on all 2,109 numbers. P1.2.1 matches on 1,522 of 1,523: the odd one differs in a p-value's fourth
    decimal. P1.2.4 matches byte for byte. P1.2.5 matches to within 6e-5.
- **The floor is exact.** Heads settle on a frozen encoder, so a drive's step 0 *is* its floor. P1.2.2's zero-lr drive
    returned the well bit for bit, with the ladder reading Δ = 0 exactly. The audit repeated the check for MAE and
    SimSiam on synthetic drives, with every recipe ingredient on.
- **Pre-registration was real.** The gate bars, P1.2.2's diagnosis, the extended task screen (committed 22 seconds
    before its first read), P1.2.4's choice (committed before its confirmation drive started) and Part G were all fixed
    before their data. The scene-alone detour was reverted before launch.
- **P1.2's selection never touched val.** Every recipe chosen in P1.2 was chosen on a train-side selection set, then
    confirmed once on fresh seeds. P1.2.1's recipe is pinned from P1.1.0, which chose its learning rates on val frames.
- **Seed-level tests beside the bootstrap.** P1.2.4 and P1.2.5 report where the two disagree, instead of picking the
    friendlier one.
- **The docs are candid.** The fixed-domain caveat, the stitched "Strong", the bootstrap-versus-seed disagreement on
    breadth and bar E's miss are each stated in the detail doc that owns them.

## A. Code validity

The code audit ran first, in three parts: the readout ladder and its statistics, the training side (head settle,
protections, DINO's objective, checkpoints), and the data and analysis side (splits, labels, off-domain filters,
attribution and Part F/G arithmetic). Unit tests in scope pass: 84 (ladder), 148 (training), 130 (data). Then every
report was rebuilt from the raw outputs.

**Assessment of affected claims.** One finding changes results, on one arm: DINO-init DINO (A2). Its gains, its shape
over the drive and the "objective, not the features" reading are not interpretable until its drift is controlled. The
SimSiam arms, the vehicle P1.3 carries and every linear-rung gate are untouched. One methodology gap changes secondary
claims (A3): the fine-tune intervals are too narrow. Re-scored with the missing variance, P1.2.2's FAIL sits at its bar.
Everything else is latent, minor or hygiene (A4–A6).

**Remediation plan, before the rest of the audit's conclusions are drawn.**

1. *A3 first, on CPU.* Add a paired label-draw level to the bootstrap, and re-score every fine-tune rung and every FAIL
    bar from the saved per-image files.
1. *A2 next, one card for about an hour.* Read DINO's released student frozen on P1.2.5's val ladder, as a second floor
    for DINO-init DINO.
1. *B1's per-block floors, on the same card.* Read B5, DINO and the supervised ViT-B per block on val, with the block
    chosen on the train-side selection set.

The rest of the audit is wording and analysis on existing artifacts.

- **A1 — No result-changing bug under the gate verdicts; every report reproduces.**

    - **Issue.** Checked and found correct:
        - *The splits:* drive, well, canary probes and selection set are pairwise disjoint at P1.2.1's and P1.2.5's
            settings, rebuilt on both BDD caches; train and val share no image name; BDD keeps one frame per video.
        - *The labels:* val's box geometry matches the legacy labels on all 10,000 frames; the drivable maps line up with
            the squash; every cell-balanced task is balanced in every scene × time-of-day cell of the val ladder.
        - *The ladder:* balanced accuracy; kNN (k = 20, cosine, class-balanced support); the linear probe (fixed C, fit on
            support only); the few-shot fine-tune (fixed 150 steps, last step read, the same head init across encoders). The
            task screen's ceiling is a fixed final-step read, so P1.1's best-epoch issue (P1.1 audit, A3) does not recur
            here.
        - *The statistics:* the paired seed × image bootstrap, the one-sided p, Holm over two tasks, the FAIL bar over every
            non-`cls` rung, the attribution and claim-level logic against their pre-registered tables, and the Part F window
            combination.
        - *The training side:* the frozen head settle (asserted bit-identical); layer-wise decay in the right direction
            (first block at 0.75^12 ≈ 3%, last at 75%); the no-decay group; "no protections" turning both off; the
            schedules; DINO's loss, centre update and momentum ramp against a reference; interpolation on encoder weights
            only; checkpoint timing; every launcher and encoder list against the docs.
        - *The fine-tune fix:* P1.2.5's re-reads found that the few-shot fine-tune trained the head alone on DINO-init
            DINO's checkpoints, because DINO hands over its teacher with gradients off. The fix (in the reviewed commit)
            sets the copy trainable in both fine-tune paths, with a test. DINO-init DINO's fine-tune rungs were re-read, and
            the regenerated report is among those reproduced. No other arm was affected: the SimSiam-objective arms'
            post-fix re-reads match their pre-fix fine-tune reads exactly (P1.2.5, G3).
        - *The reproduction:* as in Strengths. The P1.2.1 gate table was also recomputed from the per-image files.
    - **Remediation.** None for correctness.
    - **Conclusion.** *Resolved — strengthens the ✅.* Nothing needed fixing for correctness. After the A3, A5 and A6
        fixes, every report re-runs from the raw outputs to its promoted report. Whether one fixed C is a fair setting for
        the linear probe is outside this check (Verdict).

- **A2 — DINO-init DINO's read encoder drifts to DINO's released student, whatever the learning rate.**

    - **Issue.** DINO's released checkpoint holds a teacher (the released backbone, and B5-DINO) and a student, about 3.8%
        apart in relative L2 on the backbone. The drive reads the teacher and updates it as a moving average of the
        student, with momentum ramped 0.996 → 1 over 1,692 steps. That ramp alone replaces about 97% of the teacher with
        the student by the end (69% by step 300, 89% by 600), at any learning rate. Measured on the saved checkpoints,
        97–99.7% of the teacher's movement lies along the student-minus-teacher direction. On the 1e-5 drive the student
        moved 1.5 and the teacher 31.3. A zero-lr DINO drive would therefore not stay at its floor; P1.2.2's zero-lr
        certificate covers MAE and SimSiam, never DINO. So DINO-init DINO's "adapted vs B5-DINO" is mostly "released
        student vs released teacher". The direction is not known: DINO's own paper finds the teacher the stronger of the
        two, so the drift could mask a gain as easily as create one. Affected: Part A's DINO-init DINO row; its kNN
        (+0.035) and fine-tune (+0.049 at 10 shots) gains and their steady build "through the drive", which is the
        momentum ramp's shape; its lr grid; Part E's comparisons against step 0; "the objective fails, not the features";
        and the pre-registered choice between the DINO arms. Part E's switched-versus-twin and walk-versus-IID contrasts
        share the drift, so they mostly cancel it. The SimSiam arms are untouched.
    - **Remediation.** `[analysis]` Read the released student frozen on P1.2.5's val ladder (all rungs, both readouts), as
        a second floor for DINO-init DINO. If the student alone accounts for the gains, DINO-init DINO reads "no gain".
        `[engineering]` Start the student as a copy of the teacher, with a zero-lr DINO drive as the certificate, before
        any further DINO-objective drive. `[decision]` P1.1.4 admitted DINO-init DINO to P1.3 as a fourth arm, "best on
        fine-tuning" (C3); whether that stands waits on the student read.
    - **Conclusion.** *Corrected — net favourable.* Against DINO's released student, a proxy for a floor without the
        drift, the arm gains on the linear rung on both tasks, at the output and with both sides at their best layers. Its
        scene kNN gain and both scene fine-tune gains are the objective's own too, and they survive the label-draw noise.
        Against its own frozen start it clears zero on both tasks. That read is a lead: the arm has no gate, because bar E
        was not met (B6). A drive with the fix, at a real rate, is the direct test, and it is P1.3's. The DINO-objective
        code starts the student as a copy of the teacher. A zero-lr drive certifies it bit for bit, while the as-run build
        at the same zero rate drifts toward the student. The read supports P1.1.4's fourth arm, and is flagged to P1.1.4
        and P1.3. See [P1.2.5, Part E](P1.2.5.md#the-collapse-control-and-dinos-objective-e).

- **A3 — The fine-tune intervals omit the label-draw noise.**

    - **Issue.** Each fine-tune rung averages three label draws, shared by every encoder, and the floor's average is
        treated as a fixed reference. So the interval is conditional on those three draws, and on the floor's own
        fine-tune noise. Measured per draw on the saved per-image files, the error the bootstrap misses is comparable to
        the one it counts at *k* = 100, and two to five times larger at *k* = 10. With both errors combined (normal
        approximation, three draws):
        - P1.2.1's "on scene the fine-tuned head starts worse (−0.012, interval excludes zero)" no longer excludes zero (z ≈
            −1.7); its traffic-light *k* = 100 gain (+0.019) is borderline (z ≈ 1.9).
        - DINO-init SimSiam's traffic-light *k* = 100 gain at 9e-5 falls to z ≈ 1.4.
        - **P1.2.2's FAIL sits at its bar.** The traffic-light *k* = 100 upper bound moves from +0.012 to about +0.020,
            against the FAIL bar's +0.02. Below it, FAIL; above it, INCONCLUSIVE, which was pre-registered to mean five more
            seeds. P1.2.1's MAE FAIL stays clear (+0.018 at its closest rung).
        - Every linear-rung gate is untouched.
    - **Remediation.** `[engineering]` A paired draw level in the bootstrap. `[new runs]` Re-read P1.2.2's confirmation
        checkpoints with more label draws (10, then 40), and re-score its FAIL bar draw-aware. `[analysis]` Re-score the
        other fine-tune claims listed above, and P1.2.1's walk − IID 10-shot cost (C1), from the saved three-draw files.
        `[new runs]` Where a claim survives only narrowly, re-read it with 40 draws too: P1.2.1's ladders, and the 9e-5
        recipe's floor, walks and IID ends. `[decision]` P1.2.2's verdict of record follows the re-read: more draws is the
        same pre-registered measurement with less noise, and the draw-aware interval corrects a gap found before the
        answer was known. Its INCONCLUSIVE remedy, five more seeds, would not narrow draw noise.
    - **Conclusion.** *Resolved — strengthens the ✅.* At 40 label draws, the draw noise counted, P1.2.2's FAIL holds on
        every rung, with room to spare ([P1.2.2](P1.2.2.md#the-fine-tune-rungs-and-their-label-draw-noise)). Scored
        draw-aware at three draws, P1.2.1's MAE FAIL and the hybrid's walk − IID scene 10-shot cost survive only narrowly,
        and the hybrid's *k* = 100 effects do not. At 40 draws, MAE's FAIL holds with room to spare. The hybrid's walk −
        IID 10-shot cost holds, and its *k* = 100 effects clear zero: a scene cost and a traffic-light gain of about one
        point each ([P1.2.1](P1.2.1.md#the-fine-tune-rungs-at-40-label-draws)). Read the same way, the 9e-5 recipe's scene
        fine-tune costs hold on both rungs; its traffic-light 100-shot gain does not
        ([P1.2.5](P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). For P1.2.4's protected
        recipe, all four fine-tune gains over B5 clear at that count, and the 10-shot ones only there
        ([P1.2.4](P1.2.4.md#the-confirmation-bdd-val-5-seeds)). P1.2.5's repeat of that recipe, read the same way at every
        checkpoint, keeps its scene fine-tune gains mid-drive and loses them by the end, so that fading is not draw noise
        ([P1.2.5, G3](P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). In every one of these
        reads the first three draws repeat the three-draw read exactly. The bootstrap carries a draw level, behind a flag
        that P1.3 switches on; P1.2's reports reproduce as run. P1.3.1 takes the instrument lesson: a 10-shot rung needs
        tens of draws.

- **A4 — Smaller choices in the statistics.**

    - **Issue.**
        - The frozen probes fit on one fixed 500-per-class subsample of one fit/query split. The interval resamples query
            images, not fit frames. Pairing limits the damage, but P1.2.1's "the intervals cover … another draw of val
            frames" overstates.
        - At 3 seeds the percentile bootstrap under-covers when the seed effect is large: coverage 0.90 and a false-pass
            rate of 0.057 in simulation (0.95–0.97 and ≤ 0.023 at 5 seeds). That touches the COCO controls, the IID controls
            and the 3-seed grids. The seed-level Welch beside it is the guard.
        - Walk and IID drives with the same seed share their random draws. They are paired, so the independent two-sample
            tests are conservative.
        - DINO's few-shot rate (1e-5) sits at the bottom of its grid; the docs note the grid edge only for the supervised
            ViT-B. Part G's chosen cells sit at the top of theirs (protected 9e-5, unprotected 3e-5), so the unprotected arm
            may be under-tuned (B5).
    - **Remediation.** `[wording]` State the conditioning (fixed fit subsample, three-seed coverage) where intervals carry
        a claim. `[engineering]` Optionally, resample the fit subsample in the bootstrap.
    - **Conclusion.** *Clarified — no verdict change.* Where an interval carries a claim, the docs state its conditioning:
        the one fixed fit/query split, and the under-coverage at three seeds. The unpaired walk − IID tests are read at
        face value: on P1.2.5's drives, sharing a seed makes a walk and an IID drive no more alike
        ([P1.3.0](../P1.3/P1.3.0.md#what-changes-when-a-drive-is-repeated)). MAE's seeds shared their masks on the card,
        so MAE's intervals may be too small ([P1.3.0](../P1.3/P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)). The
        docs also name the grid edges (DINO's few-shot rate, Part G's cells). Resampling the fit subsample is left as an
        option for P1.3's ladder.

- **A5 — Latent defects that P1.2's settings do not trigger, and one confounded arm.**

    - **Issue.**
        - *P1.2.4's EMA arm is partly an interpolation toward B5:* the shadow starts at the well and has no bias correction,
            so 0.999^1,748 ≈ 17% of the "average" is still the start. "The EMA lifted kNN" is confounded with WiSE-style
            interpolation. The arm was not chosen.
        - `pool.kind=selection` rebuilds the selection set from the reader's own stream config without checking the drive's
            split fingerprint, as wells do; a mismatched override could overlap the drive. The launchers pass the same
            flags.
        - `_recipe_contrast` crashes on a missing checkpoint; `_curve` and the panel count silently drop missing seeds and
            tasks, which would shrink "of *n*". Not triggered: every report shows 5 seeds and `of=4`.
        - The patch fine-tune's trainability fix has no test (the drivable task never ran).
        - The MAE decoder's position embedding keeps weight decay (head only); the LayerNorm epsilon is 1e-5, not the
            released models' 1e-6 (shared by B5 and every adapted encoder); MAE's reconstruction target is raw pixels, not
            ImageNet-normalized; `fine_tune_predict` reseeds the global RNG, so a random encoder's init depends on its place
            in the list.
        - `max_images` caps before the scene filter (P1.2.0's "first 14,000" is 13,912); box areas are not clipped under the
            centre crop, which P1.2 never used for task labels.
        - P1.2.4's claim table is applied by hand, not coded.
    - **Remediation.** `[engineering]` Fix each with a unit test that fails on the old code, before P1.3 reuses the
        modules. `[wording]` P1.2.4's EMA sentence carries the start's share. `[decision]` The LayerNorm epsilon and MAE's
        pixel target are recorded, not changed: every P1.2 number rests on them, and no contrast does. `[defer → Phase-1]`
        Before its first read, P1.3.2 checks fidelity to the reference: the frozen encoders' features match the released
        reference implementation's, and every recipe default matches the reference recipe or is recorded as a deliberate
        deviation. P1.2.2's undersized decoder was the same kind of gap, and it cost a substudy.
    - **Conclusion.** *Resolved — strengthens the ✅.* Each defect is fixed under a test that fails on the old code. No
        P1.2 report changes. Where a fix would change what a P1.2 run computes (the EMA's bias correction, the decoder's
        weight decay, the RNG reseed, the `max_images` order), it sits behind a flag whose default keeps P1.2 as run, and
        P1.3 switches it on. P1.2.4's EMA sentence carries the start's share. The LayerNorm epsilon and MAE's pixel target
        are recorded, not changed: B5 and every adapted arm share them, so a change would move every number without
        changing a contrast. P1.3 sets both at its own setup, behind a reference-fidelity check (Disposition).

- **A6 — Three documented commands overwrite promoted reports.**

    - **Issue.**
        - P1.2.4's "How to run" writes into `outputs/p124` on the share, over the reports it reproduces; so do P1.2.5's Part
            G F1 command (no `report=`) and its `mode=p125` call. P1.2.5's F2 gate-ladder command is missing.
        - P1.2.0's few-shot rate was picked on the four-scene pool before the pool fix, and not re-picked; "How to run"
            shows the fixed three-scene pool. The pick's margin (0.643 against 0.622) makes a different winner unlikely.
        - P1.2.2's selection-set intervals have no documented command (they reproduce to ±0.002).
        - Launcher names differ from what ran (`run_p124_card1.sh` → `_v1`); paths differ only in mounts.
    - **Remediation.** `[engineering]` Analysis writes to its run dir by default and refuses to overwrite a promoted
        report. `[wording]` Each "How to run" names its output; P1.2.0 states the rate was picked on the four-scene pool.
    - **Conclusion.** *Resolved — strengthens the ✅.* Analysis refuses to overwrite an existing report unless told to;
        each "How to run" says how to reproduce a report beside the original. Each "How to run" names its output, P1.2.5's
        F2 command is restored, P1.2.2's records that its selection-set intervals have no command but reproduce, and
        P1.2.0 states that its few-shot rate was picked on the four-scene pool.

## B. Over-claims

- **B1 — The gain is measured against the frozen floor's weakest readout.**

    - **Issue.** Every gate reads B5 at its final-normed output (the patch-token mean after the last LayerNorm). P1.2.2's
        per-block read, on the same val pool, shows the frozen encoder holds more elsewhere:

        - *Scene linear* peaks at block 9 (0.650, against 0.635 at the output). Against it, P1.2.1's JE gain shrinks from
            +0.025 to about +0.011. Traffic light holds: B5's best block reads 0.609, against JE's 0.647.
        - *Scene kNN* reads 0.637–0.642 at blocks 11–12, before the final norm, against 0.567 after it. Every adapted kNN
            read P1.2 reports sits below that: P1.2.4's confirmed recipe at 0.597, P1.2.5's MAE-init JE peak at about 0.600,
            JE's own best block at 0.614.
        - The block was chosen on val here, so these figures are in-sample.

        P1.2.2 noted the block-9 peak, and called the comparison fair because both arms read the output. That is fair as a
        contrast of the same readout. It is not what leg (a) asks: a deployment that freezes an encoder chooses its
        readout layer for free, on its own labelled data. P1.2.4's best-floor test has the same gap; DINO and the
        supervised ViT-B were read at their outputs too.

    - **Remediation.** `[analysis]` Per-block floors for B5, DINO and the supervised ViT-B on val, with the block chosen
        on the train-side selection set, beside each adapted arm read at its own selection-chosen block. Re-read the gates
        and the best-floor test against them, descriptively (the pre-registered verdicts stand as run). `[wording]` The
        gain's scope gains "against the floor's output readout" until then, in the detail docs, distillates, summary and
        index rows. `[defer → Phase-1]` P1.3 pre-registers a layer-chosen floor.

    - **Conclusion.** *Corrected — claim downgraded.* With both sides' layers chosen out of sample, no arm keeps a scene
        gain over its own frozen start. On traffic light eight of ten recipes do, six of them by one to two points.
        Against the best frozen encoder at its best layer, no arm gains on either task on the linear rung. Most kNN
        comparisons with the floor are scoped to its output readout. P1.3 pre-registers one out-of-sample layer rule for
        every encoder. See [P1.2.5](P1.2.5.md#the-gain-against-layer-chosen-floors) and its
        [attribution](P1.2.5.md#attribution-d), [P1.2.4](P1.2.4.md#every-read-at-each-encoders-best-layer) and
        [P1.2.2](P1.2.2.md#the-repaired-recipe-read-per-block).

- **B2 — P1.2.4's "Strong" was never earned by one recipe, and its claim table changed after the data.**

    - **Issue.** P1.2.4's attribution was read on P1.2.1's recipe, its floor test on the protections recipe. Once the
        protections recipe's attribution ran (P1.2.5), it read MIXED, which is Qualified at best. P1.2.1's recipe was
        never floor-tested with an interval; its point margins over DINO are +0.018 and +0.023. The docs say all this. Two
        process points they do not:
        - After the results, `9e9fb5b` reworded the pre-registered table's claim column, from "continuous learning on the
            stream beats …" to "adapting on in-domain data beats …". The decision logic is unchanged and the rewording
            narrows the claim, but the table is labelled "fixed before any of this substudy's data".
        - The table has no row for MIXED against a floor not beaten, a gap since the design commit.
    - **Remediation.** `[wording]` State the rewording where the table stands, as a design-time framing ("At design time
        the claim read …"). Lead P1.2.4's verdict with what one recipe earns. `[analysis]` The floor test with an interval
        for P1.2.1's recipe, from the existing ladders, so the attribution half has its own floor half.
    - **Conclusion.** *Corrected — claim downgraded.* No recipe earns the Strong claim. The attribution reads MIXED:
        driving frames beat COCO on traffic light, and just miss the bar against Places365. The protected recipe does not
        beat the best frozen encoder on either task, at the output or at best layers, and neither does P1.2.1's. The claim
        table has no row for that pair. It falls between Qualified and Weak, and P1.2.4 assigns no level. The page also
        states its table's design-time claim column and the post-data rewording. See
        [P1.2.4](P1.2.4.md#the-floors-a2-and-the-floor-test).

- **B3 — Three pre-registration statements do not match the record.**

    - **Issue.**
        - *P1.2.5's INCONCLUSIVE bar lost "then five more seeds, read once at 10" in the results commit (`df97fdf`), after
            DINO-init DINO's INCONCLUSIVE read (11-08).* Its seed-level test passed on both gate tasks. A2 makes the extra
            seeds moot as specified, but the deletion is undisclosed.
        - *Part F's "fixed before any of its data was read" has no git record:* its design first appears in `df97fdf`, after
            its reads (11-10). Part E's two corroborating experiments are in the same commit. Part G is properly on record.
        - *P1.2.5's claim moved to a re-chosen rate (Part G) after Part A's val read.* This is disclosed, and the choice was
            made on the selection set, so the +4.4 is a fair estimate for that recipe. But "3 of 4 by the seed-level test"
            exists only at the new rate; Part A's recipe read 1 of 4.
    - **Remediation.** `[wording]` Restore the deleted rule as design-time text and say why it was not run. State that
        Part F's and Part E's designs were recorded with the results. Name the 9e-5 read as a second confirmation,
        prompted by the first, wherever +4.4 is quoted.
    - **Conclusion.** *Clarified — no verdict change.* P1.2.5 states its INCONCLUSIVE rule, and why it was not run (the
        arms that read INCONCLUSIVE are Part G's, and P1.3 re-chooses their recipe). Parts E and F say that the record
        does not show their designs fixed before their results. The 9e-5 read is named a second confirmation, prompted by
        the first, wherever its gain is quoted.

- **B4 — "kNN gains early and erodes late in every SimSiam-objective drive, in every slice."**

    - **Issue.** It holds on scene, on the Parts B and F drives only (the detail doc says "Parts B and F"). Traffic-light
        kNN never gains early or erodes on any SimSiam drive. Unprotected DINO-init SimSiam never gains (+0.0 at step 100,
        then down to −11.1). The 9e-5 drive gains only at step 100. Unprotected MAE-init JE has no significant early gain.
        The P1.2 summary's "in every slice of the evaluation set" contradicts the detail doc's own exception (weather kNN
        on night: +1.8, +0.5), and DINO-init SimSiam's scene tracking slice does not clear zero (−1.9).
    - **Remediation.** `[wording]` "On scene, on the protected drives at 3e-5 and P1.2.1's drive, kNN gains in the first
        half of the pass and erodes in the second; traffic light does not; unprotected and higher-rate drives lose kNN
        from the start." Chase through the index row, the "What Phase 1's own studies changed" bullet, the summary and the
        distillates.
    - **Conclusion.** *Corrected — claim downgraded.* The kNN pattern reads on scene, on the protected 3e-5 drives and
        P1.2.1's hybrid. Traffic light does not erode there. The unprotected and higher-rate drives give the early gain up
        sooner and end lower; only unprotected DINO-init SimSiam loses from the start. The index row and bullet, the
        summary and the distillates carry it.

- **B5 — "The protections leave the linear gain unchanged" is an absence of evidence.**

    - **Issue.** It rests on a one-sided test that fails to reject, with end intervals of about ±1.5 points against 2–4
        point gains. That is not an equivalence test. The index's lasting rule drops "gate tasks'": on the panel the
        protections do move the linear rung (large vehicle +3.5 and +2.9, weather +2.5), and small objects move the other
        way. And the unprotected cell sits at the top of its grid (A4), so the contrast may favour the protections.
    - **Remediation.** `[wording]` "did not detect a difference in the gate tasks' linear gain (resolution about ±1.5
        points)", with the panel exceptions and the grid edge, in the detail doc, distillate, summary and index bullet.
    - **Conclusion.** *Corrected — net favourable.* The protections raise the linear rung on the gate tasks, by two to
        three points on scene from both starts and by less on traffic light. All four contrasts pass the correction for
        several tests. Without them both starts lose scene information.

- **B6 — DINO's own objective "fails": a verdict the data never carried, with a mechanism that was inferred.**

    - **Issue.** The P1.2 summary says DINO's objective "fails on this data: the frames are so alike that its centring
        flattens its training target"; the distillate, "it is the objective that fails, not the features".
        - *The verdict outran the data.* The gate read INCONCLUSIVE, and the kNN rung gained (scene +0.035) even before the
            fine-tune fix (A1). The "fails" reading formed while the fine-tune read trained the head alone and showed a
            loss. After the fix, the fine-tune rungs gain. The detail doc reports the corrected reads, but the summary and
            distillate keep the earlier verdict.
        - *The comparison is confounded.* The arm is read against B5-DINO, the released teacher, while its read encoder
            drifts toward the released student (A2). The drift could mask a gain as easily as create one, so the student
            floor decides what the objective itself did, on the linear rung as on the others.
        - *The mechanism is inferred.* It rests on forward passes of the released teacher: BDD's own-centre target entropy
            is 10.74 of 11.09 nats. That establishes the flat target, not that the flat target is why the linear rung did
            not move. The centring check also squashed Imagenette from 4:3 while the others were cropped to 16:9 first, a
            geometry difference beside the data one.
        - *Bar E (the collapse control) was not met*, which no summary says.
    - **Remediation.** `[wording]` The arm's verdict as the student floor leaves it (A2), on every rung; "its target is
        near-uniform on BDD, a candidate cause, untested"; bar E not met. Chase through the summary, the distillate and
        the index.
    - **Conclusion.** *Corrected — net favourable.* Against the released student, the objective gains on scene kNN, both
        scene fine-tune rungs and the linear rung on both tasks; weather kNN loses. Its linear gains hold with both sides'
        layers chosen out of sample. Against its own frozen start it reads above zero on both tasks. So the near-uniform
        target has no missing gain to explain; whether it holds the objective back stays untested. Bar E's miss is stated
        with what it costs: the arm has no gate, and its read is a lead. The bar asked a 3-class canary to confirm a
        collapse, which P1.1.1 had shown it barely sees ([P1.1 audit](../P1.1/audit.md), C4). That explains the miss and
        does not lift the bar. Beside it stands a post hoc read against healthy bands, in which the projector's signals
        call both switches. See [P1.2.5, Part E](P1.2.5.md#the-collapse-control-and-dinos-objective-e).

- **B7 — Exploratory Part F findings travel into the claim's scope.**

    - **Issue.**
        - The P1.2 summary's scope reads "two tasks plus small objects". The claim is read on DINO-init SimSiam, which gains
            on 1 of 15 F1 tasks. The small-object breadth is MAE-init JE's, exploratory and uncorrected.
        - "5 of 15, on small objects": three are sub-patch bins; pedestrian and rider gain at any size.
        - "Within one pass the gain carries and holds" loses "exploratory" in the distillate, and sits beside "gives a
            little back" (DINO-init SimSiam's pooled scene +2.9 → +2.2, daytime +2.7 → +2.1, neither significant).
        - "One window of the ~200 read excludes zero, about what chance gives": there are two, out of about 364, where
            chance gives about 18. The windows are far quieter than chance, which says their uncorrected intervals are
            conservative or correlated, not that one hit is chance.
    - **Remediation.** `[wording]` Keep "exploratory, uncorrected" and the arm's name with every Part F finding that
        leaves the detail doc. Take small objects out of the claim's scope sentence.
    - **Conclusion.** *Corrected — claim downgraded.* Small objects leave the claim altogether: no arm keeps a linear gain
        on sub-patch objects after a correction at 5%. Every Part F finding that leaves the detail doc carries
        "exploratory, uncorrected" and its arm's name.

- **B8 — MAE's results read broader than they are.**

    - **Issue.**
        - "MAE … every rung of both tasks" (P1.2.1, the index row, the distillate), "worse on everything" (the summary): on
            traffic light, kNN, linear and 10-shot do not exclude zero, and by stratum traffic light gains at dawn/dusk (kNN
            +0.019). P1.2.0's "every MAE rung" holds on scene only.
        - "Most of the loss arrives in the first hundred steps": 49% on linear, 57% on kNN; "about half".
        - "Leaves the early blocks intact (block 4: +0.001)" holds on the linear rung; on kNN every block loses (block 4
            −0.038).
        - The summary calls P1.2.2's FAIL "a No-Go for adapting MAE"; the detail doc says No-Go was only the design-time
            meaning, and MAE stays in the programme. A3 may move the FAIL itself.
    - **Remediation.** `[wording]` Scene-scoped, "about half", linear-scoped; the summary takes the detail doc's framing.
    - **Conclusion.** *Corrected — claim downgraded.* MAE loses on every scene rung, and on traffic light on every rung
        but kNN (its fine-tunes read at 40 draws). More than half of the scene loss comes in the first hundred steps. The
        loss is smaller in the early blocks, not absent. The summary takes P1.2.2's framing: a FAIL, not a No-Go, and MAE
        stays in the programme.

- **B9 — The off-domain controls are not as clean as their names.**

    - **Issue.** Places365's exclusion list keeps 26 urban-exterior classes (`building_facade`, `plaza`, `shopfront`,
        `skyscraper`, `village`, `market/outdoor` and others): 7.9% of eligible images, about 4.4k of the 56k drawn, many
        with streets and cars. COCO's filter works on ten object classes, so street scenes with only people pass: 3.3% of
        the drawn images' captions mention a street, road or traffic (13.8% in all of COCO). Both leaks make the controls
        more like BDD, so they work against STREAM-SPECIFIC; the verdicts are conservative. But "road-free scenes
        reproduce all of the scene gain" (P1.2.5, MAE-init JE) may partly be road content, and "without street content"
        overstates.
    - **Remediation.** `[wording]` "with road and driving categories removed; some urban street content remains (about 8%
        / 3%)" wherever the controls are named. `[defer → Phase-1]` A tighter filter for any control P1.3 reruns.
    - **Conclusion.** *Clarified — no verdict change.* The controls read "road and driving categories removed; some urban
        street content remains (about 8% / 3%)". The leaks work against STREAM-SPECIFIC, so the verdicts are conservative.
        A tighter filter is carried to any control P1.3 reruns.

- **B10 — Doc accuracy: numbers and sentences that do not match the artifacts.**

    - **Issue.** None changes a verdict.
        - *P1.2.0:* the screen's traffic-light kNN reads 0.600 (artifact 0.577); "the canary agrees in sign throughout"
            (several MAE and JE rows flip); "weather is the runner-up" (car's headroom is larger, on 172 frames); the
            ceiling's "20 epochs" ran as 1,900 steps.
        - *P1.2.1:* "the one rung where correlation costs is JE's kNN" (scene 10-shot walk − IID −0.034, as large); three
            intervals stale by 0.001–0.002.
        - *P1.2.2:* "traffic light +0.031 to +0.048 from block 8 on" (block 9 +0.022); a JE-linear repeat used as the noise
            yardstick for MAE fine-tune arms.
        - *P1.2.4 and P1.2.1:* "five of the eight rungs" under the protections recipe is six; "kNN and few-shot turn
            positive" (10-shot crosses zero; traffic-light 100-shot was already positive); "only one lever beat P1.2.1's
            recipe" (interpolation did too); 0.607 (0.606); B1's SDs are population SDs, unstated.
        - *P1.2.5:* "scene peaks mid-drive on both passing arms" (MAE-init JE's highest read is at the end); "where a gain
            appears it appears early" (MAE-init JE's traffic light pays at 1,269); "no night gain while in night" (two panel
            windows do); "weather … at the edge" (p 0.13); the selection set "read on every panel task" (scene only);
            `walk_segments.json` totals 53,485 frames against 53,903; projector RankMe "30%" (28%); the canary hint (+5.4 /
            −3.2) has no promoted series.
        - *The summary:* "about 2 points" in the takeaway against "about 4 on scene" above; road-free scenes reproduce
            "part" of MAE-init JE's protected gain (all of it on scene).
    - **Remediation.** `[wording]` Correct each in place.
    - **Conclusion.** *Clarified — no verdict change.* Each listed number and sentence is corrected in place.

## C. Internal tensions

- **C1 — Read by the index's kNN rule, the DINO recipe P1.3 inherits shows a forgetting warning; by P1.1.4's label it
    does not.**

    - **Issue.** P1.2.5 carries DINO-init SimSiam at 9e-5, chosen by scene linear alone. At the end of one pass, scene kNN
        reads −5.5 and the 100-shot scene fine-tune −2.6, both excluding zero. The index's lasting rule reads kNN "as a
        forgetting warning when a fine-tune rung drops with it". Read literally, against the frozen start, the carried
        recipe shows that warning on scene within one pass. But P1.1.4's label, the project's rule of record, reads a fire
        against the arm's healthy bands (IID drives on the same recipe), not against the frozen start. So the two rules
        disagree on the same numbers, and the index paraphrase is the looser one. Separately, the P1.2.5 Insights say "a
        recipe chosen on the linear rung spends the others", the handover still calls the costs "not benign" and "the
        clearest forgetting signal", and the index row and the summary report only the kNN cost.
    - **Remediation.** `[decision]` P1.1.4's label (rule B) is the rule of record for P1.2 too, with its `trainability`
        flag; the index paraphrase follows it, with "and kNN quiet" kept. Under it, the 9e-5 costs against the frozen
        start are recipe costs on leg (a)'s ladder, not degradation, and the recipe stays. `[wording]` P1.1.4 sets the
        label out in one place; the index's lasting rule states it in full; P1.2.5's handover and the P1.3 rows drop the
        forgetting framing; every summary level names the fine-tune cost beside the kNN cost, as recipe costs.
        `[analysis]` Re-score P1.2's walk − IID costs under the label: gate verdicts, takeaways and judgements.
        `[new runs]` Fine-tune the 9e-5 recipe's IID ends (40 draws, with A3's re-read), so the label can read its kNN
        cost.
    - **Conclusion.** *Clarified — no verdict change.* P1.1.4's label is the rule of record, stated in full in the index,
        and every summary level names the fine-tune cost beside the kNN cost; under it the 9e-5 recipe's costs are recipe
        costs, and the recipe stays. Against IID, the 9e-5 walk cost reads `geometry`, and P1.2.1's hybrid takes the
        second route to `degradation`. The protected MAE-init JE repeat gets no label: its kNN drop is not clear against
        all 15 IID drives of its recipe, and its fine-tune drop alone is too small for one. The unprotected repeat stays
        undetermined, since its IID drives were never fine-tuned. No walk − IID contrast survives a correction, so all are
        leads. See [P1.2.5](P1.2.5.md#walk-against-iid-secondary).

- **C2 — P1.2.1's ladder claims meet their own repeat.**

    - **Issue.** Part G2 re-ran P1.2.1's recipe under P1.2.5's conditions. The linear PASS replicates (+0.020, +0.032).
        The rest does not: traffic-light 100-shot reads +0.008 (−0.005, +0.021) against +0.019; scene kNN −0.042, not
        "flat"; scene 10-shot −0.031. So P1.2.1's "three of eight rungs" is two of eight on the repeat, and with A3 its
        fine-tune statements soften further. "Kept the linear gain, at about this substudy's size" holds on scene only
        (traffic light +0.022 protected, +0.032 unprotected, against +0.040).
    - **Remediation.** `[wording]` P1.2.1's ladder sentences read their repeat naturally, with a pointer, in the detail
        doc, distillate and index row.
    - **Conclusion.** *Corrected — claim downgraded.* On the linear rung P1.2.1's recipe is INCONCLUSIVE, and its repeat
        shows no clear traffic-light gain and a larger scene loss. The repeat also shows clear scene fine-tune costs. At
        40 label draws (A3), P1.2.1's own 100-shot effects hold, small and split. P1.2.1's ladder sentences point to Part
        G2.

- **C3 — Is DINO's own objective carried forward or not?**

    - **Issue.** The index's Methodology, P1.2.5's handover, its distillate and the summary say DINO's own objective "is
        not carried forward". The index's P1.3 rows say DINO-init DINO joins P1.3 as a fourth explored arm, "best on
        fine-tuning", decided in P1.1.4 (P1.1 audit, D5). The index contradicts itself. And A2 puts the fourth arm's
        rationale in question.
    - **Remediation.** `[wording]` P1.2's docs record the decision P1.1.4 made, naturally and with a pointer, rather than
        re-make it: P1.2.5's handover and distillate, the P1.2 summary and the index's Methodology. Flag A2's outcome (the
        student read) to P1.1.4's and P1.3's owners, as evidence bearing on the fourth arm. This audit does not edit
        P1.1.4's decision.
    - **Conclusion.** *Clarified — no verdict change.* P1.2's docs record P1.1.4's decision: DINO-init DINO is P1.3's
        fourth arm. A2's read, which supports it, is flagged to P1.1.4 and P1.3.

## D. Structural gaps

- **D1 — Continuing to learn is not yet separated from adapting once.**

    - **Issue.** Leg (a) asks whether an online-adapting backbone beats the frozen floor, because "if it does not, there
        is nothing to protect". On a fixed domain, where order does not matter (the walk gains as much as IID), learning
        on the stream equals one offline adaptation on in-domain data. If adapting once and freezing does as well, the
        loop again has nothing to protect. P1.2's docs say this, and list the control as a *candidate* P1.3 sub-study. The
        test needs a stream that shifts, which is P1.3's data, so it cannot run on P1.2's split.
    - **Remediation.** `[analysis]` A first read from P1.2's own checkpoints: frozen copies of mid-drive checkpoints as
        arms that adapt once, or a few times on a refresh schedule, compared with the drive that keeps learning, within
        one pass. `[decision]` Make "continuing vs adapting once or a few times" a pre-registered ablation in P1.3.5, with
        its schedule and split fixed before reading, rather than a candidate. The full test needs P1.3's longer, shifting
        horizon, so it moves forward rather than reopening P1.2.
    - **Conclusion.** *Valid concern — carried to Phase-1 (P1.3).* A first read from P1.2's checkpoints, exploratory,
        uncorrected and designed after the results. On the linear rung, continuing into a new regime pays on no recipe. It
        pays on the 10-shot rung alone, on protected DINO-init SimSiam, at a cost in geometry. At 9e-5 one refresh after
        the shift captures all of that gain; at 3e-5 the gain shows after one refresh only. P1.3.5 runs "continuing vs
        adapting once or a few times" as a pre-registered ablation. See
        [P1.2.5, F3](P1.2.5.md#gain-by-object-size-and-frequency-and-by-regime-f-exploratory).

- **D2 — Leg (a)'s init-dependence is half delivered.**

    - **Issue.** The exit gate asks for leg (a) "across start quality — pretrained starts of differing strength (P1.2)
        plus a lightly pretrained one (P1.5)". P1.2 delivers two pretrained starts. The summary's "the exit gate's
        adaptation test passes" does not say the lightly pretrained start is still owed.
    - **Remediation.** `[wording]` "passes for pretrained starts; the lightly pretrained start is P1.5's" in the summary
        and the index.
    - **Conclusion.** *Clarified — no verdict change.* The summary and the index say which start passes. On P1.2's setup
        leg (a) passes on the MAE start only, on traffic light. It is open for a strong start, and the lightly pretrained
        start is P1.5's.

## E. Conclusions the data supports but the docs missed

- **E1 — B5's kNN deficit against DINO is mostly its final norm.**

    - **Issue.** P1.2.4 and P1.2.5 call frozen DINO and the supervised ViT-B "stronger floors than B5, most of all on kNN
        (by 4–7 points)". Read just before its final LayerNorm, B5's scene kNN is 0.637, level with DINO's 0.636 at its
        output. So the kNN gap is mostly how MAE's output is read, not what the encoder holds. It also bears on P1.2.5's
        motivation ("a reviewer's first question is whether adaptation still pays when the start is already strong").
    - **Remediation.** `[analysis]` Falls out of B1's per-block floors. `[wording]` P1.2.4's and P1.2.5's floor sentences
        carry it.
    - **Conclusion.** *New supporting finding.* At each floor's chosen layer, B5's scene kNN gap to DINO shrinks from
        about 7 points to about 2 (1.7–2.2 by rule), and all four floors read scene linear within a point of each other;
        on traffic light they spread over about two. P1.2.4's and P1.2.5's floor sentences carry it. See
        [P1.2.4](P1.2.4.md#the-floors-a2-and-the-floor-test) and [P1.2.5](P1.2.5.md#the-gain-against-layer-chosen-floors).

- **E2 — Re-scored by P1.2.5's seed-level rule, two earlier counts change; and the bootstrap is the right judge where
    the two disagree.**

    - **Issue.** P1.2.5 reports the seed-level test beside the bootstrap and requires the claim to say where they
        disagree. Applied to P1.2.4: its floor test against DINO passes the seed-level test on traffic light too (p
        0.016), against "not on traffic light"; its 10-shot rungs fail it (p 0.19 and 0.054). P1.2.1's gate holds.

        The docs report the disagreements but never say which test to trust, and the seed-level test keeps passing where the
        bootstrap does not (P1.2.5's breadth: 3 of 4 against 0 of 4). The reason is in how each test treats the evaluation
        images:

        - *The seed-level test* compares five per-seed means, all scored on the same val images. Image noise is shared by
            every seed, so it never shows in the seed-to-seed spread. The test is conditional on this val set, and reads too
            confident for a claim about new images.
        - *The bootstrap* resamples the images as well as the seeds, so it carries that noise. At 5 seeds it covers properly
            (A4's simulation: 0.95–0.97).

        So the pre-registered choice, where the bootstrap decides, was the sound one, and a seed-level pass the bootstrap
        does not share overstates. This is reasoning on the tests' construction plus A4's simulation, not a new
        measurement.

    - **Remediation.** `[wording]` P1.2.4 reports both disagreements. Where P1.2.4 and P1.2.5 report a seed-level pass the
        bootstrap does not share (breadth, the floor test on traffic light), one sentence says why the bootstrap decides.
        That holds at five seeds; at three, where A4 finds the bootstrap under-covers, a claim needs both tests.

    - **Conclusion.** *Clarified — no verdict change.* At five seeds the bootstrap decides, and one sentence says why
        wherever a seed-level pass is not shared by it. On the linear gains the verdicts rest on, the frames cause most of
        the noise, and there it errs on the cautious side. Where whole drives cause it, its 95% intervals cover less than
        95% ([P1.3.0](../P1.3/P1.3.0.md#what-todays-instruments-can-detect)). At three seeds, where it under-covers, a
        claim needs both tests. The 10-shot disagreement was a three-draw read: at 40 label draws, draw-aware, the
        bootstrap clears both 10-shot rungs ([P1.2.4](P1.2.4.md#the-confirmation-bdd-val-5-seeds)).

## F. Forward and backward pointers

- **F1 — "The daytime slice keeps its gain" meets P1.1.4's referee.**

    - **Issue.** P1.2.5 reads, within the walk, no loss on the daytime slice after the stream leaves it: "forgetting, if
        it comes, needs a longer horizon" (Insights, distillate, summary, index row). P1.1.4 read MAE-init JE's walks
        against their IID control at every checkpoint, and found a referee-confirmed loss on the regime behind: daytime
        scene linear 1.8 points below IID at step 1,269 (p 0.004) and 1.4 at the end (p < 0.001). The two contrasts differ
        (change within the walk against walk minus IID), so both can hold. But P1.2.5's sentence reads as "no forgetting
        within one pass", which the later read does not support.
    - **Remediation.** `[wording]` Reword to the within-walk contrast it measured, with a pointer to P1.1.4's
        walk-minus-IID loss; chase through the distillate, summary and index row.
    - **Conclusion.** *Corrected — claim downgraded.* The sentence reads the within-walk contrast it measured, with a
        pointer to P1.1.4's walk − IID read on the past regime. That read shows a loss at C = 1 only. At a C of each
        encoder's own none is established
        ([P1.1.4](../P1.1/P1.1.4.md#how-much-the-reads-depend-on-the-probes-regularization)). So P1.2's drives show no
        clear past-regime loss on the linear rung against their control.

- **F2 — Stale citations and handovers, carried from the P1.1 audit.**

    - **Issue.**
        - *The fine-tune ceiling (P1.1 audit, A3).* P1.2.0 puts the scene ceiling at "~0.74 under P1.1.0's longer fine-tune
            (0.69 under this substudy's protocol)" and reads its +0.06 headroom against P1.1.0's +0.11 as "headroom depends
            on the fine-tune protocol"; P1.2.1 repeats it. P1.2's screen reads the final step, P1.1.0's corrected ceiling
            the selection-picked epoch (0.72–0.74). The difference is where the fine-tune is read, not its length. Against
            +0.09–0.11, P1.2.1's scene share is about a quarter, not 45%.
        - *The MDD (P1.1 audit, B2).* P1.2.1 sets its 0.02 bar against "P1.1.0's minimum detectable gap 0.02–0.045". After
            the P1.1 audit, that limit holds only for a loss sustained over the whole drive, read on the canary. A loss
            confined to the drive's end needs about twice the gap. P1.2.1's gate also reads val at the drive's end, not the
            canary, so the citation does not size its bar. The bar itself stands.
        - *The readers.* P1.2.4's "building that reader is one of P1.3's first obligations", P1.2.5's "two health-signal
            reads designed here" (DINO's bands, the hybrid's label-free reader) and the summary's "readers P1.3 must build
            first" now belong to P1.1.4 (DINO's bands, label-side reading on every arm) and P1.6 (the label-free channel).
        - *The canary's power.* P1.2.5's "a loss of the gain would be hard for the live monitor to see" leans on P1.1.1's
            canary; P1.1.4 made the referee the judge, with a 2-point past-regime target.
        - *DINO's objective* (C3).
    - **Remediation.** `[wording]` Each reads its later finding naturally, with a pointer; chase through the distillates,
        the summary and the P1.2 index rows.
    - **Conclusion.** *Clarified — no verdict change.* The ceiling, the MDD, the readers, the canary's power and DINO's
        objective each read their later finding, with a pointer. P1.2.1's bar does not move.

- **F3 — Later docs that lean on P1.2 claims this audit moves.**

    - **Issue.**
        - *The index's "What Phase 1's own studies changed":* the kNN-erosion rule (B4), "the protections leave the linear
            gain unchanged" (B5), "DINO's objective moves the kNN read" (A2).
        - *P1.1.4:* DINO-init DINO calibrated and admitted as a fourth arm on its fine-tune gains (A2, C3).
        - *The P1.3 rows:* "the gain (2–4 points)" against B1's floor; the carried recipes (C1); the continuous-versus-once
            candidate (D1). One of them also keeps the superseded kNN rule ("a forgetting warning when a fine-tune rung
            drops with it", C1) and "kNN erodes late in every SimSiam-objective drive" (B4).
        - *The p1-findings deck:* its P1.2 slides read the summary's wording.
    - **Remediation.** `[wording]` The index bullets and P1.2's rows here. P1.1.4, the P1.3 rows and the deck are flagged
        with the remediated wording, for their owners.
    - **Conclusion.** *Clarified — no verdict change.* The index bullets, P1.2's rows and the p1-findings deck's P1.2
        slides carry the remediated wording. P1.1.4 and the P1.3 rows are flagged with it, for their owners.

## G. Disposition

**P1.2's claim is Weak for strong starts: adaptation pays for the weak start (MAE-init) only.** The level is P1.2.5's,
by its own table; P1.2.4's *Weak* belongs to another table and means something else (B2). One gain passed its gate.
MAE-init JE with the protections beats its own frozen start on traffic light, on the linear rung, by about a point, in
two sets of drives (+1.3 in P1.2.4, +1.2 in P1.2.5). So leg (a) passes on that start only, and is open for a strong one.

Two rules fixed before the data they judge decide the level. An arm trained with DINO's objective is read as a gate only
if the collapse control fires, on the signals and on the canary (bar E). The projector's signals fired and the canary
stayed quiet, so DINO-init DINO has no gate. DINO-init SimSiam's gate is read at the rate its three-seed grid chose,
9e-5, and is INCONCLUSIVE there ([P1.2.5](P1.2.5.md#interpretation)).

"Weak" says what was shown under those rules, not that strong starts do not gain. P1.2 leaves two leads on the DINO
start, and P1.3 tests both on fresh seeds. DINO-init DINO reads above its own frozen start on scene and on traffic
light, by 1.5 points each (p 0.0002 and 0.0007). DINO-init SimSiam does at 3e-5, by 0.8 and 1.7. With each side read at
its best layer, only the traffic-light gains stay clear. "Best layer" means out of sample: the layer is chosen on one
half of the evaluation images and scored on the other half, averaged over many splits.

Three things are not shown. No arm beats the best frozen encoder on the pre-registered reads. No arm gains more on scene
from driving data than from generic photos, and on traffic light the advantage is about a point and not clear for every
recipe. And DINO-init DINO, the best-supported lead, had no generic-photo control. Every point A1–F3 is worked. No
result rests on a bug, and every report re-runs from its documented command.

What landed:

- **Code (A1, A5, A6, and the engineering in A2 and A3).** The latent defects are fixed, each under a test, with P1.2's
    behaviour as run kept as the default wherever a fix would move a read. Analysis refuses to overwrite promoted
    reports. The bootstrap carries a label-draw level. DINO's student starts as a copy of the teacher, certified at zero
    rate.
- **The three result-moving reads (A2, A3, B1).** The student floor, the 40-draw read and the layer-chosen floors. Each
    sharpened what its gate verdict means.
- **Two small analyses (B2, C1).** P1.2.1's recipe floor-tested with an interval, and P1.2's walk − IID costs read by
    the logic of P1.1.4's label.
- **The claims, narrowed to what they earn (B3–B10, C2, D2, E2, F1–F3).**
- **Tensions resolved by recording decisions made elsewhere (C1, C3).** P1.1.4's label, and its fourth arm.
- **A first read of the structural gap (D1),** from P1.2's own checkpoints.
- **The p1-findings deck (F3),** whose P1.2 slides take the remediated wording.

**The status of record.** P1.2.0, P1.2.2, P1.2.4 and P1.2.5 keep their ✅ as completed work. P1.2.1 is ✅\*: JE's gate is
INCONCLUSIVE, and MAE's FAIL describes that recipe. **P1.2 closes ✅\*.** The asterisk carries three qualifiers:

- the claim is in-domain adaptation, on a fixed domain (D1);
- it covers one weak pretrained start; on a strong one P1.2 has leads, and the lightly pretrained start is P1.5's (D2);
- it is measured against a model's own frozen start: no arm beats the best frozen encoder on the pre-registered reads,
    and driving data is not shown to be needed (B1, B2). Most kNN comparisons with the floor hold only against its
    output readout. The exceptions hold with each side at its best layer: DINO's own objective's kNN gain, the kNN
    losses of the unprotected drives, of P1.2.1's hybrid and of MAE
    ([P1.2.5](P1.2.5.md#the-gain-against-layer-chosen-floors)), and the repaired MAE's small kNN shortfall
    ([P1.2.2](P1.2.2.md#the-repaired-recipe-read-per-block)).

Decided while the audit was worked:

- **The claim follows its table and its bars as written (A2, B6).** Bar E is not lifted, though the canary was a poor
    instrument for it, and DINO-init SimSiam's gate stays at the rate its grid chose.
- **P1.2.1's JE reads INCONCLUSIVE (C2).** Which side of the bar its p lands on depends on the bootstrap's random seed.
- **P1.2.2's record follows the 40-draw read (A3).** More draws is the same measurement with less noise.
- **P1.1.4's label is the rule of record for P1.2 too (C1).** The 9e-5 recipe's costs are recipe costs, and it stays.
- **Adapt-once is a pre-registered P1.3.5 ablation (D1),** not a new substudy.
- **P1.2 records the fourth arm; P1.1.4 owns it (C3).**
- **At five seeds, the bootstrap decides where it and the seed-level test disagree; at three, a claim needs both (E2).**
- **The LayerNorm epsilon and MAE's pixel target are recorded, not changed (A5).**

Carried forward:

- **To P1.3,** collected in [P1.3's design notes](../P1.3/design.md#where-each-carried-item-lands):
    - Read every encoder at a C of its own, and pre-register one out-of-sample readout-layer rule for every encoder,
        adapted and frozen alike, and read kNN at the output and at the chosen layers, as evidence for the selection
        filter's layer (B1).
    - Test the two leads on the DINO start on fresh seeds, since leg (a) is open there (A2, B6).
    - Read each fine-tune rung with tens of label draws, scored draw-aware (A3).
    - Switch on the audit's fix flags: the bootstrap's draw level, the EMA's bias correction, the decoder's weight decay,
        the isolated fine-tune RNG and the cap after the scene filter (A3, A5).
    - Run "continuing vs adapting once or a few times" as a pre-registered ablation, its schedule and split fixed first
        (D1). P1.2's read of it is exploratory.
    - Run DINO-objective drives with the student-copy fix, which is certified, and read DINO-init DINO without the drift
        (A2).
    - Check fidelity to the reference before the first read: frozen features against the released implementation's, recipe
        defaults against the reference recipe, deliberate deviations recorded (A5).
    - Read the fine-tune rungs on IID drives too, so the label can tell geometry from its second route (C1).
    - Use a tighter off-domain filter for any control it reruns (B9).
- **To P1.1.4's and P1.3's owners:** A2's student read, which supports the fourth arm.
- **To P1.5:** the lightly pretrained start, leg (a)'s other half (D2).

**Hand-off recommendation.** P1.3 runs four equal arms: DINO-init DINO with its certified fix, DINO-init SimSiam, the
MAE-started hybrid and MAE. It tunes each recipe again on its own setup, since the 9e-5 rate was chosen at C = 1. It
tests DINO-init DINO against generic photos before it claims anything about driving data. A reviewer who reads P1.2 as
"adapting gave a weak start a small gain over itself frozen, on one task, and left leads on a strong start" reads it
right. One who reads it as "adapting a strong start pays", "adapting beats the best frozen encoder", or "continuous
learning beats freezing", over-reads it.
