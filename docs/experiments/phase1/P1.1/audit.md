# Audit — P1.1.x learning to read degradation (2026-11-11)

Peer-review audit of the four P1.1 sub-studies: **P1.1.0** (the healthy-movement null and canary power), **P1.1.1** (the
single-drive reading rule), **P1.1.2** (the label-free lens screen) and **P1.1.3** (the CKA-drift deep dive). Section G
also audits **P1.1.4** (the reading foundation for P1.3's setup), which this audit opened. The audit reads them against
their detail docs ([`P1.1.0.md`](P1.1.0.md), [`.1`](P1.1.1.md), [`.2`](P1.1.2.md), [`.3`](P1.1.3.md)), their summaries,
the study summary ([`index.md`](index.md)), the [phase index](../index.md), and the promoted artifacts under
[`artifacts/`](https://github.com/aidotse/cafl4ds/tree/main/docs/experiments/phase1/P1.1/artifacts/).

The code was reviewed as it ran (commit `818dcd4`, the tip of `feat/P1.1`). The shared modules were also read as they
stand at P1.2's close (`87643ae`), to check that P1.1's documented commands still compute what they did. Later studies
enter only as forward pointers, where a later result qualifies a P1.1 claim: P1.2.2's decoder (C1), the kNN erosion over
a full pass (P1.2.1, P1.2.5; C3), P1.2.5's collapse control (C4), and P1.2.5's handover on how recipes are judged (C2,
C3). P1.1.4 was reviewed at its close (`3e143c0`), on the code with A2's and A5's fixes in.

## Verdict

**P1.1 earns its ✅ on its central claims, and the code behind them is sound.** No result-changing bug was found. The
headline numbers recompute exactly from the raw corpora: the permutation p-values and MDDs, the reading rule's four
panel thresholds and fresh-seed maxima, the damage rebuilds, and P1.1.3's sign-flip test (*t* 35.14, *p* = 1/32). Every
analysis re-runs from the raw outputs to the promoted report, bit for bit or to float32 noise. The reading rule is built
to false-alarm 5% of the time. In a larger simulation than the unit tests run, it holds about that level.

The weaknesses sit in the claims, not the code, and fall into three groups.

- **One claim is in-sample.** P1.1.3's "the middle blocks catch 4 of 5 forgetting arms without their twin" is scored on
    the same data the blocks were chosen on. Read on all 12 blocks, it is 3 of 5 (B1). With the blocks re-chosen on four
    pairs and scored on the fifth, it holds at 4 of 5. That count rests on a small null.
- **Several numbers carry a wider scope than their test supports.** The *canary* is the cheap labelled check read live
    during each drive. Its minimum detectable gap (MDD) bounds sustained gaps only (B2). "≲10% false alarms" is a point
    estimate with a wide interval (B3). The fine-tune ceiling is read at its best epoch on the set it scores (A3).
- **Later evidence has moved under three conclusions, and P1.1's docs mostly do not say so.** Every MAE reading carried
    the undersized decoder P1.2.2 later found, including the well CKA drift is anchored to (C1). "Benign" JE compression
    rests partly on a canary P1.1.1 itself shows is weak on collapse (C3). And the backbone-RankMe discriminator has a
    knob it calls benign while the projector collapses (C4). Only P1.1.0 points forward to the later evidence (F1).

The largest open item is structural. P1.1's job was to earn the right to read P1.3's runs. But P1.3's setup differs:
three arms and possibly a fourth (D5), forgetting read on two JE arms (DINO-init SimSiam and MAE-init JE), new recipes
that P1.3 will retune, and a longer horizon. So every number P1.1 hands to P1.3 was measured on a setup P1.3 does not
run (D1, D2). Two pieces were never built. No plan states the power that the referee, P1.2's readout ladder, needs on
past regimes, where forgetting shows first (D3). And P1.1's label-free forgetting reader serves MAE, while P1.3 reads
forgetting on JE, where P1.1 found none (D4). This is foundation work, so it stays with P1.1 rather than passing to the
study that depends on it. This audit opens a fifth sub-study for it, **P1.1.4**, which rebuilds the reading tools on
P1.3's setup. P1.3 reads degradation only once its arms' readers pass P1.1's bars.

**P1.1.4, audited in turn (G), earns its gate but not all of its findings.** Its code is sound, and every report
reproduces. The label-side bars it hands P1.3 hold. One of them sits at its limit, beside a check that was never read
(G5). Two of its readings of the canary do not survive. The canary's apparent under-reading of the walk's kNN cost is
mostly a mismatch in time-of-day weights (G2). And the walk's loss on the regime still ahead is not confirmed on the
referee, which shows only a small lag there, early in the pass (G6). Its label-free passes are qualified: DINO-init
DINO's is provisional (G8), and MAE's has no specificity anchor (G9).

*After remediation: every point is worked, and no verdict moved. P1.1.1's "benign" lost its backbone leg (C5) but gained
a collapse control for the reversion it rests on (C6). P1.1.0–P1.1.3 keep their ✅ on narrower wording. P1.1.4 keeps its
✅\*, with G5's missing read in and two of its canary readings corrected. What P1.3 inherits is a label-side reading
method, ported to its setup, with a referee of known power. P1.1 closes ✅\*.*

## Strengths

- **The numbers reproduce.** Two independent reviews recomputed the load-bearing statistics from the raw `health.csv`
    and the promoted lens values, and every one matched the reports and the docs.
- **The matched control is exact.** The *walk* streams the drive one regime after another, and its IID control shuffles
    it. Rebuilt on the real BDD labels, the IID control delivers the walk's frames at the walk's batch sizes and step
    count, at every overlap level and seed. The probes and selection set never touch the drive, or the well it starts
    from.
- **The statistics were designed, not improvised.** An exact 252-split permutation test with the maximum taken inside
    each split. A reading rule whose leave-one-out refits bands *and* threshold. A sign-flip test that pays for its
    52-reader search inside the test.
- **Pass bars were fixed before the data.** P1.1.3 wrote each item's bar down first and reports its fails as plainly as
    its passes. Items 1, 2 and 4 close off three routes, which is real value for P1.3.
- **The specificity control is a genuine contribution.** It is one arm with a large weight change and no canary cost,
    and it sorted eleven candidate readers. It is the surgical analogue of P0.5.3's dose-down, and it should carry into
    every future reader screen.
- **The docs are candid about limits.** Short horizon, one well per familiarity level, surgical damage that screens but
    cannot certify, and a forgetting event that was shallow and recoverable.

## A. Code validity

The code audit ran first, in six parts: the data and stream layer, the instruments, the statistics, branching and
warm-up, the P1.1.2 / P1.1.3 analysis scripts, and a full re-run of every analysis from the raw outputs.

**Assessment of affected claims.** No claim rests on a bug. One code-level choice changes a published number mildly
(A3). The rest are latent defects that P1.1's settings do not trigger (A2), a noise floor worth stating (A4), and two
analyses that need hand-patched paths to re-run (A5). Nothing needs to be re-run before the rest of the audit proceeds.

- **A1 — No result-changing bug; the load-bearing numbers recompute from raw data.**

    - **Issue.** Checked and found correct:
        - *The stream:* IID exactness, RNG isolation of the shuffle, probe and selection-set disjointness, the drive
            bit-identical across overlap levels, the resumed tail, the recovery pool.
        - *The instruments:* debiased CKA against Kornblith's reference (to 1e-8 at P1.1's three shapes), plain CKA,
            Procrustes, TwoNN against `skdim`, RankMe, the canary's fit/score split and balance, drift anchoring.
        - *Block indexing:* 1-based, so "blocks 4–11" and `block08` mean what the docs say; `block12` is the last block
            before the final norm, and `backbone` is the monitor's surface.
        - *The statistics:* the permutation test, the MDD formula, the reading rule's bands, Gumbel threshold and
            leave-one-out.
        - *Wells and branches:* a well saves and reloads the whole method; damage touches only the stated weights; dose 0 is
            a no-op; the global RNG is untouched; no state leaks across a seed ensemble.
        - All P1.1 unit tests pass on the as-run tree. The shared modules at P1.2's close leave P1.1's computations
            unchanged at its settings.
        - *The reproduction:* all six analysis scripts were re-run on the as-run code from the raw outputs. Four reports are
            bit-identical to the promoted ones (both null reports, the reading report, the forgetting-lens report). The
            other two differ only in float32 noise. `analyze_lenses` differs in the encoder-wide weight change (~1e-8
            relative), which shifts MAE's ρ against weight change by ≤ 0.013. `analyze_cka_drift` differs in the recomputed
            per-stratum drift (≤ 2e-4 relative), and is bit-identical given the promoted stratum cache. No verdict, count or
            doc-quoted number changes.
    - **Remediation.** None for correctness.
    - **Conclusion.** *Resolved — strengthens the ✅.* Nothing needed fixing. After A2 and A5, every analysis still re-runs
        from the raw outputs to its promoted report, with every fire, count and verdict unchanged.

- **A2 — Latent defects that P1.1's settings do not trigger.**

    - **Issue.**
        - `twonn_id` claims to drop duplicate rows but does not: `torch.cdist`'s matrix-multiply path does not return exact
            zeros. P1.1's probes are distinct images, so no number moves.
        - At a skipped checkpoint, the smoothed canary still yields a *z* from the previous 4 readings. The "persisting" tag
            is read at one such checkpoint (step 118). Calibration and test treat it alike, so the threshold absorbs it.
        - The grid checks compare only the first seed's step list, and `_union` would silently overwrite a duplicated seed.
            The actual corpora share one grid and disjoint seeds.
        - `max_train_per_regime` combined with `well_overlap` swaps in frames the drive never streams. `drop_last=True`
            miscounts the walk's delivered set. P1.1 ran with neither.
        - Cosmetic: plain CKA runs in float32 (error below the rule's log floor); one docstring says debiased CKA can exceed
            1 (it cannot); `cka_reads._run`'s docstring does not match what it counts.
    - **Remediation.** `[engineering]` Fix each with a unit test that would have caught it, before P1.3 reuses the
        modules.
    - **Conclusion.** *Resolved — strengthens the ✅.* Each defect is fixed, with a unit test that fails on the old code.
        No P1.1 number moves, and P1.1.4's reports re-run bit for bit on the fixed modules.

- **A3 — The fine-tune ceiling is read at its best epoch, on the set it scores.**

    - **Issue.** `supervised_ceiling.py` reports `best_drive_bacc`, the maximum over epochs of balanced accuracy on the
        drive pool, which is the scoring set. The ViT-B rows read 0.738 (MAE init) and 0.746 (ImageNet init) at their best
        epochs, against 0.683 and 0.691 at the final epoch. The tiny-ViT supervised rows have the same issue. So the
        "~0.74 practical ceiling", and the wells' "0.11–0.30 below" it, overstate the headroom.
    - **Remediation.** `[analysis]` Report the epoch chosen on the selection set, which the trace already logs, or the
        final epoch. Restate the ceiling as ~0.69–0.74. `[wording]` in P1.1.0. ViT-B still clearly beats the tiny ViT.
    - **Conclusion.** *Corrected — claim downgraded.* `supervised_ceiling` reports the epoch the selection set picks. The
        ceiling restates to ~0.72–0.74, and the wells sit 0.09–0.30 below it. ViT-B still clearly beats the tiny ViT
        ([P1.1.0](P1.1.0.md), the model and the deep wells). The later docs that repeat the best-epoch ceiling go to the
        P1.2 audit (F2).

- **A4 — HPU runs are not reproducible step for step, which sets a noise floor on per-seed twin reads.**

    - **Issue.** Two identical-config seed-0 runs (`dial/je_iid_alpha0.0_lr1e-4` and its `_s012` twin) match exactly to
        about step 101, then diverge by up to 1.7 kNN points and 2.0 RankMe by step 118 (4.4 points at α = 1). Each
        perturbed branch (a *dose*) is read against its *twin*, the same seed's branch at dose zero. The RNG pairing
        between a dose and its twin is exact, but floating-point noise on the HPU is not. Whether `torch.manual_seed`
        seeds the HPU's mask RNG is also unconfirmed. If it does not, a seed's masks depend on its place in the ensemble.
        A dose and its twin would still pair.
    - **Remediation.** `[wording]` State the floor where per-seed twin differences carry a claim: P1.1.1's late-branch
        dents, and P1.1.3 item 4's per-seed excess (−2.0, −7.7, +0.1 points). `[engineering]` Confirm HPU seeding with a
        two-seed order swap.
    - **Conclusion.** *Clarified — no verdict change.* The order swap, run on JE, shows that a seed's drive does not
        depend on its place in the ensemble. It says nothing about MAE's masks: on a card, every seed of an MAE drive
        shares them from the second step on ([P1.3.0](../P1.3/P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)). Float
        noise sets in within a few steps, and puts a floor of about 2–3 points under a single seed's difference. The floor
        stands beside P1.1.1's single-seed dents and beside P1.1.3 item 4. There, seed 0's excess falls within the floor,
        and only seed 1's clears it ([P1.1.1](P1.1.1.md), surgical damage; [P1.1.3](P1.1.3.md), item 4).

- **A5 — Two analyses do not re-run from the documented commands.**

    - **Issue.**
        - `analyze_lenses` rebuilds checkpoint paths by stripping the manifests' `/workspace/` prefix and resolving against
            the working directory. From a tree without `outputs/` and `wells/` it fails on the first checkpoint.
        - The P0.3.9 re-runs' `.hydra/config.yaml` hard-code container mounts (`/mnt/cifar100`, `/mnt/stl10`,
            `/mnt/imagenette`) that do not exist on the host, and there is no CLI override. So `read_forgetting_lenses`
            needs hand-edited copies.
        - Float32 sums depend on the thread count, so two outputs are not bit-reproducible without the promoted caches (A1).
        - Caches land beside their inputs, e.g. `lens_values.json` in the features dir on the share. And when the cache is
            missing, `analyze_lenses`'s defaults (12 workers × 2 threads) oversubscribe a shared node.
    - **Remediation.** `[engineering]` Resolve checkpoint and data roots from config, not from the manifest or the
        recorded mounts; accumulate the weight change in float64; send caches to the run dir; default to a modest worker
        count. `[wording]` Each "How to run" names the roots it needs.
    - **Conclusion.** *Resolved — strengthens the ✅.* Both analyses re-run from their documented commands. Checkpoint and
        data roots come from config, the weight change sums in float64, caches land beside the report, and the default
        worker count is modest. Every fire, count and verdict matches the promoted reports. Each "How to run" names the
        roots it needs.

## B. Over-claims

- **B1 — The middle-block single-drive read on P0.3.9 is in-sample.**

    - **Issue.** Blocks 4–11 were chosen from item 5's paired read, on the same 5 forgetting and 5 healthy arms that the
        follow-up then scores. The PC arms' max *z* (3.79, 5.18, 3.49, 3.00, 4.32) do not depend on the panel. Only the
        threshold does. On the chosen panel it is 4 of 5. On all 12 blocks, all 12 plus the backbone, or blocks 1–11, it
        is 3 of 5, which misses the pre-registered ≥ 4/5 bar. The doc's "the BDD read pays no selection cost" is true of
        BDD and silent on P0.3.9. The paired sign-flip test is unaffected: it pays for its search.
    - **Remediation.** `[wording]` Label the P0.3.9 single-drive read in-sample, and report the unselected panel beside
        it, in the detail doc, the distillate, the P1.1 summary and the index row. `[analysis]` A leave-one-pair-out block
        choice, by item 5's own rule, which is out of sample at 5 pairs. `[defer → Phase-1]` P1.3 pre-registers blocks
        4–11 and scores them on its MAE drives, on the repaired recipe. It takes new data to lift a 5-pair count.
    - **Conclusion.** *Clarified — no verdict change.* Re-chosen on four pairs and read on the fifth, the rule picks
        blocks 4–11 again in four of five folds. The count is 4 of 5, which meets the bar. If the held-out twin is also
        left out of the bands, the threshold inflates and the count is 2 of 5. No held-out twin fires in either version.
        So the block choice survives out of sample, and the count rests on five pairs. P1.3 scores the panel on new data
        ([P1.1.3](P1.1.3.md), item 6; the distillate, the summary, the index row and the P1.3 row).

- **B2 — The canary's MDD bounds sustained gaps, not the test that was run.**

    - **Issue.** The MDD comes from the power of a single-checkpoint, unadjusted two-sample *t*-test. But the canary
        verdicts come from the max-over-checkpoints permutation test, which needs |*d*| ≈ 3.3, not ≈ 2. Injected into the
        real IID seeds, a drop held over the whole drive is caught at 1× MDD. A drop over the last 10 checkpoints needs
        about 2× MDD for 80% power. A final-checkpoint drop is rarely caught even at 2×. So "no loss larger than ~2–4.5
        points" holds for a sustained gap only. There are two smaller slips. The doc calls the contrast "paired", but it
        is unpaired. And it judges the walk's within-arm change (0.629 → 0.618) against the between-arm MDD.
    - **Remediation.** `[analysis]` Report the max-test's power at a few gap shapes (sustained, late, transient).
        `[wording]` Scope the claim to sustained gaps in P1.1.0, its distillate and the summary.
    - **Conclusion.** *Corrected — claim downgraded.* The max-over-checkpoints test's power is measured by injection. It
        catches a sustained loss below the *t*-test's MDD, so that bound tightens. A loss confined to the drive's end
        needs several times more. The claim reads "no sustained loss above a few points pooled". The "paired" and
        within-arm slips are fixed ([P1.1.0](P1.1.0.md), Question 2).

- **B3 — "≲10% false alarms per panel" is a point estimate with a wide interval.**

    - **Issue.** It rests on 1–2 alarms in 15 out-of-sample trials. The 95% upper bounds are 32% (1/15) and 40% (2/15). A
        drive is read on two panels, so its alarm rate is higher than either panel's. The fresh seeds 10–14 also finished
        before the final report that replaced the simulated threshold. The doc scores both methods on "the same check". So
        the seeds were likely out-of-sample for calibration, but not for the choice of method. The simulation supports the
        rule's level, at about 4% mean. So the rule is sound. The empirical claim is loose.
    - **Remediation.** `[wording]` Quote the interval and the per-drive (two-panel) rate beside "≲10%", and note the
        method-choice point. P1.3's recalibration (D1) should pre-register its fresh seeds.
    - **Conclusion.** *Clarified — no verdict change.* The interval, the per-drive two-panel rate and the method-choice
        point stand beside "about one in ten per panel", which stays accepted. The rule's level rests on the simulation.
        P1.1.4's recalibration pre-registered its fresh seeds ([P1.1.1](P1.1.1.md), the false-alarm rate;
        [P1.1.4](P1.1.4.md), Part 1b).

- **B4 — "Spearman over levels, all p ≥ 0.23" does not reproduce.**

    - **Issue.** No committed code computes it. Recomputed from the promoted shallow report, the smallest p is 0.017 (JE
        `linear_acc_daytime`) and several sit at 0.083, out of 82 tests. That is still consistent with no familiarity
        trend, so the conclusion stands.
    - **Remediation.** `[analysis]` + `[engineering]` Commit the computation, and quote its minimum with the multiplicity.
    - **Conclusion.** *Corrected — claim downgraded.* `analyze_null` commits the familiarity trend. The smallest *p* is
        0.017 among 82 exact tests, not "all ≥ 0.23". That is still no familiarity trend, so the conclusion stands
        ([P1.1.0](P1.1.0.md), Question 3).

- **B5 — The warm-up dip is attributed to continued SSL; most of it was fresh heads and an undersized decoder.**

    - **Issue.** P1.1.0's Insights say a pretrained backbone "first loses competence under continued SSL and then levels
        off". But the MAE checkpoint is encoder-only, so the decoder and JE's heads start random at the well. P1.2.0 then
        removed JE's dip and half of MAE's by settling the heads first. P1.2.2 traced the rest to the 64-d × 2 decoder.
        The doc carries this only as a parenthetical in the setup.

        Three inline review comments in P1.1.0 raised the questions. They are answered here:

        - Does the shallow null's "healthy movement" come from a decoder learned from scratch?
        - Is the Insight's dip the random-decoder phase?
        - Why read loss and grad norm from max |*d*|?

        The answers follow. At *drive* start nothing is fresh: the well saves and reloads the whole method, verified key by
        key. At *well* start the heads are fresh. The shallow null's movement is the from-scratch tiny ViT still settling
        as a whole, not fresh heads. One residue remains. The MAE well stopped on competence while its loss was still
        falling (0.70 → 0.64), so its decoder may still co-adapt in the drive. Loss and grad norm are read from max |*d*|
        because the last checkpoint follows a 3-image batch. Both are unchanged with the short-batch checkpoints removed.

    - **Remediation.** `[wording]` Rewrite the Insight to name the fresh heads and the decoder. Add the drive-start answer
        and the decoder residue. Beside the shallow null, say that its movement was the tiny ViT settling, not fresh
        heads. Add the one-clause reason for max |*d*|.

    - **Conclusion.** *Corrected — claim downgraded.* The Insight names the fresh heads (P1.2.0) and the small decoder
        (P1.2.2), not continued SSL. It gives the drive-start answer, the decoder residue, the shallow null's settling
        tiny ViT, and the reason for max |*d*| ([P1.1.0](P1.1.0.md), Insights).

- **B6 — The final-norm "~7× compression" is stated as mechanism.**

    - **Issue.** P1.1.3 says the top block's movement swamps the difference and "the final norm then compresses that
        movement ~7×". `block12` is the pre-norm residual stream. There ViT-B carries a few very large outlier dimensions,
        and plain CKA weights by variance. So part of the "compression" may be the norm removing those dimensions. The
        empirical finding stands: the output cannot separate the arms. The mechanism is untested.
    - **Remediation.** `[wording]` State it as an observation, or `[analysis]` check it by reading `block12` with the
        outlier dimensions removed.
    - **Conclusion.** *Clarified — no verdict change.* The ~7× is stated as an observation, with the outlier dimensions
        named as an untested alternative. That the output cannot separate the arms stands ([P1.1.3](P1.1.3.md), item 5).

- **B7 — Doc accuracy: legs, step 64, overlap, counts and read sets.**

    - **Issue.**
        - Under P1.1's reservation `dawn/dusk·foggy` keeps one training frame. It streams as a 1-frame batch at step 64 (73
            in the shallow sweep), which the loop skips. So the walk delivers 18 legs and trains on 17, and the last short
            batch is 1 frame, not "2–3". P1.1.3's schedule should read dawn/dusk 56–64. `step00064.pt` and `step00065.pt`
            hold the same weights.
        - The skipped batch drops a different frame in each order: walk and IID train on sets differing by 1 of 3,522
            frames.
        - At overlap 1 the well is 99.9% drive frames, not 100%. The run reports record the realized value.
        - P1.1.2's `daytime_end` (`step00055`) precedes the last 3-frame daytime leg.
        - P1.1.2 says CKA drift fired on "three" canary-quiet arms, all σ0.5 IID. The backbone read fires on 4; the fourth
            is σ0.3 IID seed 1 (*z* 5.47, a 3-point dent). "Three" is true of the per-block panel.
        - The monitor's `cka_drift` reads the 405 query images. The lens `cka_drift@backbone` reads 810 support + query. The
            docs do not say which they quote.
        - The leg checkpoints are said to sit "on the Gaudi node's local disk" (P1.1.0, P1.1.1). `outputs/p11*` now link to
            the project share. The promoted configs' `state_dict_path` needs an override to re-run.
    - **Remediation.** `[wording]` Correct each in the detail docs; none moves a verdict.
    - **Conclusion.** *Clarified — no verdict change.* Each inaccuracy is corrected in its detail doc: the 18 legs with 17
        trained, the 1-frame step-64 batch, dawn/dusk 56–64, overlap 99.9%, `step00055`, the fourth CKA fire, which images
        each drift read uses, and the share path with its `state_dict_path` override.

- **B8 — P1.1.1's distillate drifts from its detail doc, and one detail-doc claim runs past its seeds.**

    - **Issue.**
        - The distillate says the canary catches a mid-sized dent "at once". Only large dents (≥10 points) fire at the first
            reading after the damage. At the ~7–8-point threshold, JE fires 4–11 readings late on 5 of 6 seed-runs. MAE
            fires at once on 5 of 6.
        - The distillate says the rule fires only "in the harmful direction". Uniformity is read two-sided on both
            backbones, and the one fresh-seed false alarm (JE seed 12) is uniformity moving the healthy way.
        - The detail doc says the projector-RankMe gap "reopens" on the night leg. It does on seeds 0 and 2. Seeds 1 and 3
            keep closing, and seed 4 barely compressed. Projector uniformity does reopen on all 5.
        - The distillate omits the canary's transient fires on 3 of 5 healthy JE walks, the mid-drive lr switch behind the
            higher-lr finding, and the scope of the power curve (sudden, diffuse damage).
    - **Remediation.** `[wording]` Correct each in the distillate and the detail doc.
    - **Conclusion.** *Clarified — no verdict change.* Each is corrected in P1.1.1's detail doc and its distillate.

## C. Internal tensions

- **C1 — P1.1's MAE carried the small decoder throughout, and only P1.1.0 says so.**

    - **Issue.** P1.2.2 found that the 64-d × 2 decoder pushes ViT-B MAE's last blocks toward pixel detail. It then listed
        the P1.1 readings that rest on that decoder, none re-run with the repaired one:

        - P1.1.0's "MAE resists, again";
        - the canary's measured power on MAE (P1.1.1);
        - the MAE screens of the label-free readers (P1.1.2);
        - P1.1.3's middle-block alarm, whose blocks 4–11 overlap the damaged blocks 9–12.

        P1.1.0 carries the caveat. P1.1.1–P1.1.3 and the P1.1 summary do not. The decoder finding also undercuts the anchor
        argument. CKA drift measures distance from the well, which serves as its anchor. P1.1.2 justifies CKA drift by
        "the well is certified competent, so far from the well means far from good". But in the warm scout, MAE's linear
        read, taken at C = 1, fell from 0.63 at the frozen start to 0.55 settled. So the MAE anchor is a mildly damaged
        model. The screen itself is unaffected: damage relative to the well is still damage. And the re-init-4
        "specificity control" on MAE is not neutral (E1).

    - **Remediation.** `[wording]` Carry P1.2.2's list into P1.1.1–P1.1.3 and the summary, as natural rewording with a
        pointer. Say "most likely", since nothing was re-run. Qualify the anchor claim: competent relative to the canary,
        not to its own frozen start. `[new substudy]` P1.1.4 re-validates the MAE readers on the repaired recipe, with
        drift anchored at the settled-head, large-decoder start.

    - **Conclusion.** *Corrected — claim downgraded.* P1.2.2's decoder caveat sits beside every MAE reading in
        P1.1.1–P1.1.3 and the summary, as "most likely", since nothing was re-run. The anchor is qualified as competent
        relative to the canary. [P1.1.4](P1.1.4.md) reads the MAE readers on the repaired recipe. There per-block CKA
        drift and the middle panel pass, without a specificity anchor (G9). The middle blocks' natural-forgetting evidence
        does not rest on the small decoder: Phase 0's recipe has the full-size one. P1.1.3's damage screen on BDD does.
        P1.3 scores the pre-registered panel on its MAE drives, on the repaired recipe (B1).

- **C2 — The well's competence stop watched kNN only.**

    - **Issue.** The stop reads selection-set kNN. In the warm-up scout kNN held on both backbones (JE 0.53 → 0.55, MAE
        0.53 → 0.53), while MAE's linear read, at C = 1, fell (0.63 → 0.55). JE's fell too, which C = 1 hides: at a C of
        each encoder's own, the deep wells read 4.6 (JE) and 8.0 points (MAE) below their frozen start. kNN reads the
        geometry of the features, and the linear probe reads the information they carry. So "settled" meant settled in
        geometry, not in information. P1.2 later made that distinction a rule ("read geometry and information
        separately"). A drive started mid-slide on linear would inherit the slide. That is the failure the stop exists to
        prevent.
    - **Remediation.** `[wording]` Note in P1.1.0 which read the stop watched, and what it missed. `[defer → Phase-1]` A
        competence stop in P1.3 judges on the linear and fine-tune rungs and holds kNN as a constraint, as P1.2.5's
        handover recommends for recipe choice.
    - **Conclusion.** *Valid concern — carried to Phase-1 (P1.3).* P1.1.0 says that the stop watched kNN, and that it
        missed a linear slide on both backbones. P1.3's competence stop judges on the linear and fine-tune rungs, with kNN
        as a constraint ([P1.1.0](P1.1.0.md), the model and Insights).

- **C3 — "Benign specialization" rests partly on a canary P1.1.1 shows is weak on collapse.**

    - **Issue.** P1.1.1 calls JE's walk compression benign on three legs: it reverts within 10 IID steps, backbone RankMe
        stays flat, and the canary does not move. The first two hold. The third is weak evidence, because the same
        sub-study shows a 2.7× projector collapse costs this canary only 2–5 points. Later evidence also moved. Over a
        full pass, the walk costs JE's kNN against IID at night (P1.2.1). And kNN erodes late in every SimSiam-objective
        drive (P1.2.5). Both are on a longer horizon, so they do not contradict P1.1.1. But "benign" is a 119-step
        verdict. And "benign" was judged without a fine-tune read. P1.2.5's Part G later found a kNN loss that was not
        benign: the rate that cost kNN cost fine-tuning too.
    - **Remediation.** `[wording]` Scope the verdict to the horizon, and to the reversion and backbone-rank evidence. Add
        a pointer to P1.2.1 / P1.2.5's kNN erosion, and say no fine-tune rung was read. `[new substudy]` P1.1.4 splits the
        canary into information (linear) and geometry (kNN) panels, and counts a kNN fire as degradation only with a
        fine-tune drop beside it.
    - **Conclusion.** *Corrected — claim downgraded.* "Benign" is a short-horizon verdict that rests on the projector's
        reversion. The backbone-rank leg did not hold (C5). The reversion has a collapse control (C6). The verdict points
        to the kNN erosion over a full pass (P1.2.1, P1.2.5), and says no fine-tune was read ([P1.1.1](P1.1.1.md)).
        [P1.1.4](P1.1.4.md) split the canary into linear and kNN panels. A kNN fire counts as degradation only with a
        calibrated fine-tune drop beside it.

- **C4 — The backbone-RankMe discriminator has a knob it calls benign while the projector collapses.**

    - **Issue.** P1.1.1 proposes "projector RankMe with backbone RankMe" as the collapse reader, on 3 seeds of one knob.
        Its own stop-gradient knob (1 seed) collapsed the projector without lowering backbone RankMe. P1.2.5's Part E adds
        a second case: DINO with centring off collapses the projector while backbone RankMe stays put. Its projector
        RankMe is 23.4 at 300 steps, against its unswitched twin's 53.4. Read P1.1.1's way, Part E's other switch,
        sharpening off (a uniform output), fires, and centring off does not. Bar E also asked the canary to fire on the
        collapse control, which P1.1.1 had already shown a 3-class canary will not. P1.1's handover did not say so
        outright.
    - **Remediation.** `[decision]` Drop the discriminator as a rule. The projector and the backbone answer different
        questions, as Phase 0 found: the projector suite calls collapse, and backbone RankMe says whether it reached the
        encoder. Read them side by side, with neither gating the other. "Benign" for the walk rests on the reversion.
        `[wording]` P1.1.1, its distillate, the summary and the P1.4 row. The canary is not a collapse arbiter.
        `[defer → Phase-1]` An ablation inside P1.4, not a new substudy: the three knobs on P1.3's drives, each surface
        read against the referee's kNN and fine-tune rungs.
    - **Conclusion.** *Valid concern — carried to Phase-1 (P1.4).* The discriminator is withdrawn as a rule. One knob
        carries that: DINO with centring off. The stop-gradient knob does not, because over the readings the rule keeps,
        backbone RankMe falls with the projector's. The projector calls collapse, against the arm's own healthy walks, and
        backbone RankMe beside it says how far it got
        ([P1.1.1](P1.1.1.md#projector-compression-and-forced-collapse-part-on-the-backbone-on-one-knob), the distillate,
        the summary). The walk's "benign" rests on the reversion. On DINO-init DINO, [P1.1.4](P1.1.4.md) found the health
        vector firing early on a real collapse. It hands P1.3 a collapse watch on the projector, read against the walk's
        own healthy spread, with backbone RankMe beside it. P1.4 runs the knobs as an ablation and asks whether a projector
        collapse with an intact backbone costs anything downstream (the P1.4 row).

- **C5 — The walk's backbone RankMe is not flat, and its deficit does not undo.**

    - **Issue.** P1.1.1 says backbone RankMe "stays flat" under the walk, and C3 counted that as a leg of "benign". The
        IID bands are the healthy range fitted on IID drives. Read against them, backbone RankMe fires on 3 of 5 healthy
        JE walks (max *z* 5.0–5.7 against a threshold of 4.61). P1.1.0's permutation test had already found it (p = 0.008
        at overlap 0). "Flat" held only within the 54-step branch, where the IID twin rises and the walk ends ~12% below
        it. The deficit is small beside forced collapse's 40%. But it does not undo in the recovery pass. It sits ~1.5
        below the control at the start and ~2 below at step 50. The projector, by contrast, recovers within ~10 steps.
    - **Remediation.** `[wording]` State the deficit in P1.1.1, its distillate, the summary and the index row. "Benign"
        rests on the projector's reversion alone.
    - **Conclusion.** *Corrected — claim downgraded.* The walk's compression reaches the encoder slightly, and that part
        does not undo within 60 IID steps. "Benign" rests on the projector's reversion only ([P1.1.1](P1.1.1.md), its
        distillate, the summary, the index).

- **C6 — The reversion that carries "benign" has no collapse control.**

    - **Issue.** With the canary weak on collapse (C3) and the backbone leg gone (C5), "benign" rests on the projector's
        reversion: the walk's compression undoes within 10 IID steps. But the recovery pass ran only from the healthy
        drives. No collapse-dial branch got one, and the dial saved no checkpoints. So nothing shows that a forced
        collapse would not also undo as fast once its objective is removed. A fast reversion then shows the compression is
        reversible, not that it differs from collapse. The in-drive reversion is the stronger leg, since the gap tracks
        the diet under the normal objective. But it has no collapse control either.
    - **Remediation.** `[new runs]` Re-run the dial's α = 1 IID branch and its α = 0 twin (lr 1e-4, from step 65, seeds
        0–2), keeping checkpoints before step 100 and at the end. A lower α is no gentler control on this vehicle: α = 0.6
        barely compresses the projector in 54 steps. α = 1 compresses gradually instead. At step 100 it sits at about the
        walk's compression, so that state is a size-matched collapse. Each of the four states gets the walk's recovery
        pass: 60 well-pool steps at lr 3e-5, with the collapse objective removed. The bar, fixed before the runs: collapse
        "undoes as fast" if, by recovery step 10, it closes at least 75% of its gap to the twin on projector RankMe and on
        uniformity. The step-100 state decides. The end state is a secondary read. If collapse undoes as fast, the
        reversion stops discriminating and "benign" falls back to "undetermined at this horizon". If it does not, the
        verdict gains the control it lacked. Results land in P1.1.1's reversion section.
    - **Conclusion.** *Resolved — strengthens the ✅.* A forced collapse of the walk's size keeps most of its compression
        under the same pass, while the walk lets go of its compression within 10 steps. No collapse state meets the bar,
        even with the pass run at the collapse's own, faster rate. Two qualifiers apply. The walk's side rests on two of
        three seeds. And one collapse seed recovers at the faster rate. The bar is read on windowed gaps, since single
        readings are too noisy for a ratio. The single-reading form gives the same verdict. The results are in
        [P1.1.1](P1.1.1.md)'s reversion section, its distillate, the summary and the index.

## D. Structural gaps

- **D1 — Nothing P1.1 calibrated transfers to P1.3's setup as is.**

    - **Issue.** The bands, panel thresholds, MDDs, restart-jolt size and the middle-block panel were all measured on one
        setup: BDD *val*, a 119-step drive, warm wells with fresh-at-well heads, MAE's 64-d × 2 decoder, no fine-tune
        protections, lr 3e-5 / 1e-4, MAE-init only. P1.3 runs BDD *train*, passes of ~1,750 steps or more, settled heads,
        the large decoder, the protections, and a DINO start. It will also retune its recipes (P1.2.5's handover), so even
        numbers fitted on today's recipes will not carry over unchanged. The summary's "the null and the single-drive
        rule, at about one false alarm in ten" reads as portable.
    - **Remediation.** `[wording]` State in the P1.1 summary and handovers that the *method* transfers and the *numbers*
        do not. `[new substudy]` P1.1.4 recalibrates the bands, thresholds and MDDs on P1.3's setup, per arm, on the
        handover recipes. A retuned recipe's bands are re-fitted by the same procedure on P1.3's own IID controls.
        P1.2.5's drives logged the full vector, so a first pass needs no new runs.
    - **Conclusion.** *Resolved — strengthens the ✅.* The summary and handovers say the method transfers and the numbers
        do not. [P1.1.4](P1.1.4.md) re-fitted the bands, thresholds and MDDs per arm on P1.3's setup. The label-side
        panels hold their bars on all four arms. P1.3 re-fits on its retuned recipes by Part 1b's procedure.

- **D2 — The healthy bands are untested on a DINO start.**

    - **Issue.** DINO-init SimSiam is one of P1.3's three equal arms, and one of the two on which it reads forgetting
        (P1.2.5). P1.1's bands and its JE readers were all calibrated on the MAE-started hybrid. A DINO start has a
        different geometry and objective history, so the bands cannot be assumed. P1.2.5 lists this as a P1.3 read.
    - **Remediation.** `[new substudy]` P1.1.4, with D1: the bands read on the DINO-init SimSiam arm, and a JE damage of
        known size built on that start (P1.1.1's surgical branches and the specificity control).
    - **Conclusion.** *Resolved — strengthens the ✅.* DINO-init SimSiam's bands hold on 15 healthy drives, and its damage
        of known size lands near the designed sizes on the referee ([P1.1.4](P1.1.4.md), Parts 1b and 2). No re-init
        survived as a specificity control on any arm. That limit belongs to the label-free readers (G9), not to the bands.

- **D3 — The canary resolves coarser losses than the forgetting P1.3 needs to catch.**

    - **Issue.** On one drive the canary calls a 6–8-point dent and misses ~3. Across a 5-seed ensemble it resolves ~2–4.5
        points pooled, for sustained gaps (B2), and 3.6–7.5 per time-of-day stratum. Two quantities need keeping apart
        here.

        - *The size of the gain.* P1.2's clear gains are 0.8 to 1.7 points of linear accuracy. But they come from one pass
            over a fixed domain, read pooled. P1.3's longer, shifting horizon may well grow them. A tuned ceiling leaves
            about 6 points of room on traffic light and the large vehicle, and less than 2 on scene
            ([P1.3.1](../P1.3/P1.3.1.md)). The one-pass curve does not settle it: SimSiam's scene gain peaks early, and
            DINO's own objective gains most at the end. So growth is an open P1.3 question, not an established lower bound.
        - *The size of the loss the monitor must catch.* This does not scale with the gain. Forgetting starts small and
            shows first on a past regime, so it must be caught early and per stratum. That is where the canary is weakest.
            And where a gain has room (traffic light, the large vehicle), the 3-class scene canary does not read it at all.
            Its own headroom is capped near the fine-tune ceiling (A3).

        A first sign of this shows on P1.3's setup. P1.2.5's val referee finds the walk costing DINO-init SimSiam scene kNN
        against its IID control. The in-drive canary barely registers that cost on the same drives. Whether that is the
        canary's power or a gap in what it reads is P1.1.4's first check ([P1.1.4](P1.1.4.md)).

        The upshot: whatever the gain grows to, the canary as built sees forgetting late and on one task. The stronger
        referee already exists, and P1.3 already plans it. It reads every rung of P1.2's readout ladder at every
        checkpoint, on P1.2.5's Part F panel fixed in advance, with per-regime reads. What no plan states yet is the power
        that read needs on the past regimes, where forgetting shows. P1.2.5's per-regime read is exploratory, with no
        detection target. And the canary's strata split by time of day only: 3 strata against 18 regimes.

    - **Remediation.**

        - `[wording]` P1.1's summary and handovers say plainly that the canary is not P1.3's degradation referee. It stays a
            cheap, live, coarse channel. The arbiter is P1.2's readout ladder, read per regime at every checkpoint, as P1.3
            already plans.
        - `[new substudy]` P1.1.4 sets the referee's power target: the smallest past-regime loss P1.3 must resolve. It sizes
            each regime's held-out pool to meet it, with P1.1.0's MDD reasoning applied to the max-over-checkpoints test
            actually run (B2). The power read covers the fine-tune rungs as well as kNN and linear, since P1.2.5's handover
            judges quality on linear and fine-tune. It also sizes the pool that resolves panel breadth, which P1.2.5 left
            uncalled. P1.3 pre-registers the targets.
        - `[defer → Phase-3]` Whether a channel as coarse as the canary is enough for the closed loop's live monitor is the
            closed loop's question, not P1.3's.

    - **Conclusion.** *Resolved — strengthens the ✅; the live monitor carried to Phase-3.* The summary and handovers name
        the readout ladder as P1.3's referee, and the canary as a cheap, coarse channel. [P1.1.4](P1.1.4.md) set the
        referee's 2-point past-regime target and measured its power on every rung. It also sized breadth's held-out pool.
        P1.3 pre-registers the targets (Part 4, Part 4b, the Decisions). P1.3 also sharpens the canary and standardizes
        it, with the current one kept beside it as an ablation (P1.1.4's Handover). Whether a channel as coarse as the
        canary can serve the closed loop is Phase 3's question.

- **D4 — P1.1's label-free forgetting reader serves the backbone P1.3 no longer reads forgetting on.**

    - **Issue.** P1.1 searched for a label-free reader for MAE, which was then Phase 1's primary forgetting vehicle. P1.2
        reframed P1.3: forgetting is read on the JE starts, plasticity on MAE. On JE, P1.1 found no label-free reader.
        Backbone CKA drift is nearly blind to JE damage, and nearly every JE scalar fires on the healthy walk (P1.1.2).
        The middle-block CKA drift was validated on MAE-objective runs only (P1.2.4). So until P1.3 builds one, forgetting
        on P1.3's primary vehicles is readable only through labels. The P1.1 summary still hands over "for MAE: CKA drift"
        as the main reader, without saying the reframe moved forgetting off MAE.
    - **Remediation.** `[wording]` In the summary and P1.1.3's handover: name which backbone the reader serves under the
        reframe, with pointers to P1.2.4 and the P1.3 row. `[new substudy]` P1.1.4 runs the JE reader search, P1.1.2's
        way, on the JE damage built for D2, with per-block CKA drift as the first candidate. P1.2.5's handover lists this
        as P1.3's; it moves to P1.1.4.
    - **Conclusion.** *Valid concern — carried to Phase-1 (P1.6).* The summary and P1.1.3's handover name MAE as the
        reader's backbone under the reframe. [P1.1.4](P1.1.4.md) ran the JE reader search. No label-free reader passes on
        either JE arm, because the healthy walk itself leaves the IID bands. The JE channel goes to the monitor track,
        P1.6. There it is read against a reference built from the walk's own healthy spread, prototyped on P1.3's
        checkpoints. P1.3 reads degradation on those arms through labels (Parts 2 and 3, the Decisions; the P1.6 row).

- **D5 — A possible fourth arm, whose collapse mode P1.1's reader misses.**

    - **Issue.** DINO-init DINO is not among P1.3's three arms. Yet it reads above its frozen start on both of P1.2.5's
        gate tasks, though without a gate. P1.2.5 allowed an arm trained with DINO's objective a gate only if a collapse
        forced on purpose showed on both the health signals and the canary. The projector's signals fired, but the canary
        stayed quiet ([the control](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). So the arm's gains
        count as a lead, not as a pass. P1.2.5's own handover judges quality on the linear and fine-tune rungs, with kNN
        as a constraint. By that rule the arm reads well: the largest fine-tune gain of any arm, and a scene kNN gain
        where DINO-init SimSiam at 9e-5 loses kNN. So it may join P1.3. P1.1 has nothing calibrated on it. It also brings
        a collapse risk the other arms do not. DINO's objective drifts toward collapse as its rate rises. And with
        centring off, its projector collapses while backbone RankMe holds, which P1.1.1's discriminator reads as benign
        (C4). Its encoder is the teacher, a moving average of the student, so P1.1.1's surgical damage does not apply as
        built.
    - **Remediation.** `[new substudy]` P1.1.4 calibrates DINO-init DINO as a provisional fourth arm: its bands from 15
        IID seeds, damage applied to student and teacher alike, its reader screen, the referee's power, and a descriptive
        read of P1.2.5's natural collapse at a high rate. `[decision]` Whether it joins P1.3 is the P1.2 audit's
        re-evaluation.
    - **Conclusion.** *Resolved — strengthens the ✅.* [P1.1.4](P1.1.4.md) calibrated DINO-init DINO: its bands, damage to
        student and teacher alike, its reader screen, the referee's power, and a descriptive read of its natural collapse.
        It joins P1.3 as a fourth arm. That call was made in P1.1.4, not by the P1.2 audit. It does not rest on a gate: in
        [P1.2.5](../P1.2/P1.2.5.md) the arm has none, because bar E is not met, and its gains over the frozen start are
        leads that P1.3 tests on fresh seeds. The arm carries its momentum schedule and its collapse watch to P1.3.

## E. Conclusions the data supports but the docs missed

- **E1 — P1.1.1's own data foreshadowed P1.2.2's decoder finding.**

    - **Issue.** Re-initializing the MAE well's top 4 blocks *raised* the linear canary: +3 points in the dose pilot
        (0.543 → 0.573), and +0.5 / +3.5 points at the end of the IID / walk branches. On JE the same arm cost points.
        P1.2.2 later found the 64-d decoder pushing MAE's last blocks toward pixel detail. A gain from wiping those blocks
        is that finding, visible a sub-study early. It also means re-init 4 on MAE is a large weight change with a small
        canary *gain*, which strengthens it as a specificity control rather than weakening it.
    - **Remediation.** `[wording]` Note it in P1.1.1 and P1.1.2, with a pointer to P1.2.2.
    - **Conclusion.** *New supporting finding.* P1.1.1 and P1.1.2 note that the re-init-4 gain foreshadows P1.2.2's
        decoder finding, with a pointer. On MAE it also makes re-init 4 a cleaner specificity control
        ([P1.1.1](P1.1.1.md), [P1.1.2](P1.1.2.md)).

- **E2 — Collapse and surgical damage hit the canary's two reads in opposite order.**

    - **Issue.** Surgical damage costs the linear read about twice the kNN read (e.g. JE σ1.0: −0.16 / −0.07). The
        collapse dial does the reverse. IID α = 1 ends at linear −0.016 and kNN −0.035. The full drive costs night kNN 5.1
        points, against night linear 3.3. P1.2.5's Part E repeats it at total collapse (kNN −11.7, linear −1.9 on the
        canary, at C = 1). This is an early instance of P1.2's "read geometry and information separately". It is also a
        reason the collapse reference needs kNN, not linear.
    - **Remediation.** `[analysis]` Tabulate kNN against linear dents per perturbation type from the existing reports.
        `[wording]` in P1.1.1.
    - **Conclusion.** *Corrected — claim downgraded.* The tabulation supports half of this point. Noise damage costs the
        linear read at least twice the kNN read in the mean dent, and 1.5–2× at the end on some arms. But at P1.1.1's
        horizon, collapse costs the two about equally, because the point read a skipped reading. Only total collapse
        (P1.2.5's Part E) puts kNN far ahead ([P1.1.1](P1.1.1.md), the collapse dial). P1.1.4's citation is corrected with
        it (G10).

## F. Forward and backward pointers

- **F1 — P1.1's docs carry almost none of the later evidence.**

    - **Issue.** Only P1.1.0 points forward to P1.2: the warm-up dip to P1.2.0, MAE's settled deficit to P1.2.2. The later
        findings that qualify P1.1's claims have no pointer in the doc that makes the claim:
        - *P1.1.1:* the walk's kNN cost over a full pass (P1.2.1, P1.2.5) against "benign" (C3); P1.2.5's Part E against the
            backbone-RankMe discriminator and the canary as a collapse arbiter (C4); the decoder under MAE's power curve
            (C1); the MAE re-init-4 gain (E1).
        - *P1.1.2:* the decoder under the MAE screen and the anchor (C1); the reader's MAE-only validation under P1.3's
            reframe (D4).
        - *P1.1.3:* the decoder overlapping the middle blocks (C1); D4.
        - *The distillates and the P1.1 summary:* the same, plus the transfer gap (D1).
    - **Remediation.** `[wording]` Follow the project's convention for later evidence: reword each affected claim so the
        later finding reads naturally, with a pointer, and "most likely" where the old experiment was not re-run. Then
        chase it through the distillate, the summary and the P1.1 index rows.
    - **Conclusion.** *Clarified — no verdict change.* Each listed claim reads its later finding naturally, with a
        pointer, and "most likely" where nothing was re-run. Each is chased through the distillates, the P1.1 summary and
        the index rows.

- **F2 — Later docs repeat P1.1 numbers this audit changes.**

    - **Issue.**
        - P1.2.0 puts the scene's fine-tune ceiling at ~0.74 "under P1.1.0's longer fine-tune (0.69 under this substudy's
            protocol)". It reads its headroom as half P1.1.0's +0.11, because "headroom depends on the fine-tune protocol".
            P1.1.0's own fine-tune reads 0.683 / 0.691 at its final epoch (A3). So the difference is most likely the
            best-epoch pick, not the protocol. P1.2.1 repeats the +0.11.
        - P1.2.1 reads a 0.02 gain against "P1.1.0's minimum detectable gap 0.02–0.045". That bound holds for sustained gaps
            only (B2).
        - Phase 0's pointers to P1.1.3 (P0.3.6, P0.3.8, P0.3.9, the Phase-0 index, two distillates) cite the paired 5/5
            result, which B1 leaves intact. No change needed.
        - P1.2.2's and P1.2.4's pointers to P1.1 are accurate. They are the sources of C1 and D4.
        - The index's P1.4 row says the lr-1e-4 walk costs JE 6–7 canary points, "twice the IID control's loss", without
            P1.1.3's caveat that the walk-specific excess rests on 1 of 3 seeds. P1.1.1's own index row carries it.
        - The P1.3 row's "first obligations, the readers" and P1.2.5's handover of DINO's bands and the hybrid's forgetting
            reader now belong to P1.1.4 (D1–D4).
    - **Remediation.** `[wording]` The P1.3 and P1.4 rows: the P1.3 row points to P1.1.4 as its gate, and the P1.4 row
        carries P1.1.3's 1-of-3-seeds caveat. The P1.3 row's gate must match [P1.1.4](P1.1.4.md)'s as run. The row lists
        "the label-free reader screen on JE" among the bars. But P1.1.4's gate is label-side only, and no label-free
        reader passes on the JE arms. The row also still has the P1.2 audit deciding whether DINO-init DINO joins P1.3.
        That question is settled: the arm joins as a fourth arm. P1.2.0, P1.2.1, and P1.2.5's handover and row are carried
        to the P1.2 audit, which takes them once A3 and B2 are settled.
    - **Conclusion.** *Clarified — no verdict change.* The P1.3 row points to P1.1.4 as its gate, which is label-side
        only, and names DINO-init DINO as a fourth arm. The P1.4 row carries P1.1.3's 1-of-3-seeds caveat. With A3 and B2
        settled, the P1.2.0, P1.2.1 and P1.2.5 items go to the P1.2 audit.

## G. P1.1.4, read against the wider study

P1.1.4 was opened by this audit (D1–D5, C1) and closed ✅\* before anyone audited it. This section reads it the way A–F
read P1.1.0–P1.1.3: the code first, then the claims. It reads [`P1.1.4.md`](P1.1.4.md), its distillate, its index row
and the reports under `outputs/p114/`. Three independent reviews ran: the analysis code and its statistics, Parts 2 and
3's doc against `branches.json`, and the runs' provenance. A fourth read checked the claims against the val referee.

**Assessment of affected claims.** No arithmetic or seed bug was found, and every report reproduces (G1). Two analysis
choices change headline claims: the canary-against-referee check mixes time-of-day weights (G2), and the injected canary
power starts its sustained drop at step 0 (G3). One claim fails on the referee (G6). The gate P1.1.4 hands P1.3 rests on
its label-side bars. Only one of those is touched: DINO-init SimSiam's `degradation` bar, which sits at its limit beside
a fine-tune check that was never read (G5). Nothing needs new drives. G2, G3, G4 and G6 re-read existing outputs, and G5
needs one ladder read. None blocks the rest of the audit.

- **G1 — No result-changing bug; every report reproduces.**

    - **Issue.** Checked and found correct:
        - *The reproduction:* all five reports (`bands_1a`, `bands_1b`, `power_4`, `breadth_4b`, `branches`) re-run bit for
            bit on the code with A2's and A5's fixes in. The stored `bands_1a.json` predates the final script's fields, but
            its values are identical.
        - *The statistics:* the exact walk-vs-IID permutation tests over 15,504 splits, the panels' leave-one-out and
            fresh-seed counts, the gap-of-gaps test, the injection's bisection, and the referee power's seed × image noise
            model.
        - *The branches:* a dose-0 branch reproduces its walk's step-846 state bit for bit, DINO's student and teacher are
            damaged identically, and a resumed branch continues the teacher-momentum ramp.
        - *A regression this audit caused:* A5's change to `lens_table` broke `mode=branches`. A review caught it. It is
            fixed with a test that fails on the broken code, and `branches.json` again re-runs bit for bit.
        - *The A4 floor:* the order swap confirms the HPU seeds per seed, and float noise sets in within a few steps.
            P1.1.4's seed-paired reads (the restart, the controls' confirmation) are judged against the spread of three
            twins, which carries that noise. G7 takes up the one argument it weakens.
    - **Remediation.** None for correctness.
    - **Conclusion.** *Resolved — strengthens the ✅\*.* Every report re-runs on the final code. The re-runs only add
        fields, except G4's corrected power and G5's new check. The regression this audit caused is fixed under a test.
        The promoted reports are the re-runs ([P1.1.4](P1.1.4.md), Artifacts).

- **G2 — The canary-against-referee check mixes time-of-day weights, and its lead finding falls.**

    - **Issue.** Part 1a compares the walk's cost on the in-drive canary with its cost on the val referee, pooled over
        time of day. The two pool differently. The canary weights daytime, dawn/dusk and night a third each. Val weights
        them as they occur: 48.5%, 7.8% and 43.7%. The walk's cost differs by time of day, so the pooled gaps differ even
        where the two instruments agree stratum by stratum. Weighted alike, DINO-init SimSiam's referee gap on scene kNN
        shrinks from −3.8 to −2.3 points, against the canary's −1.5. The gap of gaps, the difference between the two
        instruments' gaps, goes from *p* 0.008 to 0.27. So the claim "the canary under-reads the walk's kNN cost, beyond
        power" does not hold (Part 1a, the questions table, the distillate). At matched weights, the difference is power.
        A second claim narrows. "Where the two disagree, the canary always favours the walk" holds in 1a's reads. But on
        1b's drives, 1 of the 4 significant gaps favours the referee. The per-stratum findings are untouched, including
        the canary reading a past regime as a gain where the referee's kNN reads a loss.
    - **Remediation.** `[analysis]` Weight the referee's pooled read by the canary's strata in `analyze_p114`'s
        `referee_check`, and report 1b's check beside 1a's. `[wording]` Part 1a's table and bullets, the questions table,
        the distillate and the index row. The canary is still coarser than the referee. But that rests on Part 2's
        controls, which the canary passed and the referee failed.
    - **Conclusion.** *Corrected — claim downgraded.* The referee check weights time of day as the canary does. At matched
        weights, the two agree on the walk's pooled kNN cost on each of the four arms, with 15 IID drives. "Always favours
        the walk" holds for 1a only. On 1b's 15 seeds, 3 of the 4 significant gaps favour the walk. The past-regime
        finding stands on kNN, as a split between the two instruments rather than an established loss. The canary is the
        coarser one by what it reads: one task, no fine-tune rung, and a looser bound on Part 2's controls
        ([P1.1.4](P1.1.4.md), Parts 1a, 1b and 2; the distillate and the index row).

- **G3 — The injected canary power starts its sustained drop at step 0, where the seeds coincide.**

    - **Issue.** Part 1b sizes the canary's group test by injecting a known drop into 5 healthy drives. A "sustained" drop
        runs from the first reading. At step 0 every drive reads the same start state, so the seeds nearly coincide, and a
        drop stands out against almost no spread. The same artefact flattered this audit's own B2 injection. Injected from
        step 100, the pooled sustained MDD is about 0.5–2.5 kNN points and 0.6–1.2 linear, against the doc's 0.2–1.3. The
        numbers that lean on it move with it: the questions table's "~1 point held over a drive", and the Design's pilot
        bound, justified as "the group test catches 0.3–1.0 linear points". Separately, "the smoothing window works
        against a short dip" is wrong: the group test reads the canary unsmoothed.
    - **Remediation.** `[analysis]` Re-run the injection from a later start (`drop_profile`'s `first`, added for B2) and
        report both. `[wording]` Part 1b's table and bullets, the questions table, and the pilot bound's justification. No
        verdict rests on it: every control that passed the pilot failed on the referee.
    - **Conclusion.** *Corrected — claim downgraded.* Part 1b reports a drop sustained from step 100 beside the one from
        step 0. It needs up to twice the loss on three arms, and more on DINO-init DINO. The questions table and the pilot
        bound's justification move with it, and Part 1b says that the test reads the canary unsmoothed. No verdict rested
        on it ([P1.1.4](P1.1.4.md), Part 1b, the Design).

- **G4 — The referee's power reads run slightly optimistic.**

    - **Issue.** Part 4's MDDs take the seed part of the noise from a bootstrap over 5 seeds. That underestimates the seed
        variance by a factor of 4/5. Corrected, the MDDs grow by 3–11%. The bootstrap's thin tails also make the quantile
        at Holm's level optimistic. Part 4b's pool multiples inherit both. The cells with the least margin are the daytime
        100-shot reads at 1.7–1.8 points, against the 2-point target.
    - **Remediation.** `[analysis]` Correct the seed variance by *n*/(*n* − 1) in `referee_power`, re-run Parts 4 and 4b,
        and restate any cell that crosses its target. `[wording]` Part 4, Part 4b and the pool sizing in the Decisions.
    - **Conclusion.** *Corrected — claim downgraded.* The seed variance is unbiased, and Parts 4 and 4b are re-run. The
        MDDs grow by up to about 11%. The 2-point verdicts and decisions hold, but two 100-shot weather cells need 33–51×
        the pool. The bootstrap's thin tails at Holm's level are not corrected. Part 4 states them as a caveat
        ([P1.1.4](P1.1.4.md), Parts 4 and 4b).

- **G5 — The fine-tune check behind the `degradation` label: one read missing, its bands partly in-sample.**

    - **Issue.**
        - DINO-init SimSiam passes its `degradation` bar at the limit, 1 of 15 IID drives. IID seed 3 came close to a
            second. When the kNN panel fires, a fine-tune check decides the label: `degradation` if the fine-tunes drop too,
            `geometry` if not. On seed 3 the kNN panel fires, but the fine-tune check could not be read, because P1.2.5's
            IID seeds have no fine-tune reads. The label silently defaults to `geometry`. Read as `degradation`, the arm
            would fail the bar at 2 of 15. The doc does not say so.
        - The fine-tune panel's bands are fitted on the seeds with ladder reads at every checkpoint (6–15 on the JE arms),
            which include the fresh check seeds 11–15. So its healthy rate on those seeds is in-sample. The findings say so
            (1b, "It is now the label's rule"). The Design and the bars do not.
        - The panel's natural-loss check reads DINO-init SimSiam's unprotected walks, run at 3e-5, against bands fitted at
            9e-5. Two levers move at once: the rate and the protections. So its 4 of 5 is weaker evidence than MAE-init JE's
            5 of 5.
    - **Remediation.** `[new runs]` Read the fine-tunes on IID seed 3's end checkpoint, which follows the fire, and settle
        its label. That is one state, minutes on a card. `[wording]` Disclose the unread check beside the bar, state the
        in-sample fit in the Design and the bars, and name the two levers.
    - **Conclusion.** *Resolved — strengthens the ✅\*.* The fine-tunes on IID seed 3's end state read `geometry`, far
        below the threshold. DINO-init SimSiam's `degradation` bar holds at 1 of 15. Each healthy drive is read against a
        fine-tune panel refitted without it, and the Design says so. The natural-loss check names its two levers
        ([P1.1.4](P1.1.4.md), Part 1b).

- **G6 — "The walk loses most on the regime ahead" does not hold on the referee.**

    - **Issue.** Part 1b reads MAE-init JE's linear-canary fires as the walk costing the regimes still ahead. The night
        canary gap opens through the daytime legs, to −4.3 points at step 800. The distillate and the handover carry it
        on: "a walk pays most on the regime it has not reached yet". The val referee does not confirm it. Read per time of
        day at every checkpoint (5 walks against 10 IID drives), scene linear on night is level with IID at step 846, near
        the canary's widest gap. Before that it trails by 0.4–0.7 points, and dawn/dusk by 0.6–1.2. That is a small lag
        early in the pass, not a loss that grows until night arrives. On the regime behind there is no loss to name:
        daytime scene linear reads level with IID or above at step 1,269 and the end. The claim rests on the instrument
        this study ranks second.
    - **Remediation.** `[analysis]` Add the per-time-of-day referee read as an `analyze_p114` mode (the review's script)
        and promote its output. `[wording]` Part 1b's bullet becomes a canary observation the referee does not confirm.
        "Pays most on the regime ahead" leaves the distillate and the handover. P1.3's read of every regime at every
        checkpoint stands on its own.
    - **Conclusion.** *Corrected — claim downgraded.* `analyze_p114`'s referee null reads each time of day, and its output
        is promoted. It confirms the review. The referee shows a lag of about a point on the regimes ahead, gone by step
        846, and no loss on a regime the stream has left. Its intervals leave room for one, so that absence is not shown.
        Part 1b and the distillate read the regime-ahead dip as a canary observation the referee does not confirm
        ([P1.1.4](P1.1.4.md), Part 1b).

- **G7 — The controls' rejection is defended by an argument chance satisfies.**

    - **Issue.** No re-init control is confirmed on the referee (Part 2). A specificity control should change the weights
        without costing information, so a control whose reads drop on the referee is rejected. The one-SD bound was set
        after one arm's reads were seen. The doc defends the verdicts as not hanging on it: on every arm, at least one
        failing read is lower than its twin on all three seeds. That argument is weaker than it looks. Each control is
        checked on 18 non-kNN reads (3 rungs, 2 tasks, 3 checkpoints). With no effect, a read falls on all three seeds 1
        time in 8, so about 2 such reads are expected per control by chance. The controls show 6, 3 and 6. MAE-init JE's
        and MAE's re-inits also read *higher* on every seed, 7 and 4 times: they shift reads both ways rather than costing
        information. From step 846 on, a branch and its twin also differ by float noise (A4). What does carry each
        rejection is a read at the branch's start state, before the branch trains, that is lower on every seed. These are
        DINO-init SimSiam's scene linear (−0.4 to −1.5), MAE-init JE's scene 10- and 100-shot, and MAE's scene 10-shot.
        The fine-tunes still carry their own training noise, which the twin SD includes.
    - **Remediation.** `[wording]` Rest the verdicts on the start-state reads and on the design's lean toward rejection,
        not on "lower on every seed". Note the two-way shifts. No verdict changes.
    - **Conclusion.** *Clarified — no verdict change.* The controls' rejection rests on the start-state reads and the
        design's lean toward rejection. The note on the two-way shifts and the complete control table are in. Every
        control stays rejected ([P1.1.4](P1.1.4.md), Part 2).

- **G8 — DINO-init DINO's label-free pass is provisional, on two counts.**

    - **Issue.** The middle-block panel passes on DINO-init DINO (Parts 2 and 3). Two conditions lean in its favour. The
        doc states each, but in different places. First, the twin rule that decides the verdict, quiet after the first
        reading, was settled after the results. Under the strictest wording, the panel fails (Design, Part 2's pass bar).
        Second, its bands are narrow because the read encoder goes still as the teacher momentum nears 1 (Part 4). Even
        the smallest dose fires at *z* 15–22 against a threshold of 3.0. The handover asks P1.3 to re-check the pass. But
        the verdict line, the distillate and the index row list it beside MAE's as a pass.
    - **Remediation.** `[wording]` Call it provisional wherever it is listed as a pass, with both reasons together. The
        re-check on P1.3's horizon and momentum schedule is already handed over.
    - **Conclusion.** *Clarified — no verdict change.* DINO-init DINO's middle-panel pass reads "provisional" wherever it
        is listed, with both reasons together. The re-check on P1.3's horizon and momentum schedule is handed over
        ([P1.1.4](P1.1.4.md), the verdict, Parts 2 and 3, the Handover; the distillate and the index row).

- **G9 — MAE's label-free pass has no specificity anchor.**

    - **Issue.** MAE's CKA drift and middle-block panel pass the screen (Part 3). The screen guards against P0.5.3's trap:
        a reader that senses scrambled weights rather than lost information. The guard has two parts, a specificity
        control and a natural failure. Neither holds here. No re-init control survived the referee (Part 2). And the
        natural failure reads the recipe at least as much as the loss. The panel fires at *z* 42–44, the level of the
        12–15-point doses, for a 2–3.5-point loss (Part 3). What remains is quiet on the twins, the healthy walks and the
        IID drives. That shows the panel ignores healthy movement. It does not show that a fire means information loss.
        P1.1.3 handed the panel to P1.1.4 to close exactly this gap, and it is still open.
    - **Remediation.** `[wording]` State in Part 3, the verdict and the distillate that the pass is unanchored for
        specificity. `[decision]` Whether to anchor it now, with a natural information-preserving weight change or a
        natural failure on the repaired recipe, or to record MAE's label-free channel as unanchored. The label-free reader
        is not part of P1.3's gate, so P1.3 is not blocked either way.
    - **Conclusion.** *Valid concern — carried to Phase-1 (P1.6).* MAE's label-free pass is recorded as unanchored for
        specificity, in Part 3, the verdict and the distillate. Anchoring it joins the JE channel in the monitor track
        (D4). P1.3's gate is label-side, so nothing is blocked ([P1.1.4](P1.1.4.md), Part 3, the Decisions).

- **G10 — Smaller doc inaccuracies, none verdict-changing.**

    - **Issue.**
        - *The restart effect* of a two-sided reader is reported as a difference of |*z*|. Signed, MAE's uniformity, feature
            variance and off-diagonal covariance move about 2.4 healthy SD, and its alignment 1.1. The doc says "about 1 SD"
            (Parts 2 and 3, the restart).
        - *"The health vector fires at step 0, before any update"* (Part 3's confound). The step-0 reading follows one
            update. The confound stands on the *z* level alone, but the sentence is wrong.
        - *The restart and control tables* omit a few reads below their bound.
        - *The batch-effect check* (1b) covers the health vector only. On the referee, MAE-init JE's old and new IID drives
            differ on scene kNN at *p* 0.055.
        - *The E2 citation.* The Design cites this audit's E2 for "the collapse dial hit kNN harder". E2's tabulation finds
            that at P1.1.1's horizon collapse costs kNN and linear about equally. Only P1.2.5's Part E, at total collapse,
            shows kNN far ahead.
        - *Two settings differ from the Design, without effect.* DINO-init DINO's drift signals are left out of its screen
            but not out of its branch labels. And the health-vector screen runs at span 8, not the Design's span 3. Neither
            changes a count.
    - **Remediation.** `[wording]` Correct each in P1.1.4's doc.
    - **Conclusion.** *Clarified — no verdict change.* Each item is corrected in P1.1.4's doc: the signed restart effect,
        the step-0 reading, the complete tables, the batch effect on the referee, the citation to P1.2.5's Part E, and the
        two settings that differ from the Design.

- **G11 — The runs' provenance has gaps, and the reports were never promoted.**

    - **Issue.**
        - Every run manifest records `git_sha: null`, so no run's own outputs tie it to its code. Three run sets ran on code
            committed only afterwards.
        - The launcher was committed to while it ran, so the handover's own rule (never edit `run_p114.sh` in place) cannot
            be checked after the fact.
        - Logs were overwritten on re-run. `panel_mae.log` no longer holds the "first two attempts" the handover cites.
        - The Design skips readings after a batch under 8 images. On 25-step corpora that never applies. No effect, but the
            Design implies otherwise.
        - The reports sit on the share only. The Artifacts section promises `artifacts/P1.1.4/` at closure, and nothing was
            promoted. `bands_1a.json` predates the final script's fields, and `branches_mae_arms.json` is stale and
            referenced nowhere.
    - **Remediation.** `[engineering]` Record the commit in every manifest, failing loudly if it cannot, and append to
        logs rather than truncate them. `[wording]` State which code each run set ran on, and drop or rephrase the log
        claim. Promote the reports, slimmed per the phase's policy; regenerate `bands_1a.json`; remove or label
        `branches_mae_arms.json`.
    - **Conclusion.** *Resolved — strengthens the ✅\*.* The harness reads the checkout's commit at launch and records
        whether the tree had uncommitted changes, with the changed paths. Without a commit it refuses to start, so no run
        can lose its provenance silently. P1.1.4's doc states what code its run sets ran on, and that logs were
        overwritten. The reports are promoted, `bands_1a.json` is regenerated, and the stale `branches_mae_arms.json` is
        listed as not promoted. Appending logs passes to P1.3 as a handover rule, since P1.1.4's launcher is retired
        ([P1.1.4](P1.1.4.md), the Handover and Artifacts).

## H. Disposition

**P1.1 has earned the right to read P1.3's runs, through labels, on all four arms.** Every point A1–G11 is worked. No
result rests on a bug, and every analysis re-runs from its documented command to its promoted report. The remediation
moved wording, not verdicts. Several claims were narrowed, and none of them carried a gate.

What landed:

- **Code (A1–A5, G1, G11).** The latent defects are fixed, each under a test that fails on the old code. The two
    analyses that needed hand-patched paths re-run from their commands. The harness records the checkout's commit in
    every run manifest, and whether the tree was clean.
- **P1.1.0–P1.1.3's claims, narrowed to what they earn (A3, A4, B1–B8, C5, E2).** The fine-tune ceiling is read at the
    epoch the selection set picks. The canary's MDD is measured for the test actually run, and scoped to sustained
    losses. The P0.3.9 single-drive read is re-scored with its blocks chosen out of sample. Single-seed differences
    carry the HPU's noise floor. The walk's small backbone-rank deficit is stated, and "benign" rests on the projector's
    reversion alone.
- **The reversion's collapse control (C6).** The dial was re-run with checkpoints and given the recovery pass. A
    size-matched forced collapse does not undo, so the reversion discriminates.
- **Later evidence carried back (C1–C4, E1, F1, F2).** Each affected claim reads the later finding naturally, with a
    pointer: the decoder under every MAE reading, "benign" as a short-horizon verdict, and the collapse discriminator
    withdrawn as a rule: the projector calls collapse, with the backbone read beside it.
- **The foundation rebuilt (D1–D5).** [P1.1.4](P1.1.4.md) re-fitted the bands, thresholds and MDDs per arm on P1.3's
    setup. It built damage of known size on the JE and DINO starts, set the referee's 2-point power target, and
    calibrated DINO-init DINO as a fourth arm.
- **P1.1.4's own audit (G1–G11).** Its gate holds, and the one unread check reads `geometry` (G5). Two of its canary
    readings are corrected. The pooled under-read was a weighting mismatch (G2). The regime-ahead loss is not confirmed
    on the referee, which shows only a small early lag (G6). Its label-free passes are qualified (G8, G9).

**The status of record.** P1.1.0–P1.1.3 keep their ✅ as completed work. P1.1.4 keeps its ✅\*. The asterisk carries
DINO-init DINO's provisional pass, MAE's unanchored one, and the canary's place as a coarse channel below the referee.
**P1.1 closes ✅\*,** with the same three qualifiers.

Decided while the audit was worked:

- **P1.1 reopened** for P1.1.4. Its ✅ had meant "earned the right to read" for a setup P1.3 no longer runs.
- **P1.1.4 calibrated per arm,** because P1.3's arms are not fixed until their long-horizon behaviour is known.
- **DINO-init DINO joins P1.3 as a fourth arm,** decided in P1.1.4 rather than by the P1.2 audit (D5).
- **P1.1.4 gates P1.3's degradation reads.** P1.3 reads degradation only on arms whose readers pass P1.1's bars.
- **P1.1.4 keeps its ✅\***, once G5's check read `geometry`. MAE's label-free pass is recorded as unanchored (G9).
- **The backbone-RankMe discriminator is withdrawn as a rule (C4).** The projector calls collapse, backbone RankMe
    beside it says how far it got, and P1.4 tests the knobs as an ablation, not in a new substudy.
- **The label-free channel's home is the monitor track, P1.6 (D4, G9),** which carries only that track.
- **F2's edits to P1.2's docs go to the P1.2 audit.** This audit edits only P1.1's docs and the P1.3 and P1.4 rows.

Carried forward:

- **To P1.3:**
    - Re-fit the bands on its retuned recipes, by Part 1b's procedure, with fresh seeds pre-registered (B3, D1).
    - Judge a competence stop on the linear and fine-tune rungs (C2).
    - Read every regime at every checkpoint, at the referee's pre-registered power (D3, G6).
    - For DINO-init DINO: its momentum schedule, its collapse watch, and a re-check of its middle panel (D5, G8).
    - Sharpen the canary modestly before the stream (more tasks, a C of its own, several splits, and a continuous score if
        it earns it), standardize it from then on, and log the current one beside it as an ablation (D3). The referee
        judges, so the canary need not approach it.
    - Keep provenance whole (G11).
    - Score MAE's pre-registered middle-block panel out of sample, on the repaired recipe (B1, C1).
- **To P1.4:** the collapse knobs as an ablation on P1.3's drives, projector and backbone each read against the referee
    (C4), and the higher-rate JE walk, a lead read at C = 1 only ([P1.1.1](P1.1.1.md)).
- **To P1.6, the monitor track:** a label-free degradation channel for the JE arms, against the walk's own healthy
    spread, and specificity anchors for MAE's and DINO-init DINO's passing readers (D4, G8, G9). It runs beside P1.3 and
    into Phase 2, so Phase 3 has it.
- **To Phase 3:** whether the canary, sharpened in P1.3, has the power to serve as the closed loop's live monitor (D3).
    The canary is the only label-side channel cheap enough to run inside the loop, so its power sets how early the loop
    can see a loss.
- **To the P1.2 audit:** P1.2.0's and P1.2.1's ceiling and MDD citations, and P1.2.5's handover rows (F2).

**Hand-off recommendation.** P1.3 may read degradation through labels, on all four arms. Its gate sets two conditions:
bands re-fitted on its retuned recipes and held to Part 1b's bars, and held-out pools sized from Part 4, with the
2-point target pre-registered. A reviewer who reads P1.1 as "a calibrated label-side reading method, ported to P1.3's
setup, with a referee of known power" reads it right. One who reads it as "a label-free forgetting monitor for P1.3's
forgetting arms" over-reads it.
