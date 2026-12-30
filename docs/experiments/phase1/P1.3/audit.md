# Audit — P1.3.0 the testbed (2026-12-27)

Peer-review audit of **P1.3.0**, the first P1.3 sub-study: its [detail doc](P1.3.0.md), its
[summary](P1.3.0-summary.md), its lines in the [study summary](index.md), the [phase index](../index.md) and the
[design notes](design.md), its slides, and the promoted artifacts under
[`artifacts/P1.3.0/`](https://github.com/aidotse/cafl4ds/tree/main/docs/experiments/phase1/P1.3/artifacts/P1.3.0).
P1.3.1 enters only where it bears on a P1.3.0 claim.

The code was reviewed at `c39f0c3`. The long drives and the cost cells ran at `ea92269`. Five reviews covered the
statistics, the video data, the long drives, the training objectives and the cost model. The findings that carry a
verdict were then checked again with separate code. Where a point rests on one review alone, it says so.

A *Conclusion* reads **Open** until its remediation is done and agreed. The [worklist](#worklist) at the end says, for
each open point, what to do, where, and on what evidence.

## Verdict

**As engineering, the testbed stands.** The audit found no bug that changes a reported number. A drive told not to learn
returns its start. A stopped drive goes on as it should. No streamed clip shares a driving session with a test,
validation or reserved clip. The collapse of DINO-init SimSiam is real. Of about 750 numbers checked, some 25 do not
match as written, and none of those moves a conclusion.

**What the page concludes from those numbers is weaker in five places,** in decreasing order of weight.

- **The linear rung is read with an untuned classifier (A2).** Its regularization is fixed at one value for every
    encoder. At that value it overfits a frozen encoder much more than an adapted one. So "the linear rung does not see
    the collapse" is wrong: tuned, it falls on scene. The same flaw reaches P1.2's central claim. With a tuned
    classifier, neither arm trained with SimSiam's objective keeps a linear gain on scene, and only MAE-init JE keeps a
    clear one on traffic light. DINO-init DINO gains on both.
- **The limit on a gain is misread (B1).** Most of the noise blamed on the test frames comes from fitting the classifier
    once, and from three label draws. More fits and draws remove it, on the same frames.
- **The guard recommended against the collapse stays silent while it starts (B2).**
- **DINO's head did collapse; only its encoder held (B3).**
- **The stream is described as more than it is (B5, B6).** More frames are not more scenes, and the fleet day moves in
    blocks, not gradually.

## Strengths

- **The engineering is certified, not asserted.** The zero-rate certificate, the resume and the switched-off VICReg
    terms were each reproduced bit for bit, with controls that fail when they should.
- **The data is clean.** The catalogue was rebuilt from the 100,000 raw info files and agrees on all 70,000 train clips.
    The leak checks found nothing on all six paths, or on the clips the long drives streamed.
- **The count-once test is right.** Its derivation, its degrees of freedom and its two contrasts hold. All 256 end cells
    of the referee recompute.
- **The collapse was reported against interest.** It was found on the project's own recipe, and stated with its limits:
    one seed, no shuffled twin, no comparison between the two arms.
- **The cost model measures what it says.** The device is waited for, warmup steps are left out, and the mode is the
    drives' own. For a drive that runs alone it is within 3%.

## A. Code validity

The code audit ran first, in the five parts named above. Unit tests in scope pass: 66 (statistics), 191 (data), 111
(drives), 174 (objectives) and 85 (cost), with some overlap.

**Assessment of affected claims.** One finding of method changes results: the linear rung's fixed regularization (A2).
It touches every statement P1.3.0 makes about the linear read of the long drive, and P1.2's linear gains. The latent
defects (A3) touch no reported number, but one would silently void a P1.3.2 cell.

**Remediation plan, before the rest of the audit's conclusions are drawn.**

1. *A2 first.* Settle how the linear rung is read. The rule is in [P1.3.1](P1.3.1.md#the-probes-regularization). No new
    drives.
1. *C1 next,* the fine-tune rungs on the long SimSiam drive's three saved checkpoints.
1. *A3,* before P1.3.2 configures a drive.

The rest is wording and analysis on existing files.

- **A1 — No bug changes a reported number.**

    - **Issue.** Checked and found correct:
        - *The certificate:* on all four arms, every tensor of the read encoder equals its saved start.
        - *The resume:* it did not cause the collapse. The encoder's RankMe is 14.1 just before the kill and 14.7 after it.
        - *VICReg off:* ten seeded drives give the same logs and weights as the code before P1.3.0. The loss follows the
            released formula, as the reviewer knows it: the source could not be read offline.
        - *The streams:* no frame repeats, both controls deliver the walk's frames, and the rebuilt streams match the
            digests the drives recorded.
        - *The statistics:* a separate implementation reproduces every table within rounding.
        - *The cost cells:* all 162 step times, rates and memory peaks match the raw records.
    - **Remediation.** None for correctness.
    - **Conclusion.** *Open.*

- **A2 — The linear rung uses one fixed regularization, and that flatters adapted encoders.**

    - **Issue.** The linear probe is a logistic regression. Its regularization, C, sets how closely it fits its training
        frames. It is fixed at 1 for every encoder. With 768 features and about 1,500 fit frames, that overfits the frozen
        DINO start completely: it gets every fit frame right. An adapted encoder varies along fewer directions, so the
        same probe overfits it less. The rung therefore credits an encoder for being easier to regularise.
        - *On the long drive.* The page says the linear rung rises while the encoder collapses (scene +2.9). With each side
            at the C that [P1.3.1's rule](P1.3.1.md#the-probes-regularization) picks, it falls on scene by 3.3 ± 1.0 points.
            On traffic light it does not clearly move (−0.5 ± 1.2). Read on the class token, frozen DINO's best output, it
            falls on both: by 6.6 and 2.4. The margins are 95% and count test frames only, since it is one drive
            (`smoke_twin.json`).

        - *The page's mechanism is wrong too.* It says the probe sees through the collapse because it rescales every
            feature. One review found the same read without the per-feature rescaling.

        - *On P1.2.5's drives.* The end checkpoints of the three arms were re-read by the same rule: C is chosen inside the
            fit frames, for frozen and adapted encoders alike, and 25 probe fits are averaged. Margins are 95%, and count
            both frames and drives:

            | Arm | Task | Gain at C = 1 | Gain, tuned |
            | -- | -- | -- | -- |
            | DINO-init SimSiam | scene | +4.6 | +0.5 ± 1.0 |
            |  | traffic light | +3.6 | +0.9 ± 1.0 |
            | MAE-init JE | scene | +2.5 | −0.8 ± 0.8 |
            |  | traffic light | +3.0 | +1.2 ± 0.9 |
            | DINO-init DINO | scene | +1.6 | +1.5 ± 0.7 |
            |  | traffic light | +1.0 | +1.5 ± 0.9 |

        - *What it does not touch.* kNN and the fine-tune rungs do not use this probe. The walk against its shuffled control
            shows no linear difference at either setting.

        - *What this means for P1.2.* The same re-read covers the frozen models' best layers, DINO's released student, the
            generic-image controls, the wider tasks and the earlier checkpoints. It is in P1.2's `artifacts/tuned_probe/`.

        - *What it leaves open for P1.3:* the canary's linear read uses the same fixed C, and so did P1.3.1's Question 1.
    - **Remediation.** `[analysis]` One rule for C, chosen without the frames that score it, in P1.3.1: it is a rule about
        how P1.3 measures, and it is applied again on every setup. `[analysis]` P1.2's linear claims re-read by that rule
        from the saved checkpoints, and corrected in P1.2's own docs. This gates nothing in P1.3: its arms are kept as
        equals, its recipes are tuned again, and it re-tests the gain on its own setup. `[analysis]` Question 1's answers
        re-read by the rule. `[wording]` P1.3.0's own statements about the linear rung, at every level.
    - **Conclusion.** *Open.*

- **A3 — Four latent defects, none of them behind a reported number.**

    - **Issue.**
        - *A VICReg threshold that is ignored.* A constant `ssl.regulariser.gamma` is overwritten by the one stored in the
            settled start or the resumed state (`cafl4ds/ssl/vicreg_terms.py:186-192`). The branch report still records the
            change as made. A P1.3.2 cell that varies `gamma` would not vary it.
        - *A lost weight average.* With `views=neighbour`, a resumed drive drops its saved average without a message
            (`cafl4ds/harness.py:165`).
        - *DINO's crops do not follow the input size.* They are fixed at 224 px (`cafl4ds/configs/backbone/dino.yaml:22`). A
            384 px drive would train on 224 px crops with no warning, though the cost table offers DINO at 384 px.
        - *A green light on a collapsed drive.* The harness's own health check passed the SimSiam drive at RankMe 2.4,
            because its allowed range starts at 0.5.
    - **Remediation.** `[engineering]` Fix each under a test. Refuse a state whose regulariser differs. Derive DINO's
        crops from the input size, or refuse the mismatch. Add a trend check on RankMe.
    - **Conclusion.** *Open.*

- **A4 — Several tests cannot fail on the bug they are for.**

    - **Issue.** The reviewers broke single lines of code on purpose, in scratch copies. About a third of the breaks
        survived the unit tests. The code is right in each case. The one that matters most is `pool.fit_seeds`: its test
        checks the number of probe fits, not that they differ, and P1.3.1's Question 1 rests on that switch. Others: a
        control's shuffle that ignores the seed, the count-once test's interval, and the hours of health readings in the
        cost summary.
    - **Remediation.** `[engineering]` Add the missing assertions, `pool.fit_seeds` first.
    - **Conclusion.** *Open.*

- **A5 — The runs' records are slightly less clean than the page says.**

    - **Issue.** The page says every run was launched from a clean commit. The DINO-init SimSiam reference drives and the
        MAE-init JE zero-rate drive recorded uncommitted files: two dependency files, and two docs. The repeats ran at a
        later commit than the originals; one review read the difference and found the drive's path unchanged. The page
        also says the CPU resume tests kill the drive with a signal. They raise an exception inside the process; only the
        card runs were killed by a signal.
    - **Remediation.** `[wording]` State both.
    - **Conclusion.** *Open.*

## B. Over-claims

- **B1 — "The limit is the number of labelled test frames" is mostly the reader's own noise.**

    - **Issue.** The count-once test puts everything that varies from frame to frame into one part, and the page calls
        that part the test frames' own. But it also holds which frames one probe fit happens to get right. On the linear
        rung, ten fits on the same frames shrink a gain's error to 0.57 of its size. Ten seeds instead of five shrink it
        to 0.96. On walk − IID, ten fits (0.60) also beat ten seeds (0.79), so "the limit is the number of drives" fails
        there too. On the 100-shot rung, about four fifths of the frames' part is the label draws. P1.3.1 already
        [says](P1.3.1.md) that the choice of fit is a large part of this noise.
        - *The headline numbers pool two rungs.* "At least 95%" and "3–4%" hold for linear and 100-shot taken together. For
            the 100-shot rung alone they are 85% and 7%, and 53% and 20% for DINO-init SimSiam's scene.
        - *A2 bears on this.* The overfitted probe is itself a source of fit noise, so these shares hold at C = 1.
    - **Remediation.** `[wording]` Say what the noise is, at one fit and three draws, and give the rungs separately.
        `[analysis]` Measure what more fits, draws, seeds and frames each buy, and hand it on as a takeaway.
    - **Conclusion.** **Corrected — net favourable.** Repeating the labelled test sharpens a gain more than new drives do,
        on the labels there are; small slices still need more labels. Landed in P1.3.0's
        [handover](P1.3.0.md#what-limits-a-gain-and-what-sharpens-it), and at every level above it. P1.3.1 restates the
        table with each encoder's probe at a C of its own.

- **B2 — VICReg's variance term would not see the collapse begin.**

    - **Issue.** The page hands P1.3.2 a guard: VICReg's variance term on the encoder's own features. That term fires when
        a single feature loses its spread. SimSiam's collapse starts the other way round. One direction takes over, and
        that *raises* most features' spread. On the long drive's checkpoints, read on 192 val frames:

        | Step | Median spread, against the start | Features below half their start | Covariance term | Top direction's share |
        | -- | -- | -- | -- | -- |
        | 0 | 1.00 | 0% | 0.5 | 19% |
        | 800 | 1.65 | 0.1% | 96 | 79% |
        | 1,600 | 1.49 | 1.3% | 69 | 83% |
        | End | 0.20 | 94% | 0.03 | 89% |

        By step 800 the canary's kNN has already dropped from 0.66 to 0.59. The covariance term sees the takeover at once,
        but it is off by default. It is no gauge alone either: it falls below its start once the whole spread shrinks. The
        design notes say the variance term "sees both" kinds of collapse, and make it the first candidate alone. The page
        also states as fact that such a term prevents collapse. Nothing in the repo shows that on this arm.

    - **Remediation.** `[analysis]` Add this read to the page. `[wording]` Reword the insight, the handover, the design
        notes and the deck: acting on the encoder is necessary, and variance alone is not enough. `[defer → P1.3.2]` Test
        variance with covariance as the first candidate, past step 2,000.

    - **Conclusion.** *Open.*

- **B3 — DINO's head collapsed to a uniform output; the page reports only that its encoder holds.**

    - **Issue.** The page reads a loss of ln 65,536 as a target spread evenly over all outputs. The loss cannot show that.
        It takes this value whenever the *student's* output is even, whatever the target is. The checkpoints settle it.
        Entropy in nats, where 11.09 is perfectly even:

        | Step | Target | Teacher without the centre | Student |
        | -- | -- | -- | -- |
        | 0 | 10.94 | 3.93 | 6.24 |
        | 800 | 11.02 | 10.54 | 11.07 |
        | 12,000 | 11.05 | 11.03 | 11.08 |

        So the target is nearly even from the start, and training on it flattens the pretrained head within 800 steps. The
        logged projector RankMe shows it, from 53 to 15 by step 8,000, and the page does not mention it. The handover's
        lever, a slower centre, has little room: at step 0 the centre is already the mean over the whole reserved pool.
        One seed.

    - **Remediation.** `[wording]` Say that the head collapsed and the encoder did not, and give the projector's RankMe
        for both arms. Change the handover question. `[engineering]` Log the target's entropy.

    - **Conclusion.** *Open.*

- **B4 — "Every exit criterion is met" is too strong.**

    - **Issue.** One criterion asks for a drive that logs everything P1.3.3–P1.3.6 read. The canary's inner-layer reads
        were off, and the readers for weight norms and dormant units are not built. The page says so, three sections
        later. Two gaps it does not list: no full state was kept as a branch point, and no fine-tune rung was read.
    - **Remediation.** `[wording]` "Met, except …", with the full list. `[engineering]` Run the inner-layer canary once on
        a card.
    - **Conclusion.** *Open.*

- **B5 — More frames are not more scenes.**

    - **Issue.** The page argues that at least fifteen times the frames gives room to gain. The 512,000-frame drive showed
        2,767 clips. One P1.2 pass showed about 54,000 keyframes, one per clip. By one review's count, even the longest
        stream holds about 14,000 clips, and a walk batch 1.8 effectively different images against 7.8–9.8 for 32
        keyframes. Whether a gain needs new scenes or only new frames is not known.
    - **Remediation.** `[wording]` Give clips beside frames wherever length is claimed, and call the room to gain an
        assumption. `[defer → P1.3.3]` Compare equal steps at two frame rates, which varies the clips per frame.
    - **Conclusion.** *Open.*

- **B6 — The fleet day is not a slow change of light.**

    - **Issue.** The summary calls it "slow change". By day and at night, neighbouring clips differ in brightness almost
        as much as random pairs from the same dwell (16.8 against 18.3, and 16.1 against 16.2, in grey levels). Only dusk
        has a path (17.6 against 23.4). Between day and dusk the sun jumps from about −3° to +54°, because the dusk regime
        sets no limit on the sun's height; 14% of its clips have the sun above 20°. So the stream is blocks of day, dusk
        and night. The walk against shuffled clips reads the blocks, not a drift. A limit on the sun's height costs some
        length and some variety between seeds (fleet day at 512,000 frames, seed 1):

        | Limit at dusk | Dusk starts at | Longest drive | Dusk clips two seeds share |
        | -- | -- | -- | -- |
        | none | 54° | 1.43M frames | 34% |
        | 20° | 20° | 1.23M | 40% |
        | 10° | 10° | 1.02M | 48% |
        | 6° | 6° | 0.92M | 55% |

    - **Remediation.** `[wording]` Describe it as blocks. `[decision]` Dusk gets a limit on the sun's height before
        P1.3.3: agreed. The value is 10°, for the end of the day too, which keeps drives of twice the target length.
        `[engineering]` Add it as a new path, and leave the path the smoke drive ran on as it is, so its record stays
        reproducible.

    - **Conclusion.** *Open.*

- **B7 — Two cost statements would close options that are open.**

    - **Issue.** The page says a fine-tune at 384 px and batch 32 fills the card, so a larger input needs a smaller batch.
        The figure is what the memory allocator held, not what the work needs. Tried on a card, the fine-tune runs at
        batch 32, 64 and 128. The page also says 16-bit training fails on DINO's objective. The failure is real, and it
        sits in the loss's softmax alone. With that part in 32-bit, a step gives a finite loss (5.65, against 5.54 in full
        32-bit). That was one step on noise images, not a drive.
    - **Remediation.** `[wording]` Drop the first statement, in the results and in the handover to P1.3.1. Narrow the
        second, also in the deck. Label the memory column as a peak.
    - **Conclusion.** *Open.*

## C. Internal tensions

- **C1 — "Damage" was claimed without the read that decides it.**

    - **Issue.** The page calls the collapse damage, and offers the recipe to P1.4 on that ground. By P1.1.4's labels, a
        kNN loss with the linear rung intact is a change of geometry, not damage. It counts as degradation when the linear
        read or a fine-tune falls too. The fine-tune rungs were switched off, which the page does not say. Read on a card
        with the referee's own protocol, three label draws, they fall. Change from the start, in points; the margins count
        the test frames:

        | Task | Rung | Start | Step 7,200 | End |
        | -- | -- | -- | -- | -- |
        | scene | kNN | 63.6 | −15.3 ± 2.0 | −15.2 ± 2.1 |
        |  | 10-shot | 53.8 | −13.6 ± 1.1 | −12.5 ± 1.2 |
        |  | 100-shot | 68.6 | −8.5 ± 1.1 | −19.6 ± 1.4 |
        | traffic light | kNN | 59.7 | −4.1 ± 2.2 | −3.3 ± 2.2 |
        |  | 10-shot | 52.7 | −0.9 ± 1.1 | −3.3 ± 1.1 |
        |  | 100-shot | 63.2 | −2.5 ± 1.3 | −4.8 ± 1.3 |

        So the collapse is more than a change of geometry. kNN has lost all it will lose by the middle of the drive, while
        the 100-shot fine-tune keeps falling. With A2, both signs of degradation are there. The label itself needs healthy
        drives at this horizon, and none exist. It is one drive, so no margin here counts drives.

    - **Remediation.** `[new runs]` The fine-tune rungs on the three saved checkpoints. `[wording]` Rest the word "damage"
        on that read.

    - **Conclusion.** **Resolved — strengthens the ✅.** The collapse is damage by the fine-tunes too, and a takeaway of
        P1.3.0 ([the handover](P1.3.0.md#the-long-drive-damages-the-encoder)). Whether the stream's correlation causes it
        stays open (D1).

- **C2 — The page sets aside a fair comparison, on a false premise.**

    - **Issue.** The page says P1.2.5's drives followed a cosine schedule, so their decline cannot be set beside the long
        drive's. Their recorded settings hold no schedule: the rate was constant. The rows differ in the stream and in a
        short warmup. Read side by side, the video walk loses directions *more slowly* than the keyframe walks, though its
        batches vary least. A set of 600-step video drives points the same way. The run with four clips per batch fell
        fastest (RankMe 86, against 154 for the walk). That run also differs in its order and its clip pool. So "more
        clips per batch", a lever handed to P1.3.2, has no support yet, and some evidence against it. One seed per video
        drive.
    - **Remediation.** `[wording]` Correct the sentence and the deck's setup note, state the comparison, and mark the
        lever as open.
    - **Conclusion.** *Open.*

- **C3 — "The new image moves a drive no further than a repeat does" contradicts its table.**

    - **Issue.** On the 10-shot rung the image gap is 2.8 points against 1.0 for a repeat, and 1.1 against 0.5. The
        conclusion survives a better test. Set against P1.2.5's five seeds, the new image's three differ on 0 of 16 reads
        at the 5% level. One hint goes the other way: MAE-init JE's kNN is higher on the new image in all six pairs, by
        0.4–1.0 points.
    - **Remediation.** `[wording]` Replace the sentence with that test, and give the hint.
    - **Conclusion.** *Open.*

- **C4 — Three stream rules hold only over whole cycles, and the page drops the condition.**

    - **Issue.** "Every prefix covers whole cycles", "a stream's first frames are exactly the shorter stream" (for the
        controls) and "the two weather orders share the same controls" need a whole number of cycles. At 512,000 frames
        the weather orders share 96.9% of their frames, and their shuffled controls differ. A shuffled control of 800
        steps shares 25% of its frames with the opening of a long one. The design counts on one control serving two
        orders.
    - **Remediation.** `[wording]` State the condition. `[decision]` P1.3.3's lengths are whole cycles: agreed. The fleet
        day fits 512,000 frames (five cycles of 102,400). The weather paths have cycles of 96,000, so 480,000 or 576,000.
        The uneven day has cycles of 179,200, so 537,600.
    - **Conclusion.** *Open.*

- **C5 — The page's own long drives took about a fifth longer than its budget.**

    - **Issue.** The opening table gives 2.4 h (SimSiam) and 4.2 h (DINO) per 500,000 frames. The two real drives took 2.9
        h and 5.2 h, scaled to the same length. The table leaves out saves, and the slowdown beside a second busy card: 25
        steps and a reading took DINO 30.4 s beside SimSiam and 25.3 s alone. The page also says deleting a checkpoint
        takes longer than writing it, and elsewhere that a save is mostly writing. A save costs the sum, about 20 s
        (SimSiam) and 25 s (DINO) for a full state.
    - **Remediation.** `[wording]` Budget on the measured drives, say what the model leaves out, and give one cost per
        save.
    - **Conclusion.** *Open.*

## D. Structural gaps

- **D1 — The collapse rests on one drive, and its cause is open.**

    - **Issue.** The page says so, and does not over-read it. The gap remains: no second seed, and no shuffled twin at
        that length. P1.4 and the exit gate need the twin, since only it can show whether the *stream* is to blame.
    - **Remediation.** `[new runs]` The shuffled twin, at the same seed. `[defer → P1.4]` More seeds of both orders, at
        about 3 h for a walk and 5 h for a shuffled drive.
    - **Conclusion.** *Open.*

- **D2 — Seeds share much of the scarce footage.**

    - **Issue.** The page gives 10% and 28% of clips shared between two seeds. At 512,000 frames it is 12% on the fleet
        day and 40% on the weather paths. In the scarcest regimes it is 34% (dusk) and 56% (rain at night). Those are the
        regimes a stream leaves behind, so the spread between seeds will understate how much the choice of clips matters
        there.
    - **Remediation.** `[wording]` Give the overlap at the target length and for the scarcest regime. `[defer → P1.3.4]`
        Carry it into the power read.
    - **Conclusion.** *Open.*

- **D3 — The budget leaves out what a campaign needs.**

    - **Issue.** Three things are measured but not on the page. *Reading a drive:* with 20 checkpoints at 224 px, about 5
        h at 10 label draws, more than driving it. *Storage per drive,* which the design section promises. *Hours at batch
        128:* where it needs activation checkpointing, it is slower than batch 32, and DINO needs that at 224 × 400 as
        well.
    - **Remediation.** `[analysis]` One small table each, from the tracked artifact.
    - **Conclusion.** *Open.*

- **D4 — The test's validation could not have shown it failing where it matters.**

    - **Issue.** The simulation shares the test's assumptions, and the split of healthy drives gives about 5% or less for
        almost any set of numbers. So the page's evidence is weaker than it looks. The test itself holds up: see E1.
    - **Remediation.** `[wording]` Say what the two checks can and cannot show, and add E1 as the support from real data.
    - **Conclusion.** *Open.*

- **D5 — MAE's rows carry no warning about the shared masks.**

    - **Issue.** The page finds that MAE's seeds shared their masks on a card, so their spread may be too small. MAE's
        rows in both tables of detectable effects rest on that spread, and neither says so. The check on the older
        software image has no saved output.
    - **Remediation.** `[wording]` One sentence under the tables. The size of the effect is P1.3.1's planned check.
    - **Conclusion.** *Open.*

## E. Conclusions the data supports but the docs missed

- **E1 — Frames of one driving session behave as independent frames.**

    - **Issue.** The 5,252 scene frames come from 3,732 sessions, so they could have carried less information than their
        count suggests. They do not. Counting by session leaves the noise of a gain and of walk − IID unchanged (ratios of
        0.99 and 1.01, range 0.96–1.07). This is the best support from real data for the count-once test.
    - **Remediation.** `[wording]` Add it to the test's section.
    - **Conclusion.** *Open.*

- **E2 — One direction's share of the variance flags the collapse early.**

    - **Issue.** At step 800 one direction holds 79% of the encoder's variance, up from 19%, while the logged RankMe has
        lost less than half. From step 2,400 on, that direction follows a frame's brightness (correlation 0.95). At step
        800 it does not (0.04), so what takes over first is unknown. On one drive this is a lead, not a reader.
    - **Remediation.** `[defer → P1.3.2]` Log the share beside RankMe in the collapse watch.
    - **Conclusion.** *Open.*

- **E3 — MAE-init JE's encoder already loses directions within one pass.**

    - **Issue.** On all ten of P1.2.5's drives, walk and shuffled, RankMe rises from 63 to 73–82 and then falls to 48–63.
        The page says only that this arm is watched the same way.
    - **Remediation.** `[wording]` One sentence in the handover to P1.3.2.
    - **Conclusion.** *Open.*

## F. Numbers and small corrections

- **F1 — Figures to fix in place.**

    - **Issue.** No conclusion moves with any of these.

        | Where | As written | Recomputed |
        | -- | -- | -- |
        | Repeats table, MAE-init JE 10-shot, frames changed | 18% | 17% |
        | Counting the label draws, 10-shot gains | about doubles the entries | 3.2 times (median) |
        | Upper end of the interval on a gain | 1.4 times the entry | 1.7 times |
        | Correction for three slices | 16–25% | 15–30% |
        | Clips of 40 s or longer | half | 89% |
        | Ride pairs that join train to val or test | eleven | ten |
        | Clips with a setting sun within 6° of the horizon | 2,875 usable | 4,434 usable (2,875: NYC, after reservations) |
        | DINO's full state against its model | about three times | two times |
        | Step time with the keyframe set | 0.43 s | 0.42 s |
        | Memory, MAE at 224 px | 10 GB | 9 GB |

        One review also found three cells of the stream-length table computed before the extraction finished: 384, 384 and
        2,611 become 448, 432 and 2,714. "Enough video" needs "at 5 fps".

    - **Remediation.** `[wording]` Fix each in place, in every doc that cites it. `[analysis]` Re-run
        `scripts/plan_video_stream.py` and promote its output again.

    - **Conclusion.** *Open.*

- **F2 — Reported checks without a tracked source.**

    - **Issue.** The share of brightness the sun explains (77% against 66%), the overlap between seeds, the
        batch-diversity averages and the separate check of the streams have no script or output among the artifacts. The
        batch-normalisation table's tracked version uses other settings. In `cost_model.json`, MAE's reading times at the
        two larger inputs are SimSiam's, and the label that said so was dropped.
    - **Remediation.** `[analysis]` Promote the scripts and outputs, and restore the label.
    - **Conclusion.** *Open.*

## G. Disposition

*Open: written once the remediations are done.* The recommendation as found:

- **P1.3.0 stands as a testbed.** Its streams, long drives, resume and costs can be built on. Two choices come before
    P1.3.3, both agreed: a limit on dusk's sun (B6), and lengths in whole cycles (C4).
- **P1.3.1 and P1.3.2 read the linear rung by A2's rule.** The rule comes first. P1.2's own correction runs beside them
    and holds nothing up.
- **P1.3.2 should open with variance *and* covariance (B2),** and with no presumption for more clips per batch (C2).

## Worklist

*Scaffolding for the remediation: remove this section when the last point is closed.* It is written so that a reader who
did not take part in the audit can carry on from here.

**Decided by the user, not to be reopened**

- The linear rung is read at a regularization, C, chosen per encoder, by the rule in
    [P1.3.1](P1.3.1.md#the-probes-regularization).
- P1.2's linear claims are re-read by that rule and corrected in place in P1.2's docs. There is no new substudy, and
    P1.3 does not wait for it. P1.2 takes the smaller claim, stated plainly on three points: against a model's own
    frozen start, against the best frozen model at its best readout, and driving data against generic photos. The
    hand-off, with the fallout and the pending experiments, is `.notes/phase1/p12-tuned/handover-background.md` on the
    Gaudi node.
- DINO-init DINO is a full fourth arm of P1.3, with a generic-photo control before any claim about driving data.
- On the all-conditions test, scene is dropped as the benchmark for gains: full training on the labels beats the best
    frozen read by only 1.6 points. It stays there as a "must not lose" check.
- P1.3's gain is read with labels from before a change only, the same for the frozen and the adapted encoder
    ([design notes](design.md#the-gain-test-labels-from-before-the-change)). Each stream is tested on its own first
    change of light. About 9,000 more labelled clips are set aside for it, and a win is at least max(2, ε) on one of
    four tasks with no clear loss.
- A gain worth having is at least max(2, ε), ε being the smallest gain the referee detects. A task needs room of twice
    that.
- Dusk gets a limit on the sun's height, 10°, the day ends there too, and P1.3.3's lengths are whole cycles (B6, C4).
    Both belong to P1.3.0, whose own drives stay as they ran.
- B1's table, and the long drive's damage (C1), are takeaways of P1.3.0.
- P1.3 reads forgetting on DINO-init SimSiam, MAE-init JE and DINO-init DINO, with the averaged linear rung and the
    100-shot fine-tune as a pair. No stream drifts slowly.
- The canary reads at a C of each encoder's own, averaged over ten splits of its frames.
- More seeds of the long drive belong to P1.4. JE's walk at lr 1e-4 gets no run. MAE's first lever is picked in P1.3.2's
    plan.
- Each seed gets ten label draws of its own on the fine-tune rungs, shared by all its drives and checkpoints
    ([P1.3.0](P1.3.0.md#to-p131--the-measurement-setup)).
- The long SimSiam drive's shuffled twin runs in P1.3.0 (D1). How it is read was fixed before its results, in
    `outputs/p130/smoke_long_iid/READING.md`.

**How to work**

- Read [P1.3.0](P1.3.0.md) and the point's *Issue* first. "Everywhere" below means the detail doc, its
    [summary](P1.3.0-summary.md), the [study summary](index.md), the row in the [phase index](../index.md#studies), the
    [design notes](design.md), and the deck, `slides/p1-findings/index.qmd` (search it for "P1.3.0" and "long drive").
- Edit in place, with no wording that tracks the change. Summaries carry no result numbers.
- A2, B2, B3, C2 and E2 all rewrite P1.3.0's [long drive](P1.3.0.md#a-drive-at-the-target-horizon) and
    [what the collapse says](P1.3.0.md#what-the-collapse-says-and-what-it-does-not). Do them in one pass.
- A number that enters a doc needs a tracked script and output in
    [`artifacts/P1.3.0/`](https://github.com/aidotse/cafl4ds/tree/main/docs/experiments/phase1/P1.3/artifacts/P1.3.0)
    (F2). The *Evidence* column names the audit's working scripts. They sit on the Gaudi node, git-ignored, under
    `.notes/phase1/p130-audit/`; `verified.md` there says which findings were confirmed and how. Clean up and promote
    the ones whose numbers are used.
- After each point: fill its *Conclusion* once the user agrees, and strike it from the table. When all are closed, write
    the *Disposition* and the last sentence of the *Verdict*, and set the audit's outcome in the phase index.

**Done**

| Point | What landed |
| -- | -- |
| B1 | The takeaway, its table and its caveats, in P1.3.0's [handover](P1.3.0.md#what-limits-a-gain-and-what-sharpens-it); the old claim replaced everywhere; `reader_noise.py` and `.json` promoted |
| A2, the rule | [P1.3.1](P1.3.1.md#the-probes-regularization) |
| C1 | The table in P1.3.0's [long drive](P1.3.0.md#a-drive-at-the-target-horizon), the takeaway in its [handover](P1.3.0.md#the-long-drive-damages-the-encoder), and every level above; `smoke_finetune.py` and `.json` promoted |
| Label draws | A recommendation for P1.3.1's Question 3, each seed its own draws, in P1.3.0's [handover](P1.3.0.md#to-p131--the-measurement-setup); `draw_schemes.py` and `.json` promoted |
| A2, the reader | `probe_strength` in `scripts/read_adaptation.py`, off by default, with its tests; P1.2's linear reads made again, in P1.2's `artifacts/tuned_probe/` |
| A2, P1.2 | Every linear claim re-read, checked with separate code, and corrected in P1.2's docs, its audit and the phase index |
| D1, the twin | Read by its rule ("in between"), with both drives' tuned linear rung; its table in P1.3.0's [long drive](P1.3.0.md#a-drive-at-the-target-horizon), and every level above; `smoke_twin_check.py` and `.json` promoted |
| A2, B2, B3, C2, E2, the docs | P1.3.0's long drive, what the collapse says, insights and handover, and every level above; P1.3.2 and the readout rule in the [design notes](design.md#p132--recipes); `smoke_rankme`, `smoke_spread` and `smoke_dino_head` promoted, each with its script |
| A2, P1.2's slides | Every P1.2 slide on the tuned reads, its data from tracked files |
| A2, P1.1.4 | The damage label's linear panel and the referee, both at a C of each encoder's own: a section in [P1.1.4](../P1.1/P1.1.4.md#how-much-the-reads-depend-on-the-probes-regularization), carried through P1.1, its audit and the phase index; `tuned_canary`, `tuned_referee` and `tuned_natural_check` promoted |
| A2, Question 1 | The score, the 25 fits and the natural loss by the rule, in [P1.3.1](P1.3.1.md#result-the-score); the detectable effects restated in P1.3.0's [tables](P1.3.0.md#what-todays-instruments-can-detect) and its handover; `tuned_q1` and `resolution_tuned` promoted |
| A3 | A state whose regulariser differs is refused, the weight average is carried behind any view, DINO's crops follow the input size, and a drive warns when its RankMe falls below a third of its start; each under a test |
| A4 | The four assertions, in the tests of the probe fits, the video plan, the resolution module and the cost model, and two more: each label draw trains on its own images, and the class-token read is the class token |
| B3, the logging | The entropy of DINO's target and of its student's output, at every step of the log and in the health readings |
| The deck, P1.3.0 and P1.1.4 | Every slide on the tuned reads: the natural loss, the smallest effect, the long drives with the shuffled twin, DINO's head and the variance term, the costs |
| B7 | The 16-bit statement narrowed to the loss's softmax, the fine-tune's memory, the peak column: P1.3.0's [costs](P1.3.0.md#what-everything-costs), its handover, and the deck |
| B6 | `fleet_day_10deg`, with its reverse and uneven versions: the day ends where dusk begins, at a sun of 10°. Lengths, the clips two seeds share and the sun at each change of block in P1.3.0's [streams](P1.3.0.md#the-video-stream-and-its-controls); the rule in the design notes' [L1](design.md#l1--a-set-of-camera-like-streams); `day_handover` promoted |
| F1 | Every figure in place in P1.3.0, the only page that cites them; the stream lengths from a new run of `scripts/plan_video_stream.py` on the finished extraction; `clip_facts` promoted. One path also fits the target at 1 fps |
| A5, D5, F2, B7, what was left | The switches the runs left off, the drift anchors, the repeats' commit, the masks' check, the fine-tune's memory, and the pinned checkouts the launchers need, in P1.3.0 |
| B6, B5, D2, the wording | The fleet day as blocks, clips beside frames, the room to gain as an assumption, and the clips two seeds share at 512,000 frames and in the scarcest regimes: P1.3.0's [streams](P1.3.0.md#the-video-stream-and-its-controls), [what the video stream is for](P1.3.0.md#what-the-video-stream-is-for) and its handover, the summaries, and L1, L2 and P1.3.3 in the [design notes](design.md#p133--the-horizon), with the comparison of two frame rates; `stream_checks` and `batch_diversity` promoted |
| C4 | The condition on the three rules, in P1.3.0's [streams](P1.3.0.md#the-video-stream-and-its-controls) and the design notes' L1 and L2; the lengths in [P1.3.3](design.md#p133--the-horizon) |
| C5, D3, the tables | One cost per save, and three tables: the hours to read a drive, the storage per drive, the hours at batch 128, in P1.3.0's [costs](P1.3.0.md#what-everything-costs); `cost_tables` promoted |
| B4, the wording | "Met, except part of one", with the four gaps, in P1.3.0's verdict and [what the testbed can carry](P1.3.0.md#what-the-testbed-can-carry) |
| C3 | The test against five seeds, and the kNN hint, in P1.3.0's [repeats](P1.3.0.md#what-changes-when-a-drive-is-repeated); `new_image_check` promoted |
| D4, E1 | What the two checks can and cannot show, and the read by driving session, in P1.3.0's [test](P1.3.0.md#what-todays-instruments-can-detect); `count_once_support` promoted |
| A5, D5, E3 | The two launches with uncommitted files, and the exceptions in the CPU tests, in P1.3.0's [run hygiene](P1.3.0.md#run-hygiene) and [stopped drive](P1.3.0.md#a-stopped-drive-goes-on-as-if-it-had-never-stopped); the caution on MAE's rows under both [tables](P1.3.0.md#what-todays-instruments-can-detect); MAE-init JE's falling RankMe in the [handover to P1.3.2](P1.3.0.md#to-p132--the-recipes), from `smoke_rankme` |
| F2 | Promoted, each with its output: `verify_streams`, `stream_checks`, `sun_or_clock`, `batch_diversity`, `bn_spread`, and B7's two card trials with `card_trials.txt`; the arm each health reading was timed on is back in `cost_model.json` |

**Open, in the suggested order**

| Point | To do | Where | Evidence |
| -- | -- | -- | -- |
| Benchmark tasks `[decision + engineering]` | The ceilings are in: on the all-conditions test only traffic light and large vehicle have room ([P1.3.1](P1.3.1.md#question-2--which-tasks-have-room)). The main gain test takes labels from before a stream's first change of light. Its rule, its bar and its 9,000 extra clips are settled. Left: the canary's tasks and whether it carries this test live, then the reserved sets as a config. Then add the new tasks' row to the tables of detectable effects | [Design notes](design.md#the-gain-test-labels-from-before-the-change); `cafl4ds/configs/data/bdd_clips.yaml`, `cafl4ds/data/video_stream.py`, `cafl4ds/configs/stream/reservations/`; P1.3.0 | `artifacts/P1.3.1/` |
| C5 `[analysis]`, what is left | The shuffled twin took 1.8 times as long as its walk, at a constant pace, though the cost cells time both orders alike: find out why, since every calibration drive is shuffled | P1.3.0: what everything costs | `smoke_twin_check.json`, `cost_model.json` |
| B4 `[engineering]`, what is left | Run the inner-layer canary once on a card (needs the user's agreement for the card) | P1.3.0: what the testbed can carry | none needed |
| Label draws `[engineering]` | A reader setting for which draws to use, so that each seed can have its own | `scripts/read_adaptation.py`, `cafl4ds/configs/read_adaptation.yaml` | `draw_schemes.json` |
| A3, A4, B3, what is left `[engineering]` | On a card, before P1.3.2 (needs the user's agreement): DINO's step time with the entropies, one DINO drive at 384 px, and a resumed drive with a weight average and `views=neighbour`. Beside the drives: assertions for the reviewers' other surviving breaks, each with the first use of its switch | `tests/unit/` | "mutants" in each `report.md` |
| A1 | Nothing to fix; close with the user | – | – |

**Handed on, not worked here:** B2's variance *and* covariance test, C2's lever and E2's log go to P1.3.2; B5's
frame-rate comparison to P1.3.3; D2's overlap to P1.3.4; D1's further seeds to P1.4. All of them have their lines in the
design notes.
