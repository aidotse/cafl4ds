# P1.3 design notes — stability and plasticity on longer, more realistic streams

**What this page is.** The scoping document for the whole of P1.3 (see the [Phase 1 overview](../index.md)). It states
what P1.3 asks, why its setup must change before it reads anything, the levers that change it, and the plan: which
substudy settles which lever, and which answers which question. When a substudy starts, it opens its own detail doc, and
the items listed for it here move there. This page keeps the plan and the reasons for it. To work on one substudy, read
its section and the levers it names; the rest is context.

The plan in one line: [P1.3.0](#p130--the-testbed) builds the testbed, [P1.3.1](#p131--the-measurement-setup) settles
how P1.3 measures, [P1.3.2](#p132--recipes) settles how each arm learns, [P1.3.3](#p133--the-horizon) finds how long a
drive must run, [P1.3.4](#p134--the-gate-the-healthy-null-and-the-power-read) calibrates and pre-registers, and P1.3.5
and P1.3.6 do the science on one set of drives: [plasticity](#p135--adaptation-over-the-long-horizon) and
[forgetting](#p136--forgetting-and-the-cost-of-correlation).

Phase 1 runs on BDD100K throughout. A larger dataset, such as ZOD, belongs to a later phase.

## What P1.3 asks

P1.3 is Phase 1's primary mode study: the stability–plasticity trade-off of a backbone that keeps learning from a
stream. The loop exists to protect what adaptation adds, so P1.3 reads both sides of the trade-off.

- *Stability, read as forgetting.* Does continued learning on a correlated stream lose information the backbone had, on
    the regimes the stream has left? This is read on the joint-embedding (JE) arms, the backbones whose adaptation gains
    something on BDD ([P1.2](../P1.2/index.md)).
- *Plasticity.* Does the backbone keep adapting over a long horizon? Does it gain on the regime the stream is in, most
    of all on regimes far from its pretraining? Does its speed of adapting decay? This is read on MAE, which only
    matched its frozen start over one pass ([P1.2.2](../P1.2/P1.2.2.md)), and on the JE arms beside it.

Both of the exit gate's legs are read here ([Phase 1 overview](../index.md#exit-gate)). Leg (a), adaptation beats the
frozen floor, passed for pretrained starts on P1.2's setup. A result binds its setup, so P1.3 re-establishes it on its
own. Leg (b), the correlated stream induces measurable degradation, is read on the same runs. One more question decides
what the loop is for: does continuing to learn beat adapting once ([P1.2 audit](../P1.2/audit.md), D1)? Whether swapping
a stock selection filter moves the degradation, leg (c), is Phase 2's opening test. P1.3's drives give it its starting
point ([Phase 1 handover](../index.md#handover-to-phase-2)).

**The arms.** Four equal arms: DINO-init DINO (P1.2's best-supported gain, and the arm its carry-forward rule names),
DINO-init SimSiam, MAE-init JE, and MAE on its repaired recipe. DINO-init DINO never had a generic-photo control, and
gets one before any claim about driving data. The arms are chosen between only after the long-horizon evidence, by a
rule fixed in advance ([the claims](#the-claims-and-their-bars)). They share two frozen starts, the released DINO and
MAE checkpoints. So a pilot on frozen weights reads two starts, not four arms. A per-arm read needs drive checkpoints.

## Why the setup changes first

**Every effect so far sits at the edge of resolution.** After one pass, adapting gains one to two points over a model's
own frozen start, and no arm beats the best frozen encoder at its best layer
([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)). The first natural forgetting the referee confirms is
smaller. The MAE-started JE walk sits 1.4–1.8 points below its shuffled control on daytime scenes, once daytime is
behind it. Averaged over ten probe fits, that is 0.8–1.3 points ([P1.3.1](P1.3.1.md#result-the-natural-loss)). It
already trailed by 0.8 at step 100 and had closed that gap by step 846, so the late loss reopens an early gap
([P1.1.4](../P1.1/P1.1.4.md)). The referee resolves about 2 points, on its best rung and largest slices. Gain, loss and
resolution are the same size. If the referee can only resolve losses as large as the gains, a "no degradation" result is
uninformative, and a "degradation" result rests on one arm at the edge of noise.

**One pass is too short for what P1.3 is about.** Three findings from P1.2.5 say so.

- DINO-init DINO's gains build through most of the pass, on both gate tasks
    ([P1.2.5](../P1.2/P1.2.5.md#the-curve-b-time-to-payoff)). SimSiam's on DINO's weights peak early and shrink. One
    pass cannot say where either ends.
- Costs follow the recipe, not a fixed order. Without the fine-tuning protections, both SimSiam arms lose scene
    information a linear probe can read within one pass, along with kNN and fine-tuning. With them, the linear read
    holds ([P1.2.5](../P1.2/P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). So the
    protections stay on every arm, and a loss of information is not reserved for a longer horizon.
- The gain does not carry forward on the gate tasks. Before the stream reaches night, it sits in the daytime frames
    ([P1.2.5](../P1.2/P1.2.5.md#insights)).
- Traffic light pays late, at about three quarters of the pass, where it pays at all.

P1.1.4 reached the same conclusion from the referee's side: one hypothesis for the narrow gains is that the drive is
simply too short to show what continual learning is worth ([P1.1.4](../P1.1/P1.1.4.md), Open directions).

**The stream is correlated only through its labels.** P1.2's walk orders BDD's keyframes by regime (time of day ×
weather) and shuffles them within each regime. BDD keeps one keyframe per video, so consecutive frames come from
different drives and places. That is attribute-ordered correlation, the kind the project plan names as a risk, a
synthetic-correlation artifact ([risks](../../../project-plan/risks.md)). The plan rests Phase 1's claim on *real video
correlation* ([experiments](../../../project-plan/experiments.md)). Within one pass, walk against IID detects little
cost, and none of it survives a correction ([P1.2.5](../P1.2/P1.2.5.md#walk-against-iid-secondary)). That likely
understates what correlation costs a real camera.

**Every result so far is one stream's.** A drive's only built-in variation is its seed. The seed decides which frames
each regime contributes, and their order within the regime. The regimes, and the order the stream visits them in, never
change. So every forgetting read in P1.2 rests on one transition: the stream leaves daytime for night, once
([P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits)). Night, 44% of val, was never a regime the stream had left.

**The noise has known sources, and most are under our control.** The levers below each name the sources they address.

- *Small slices.* Dawn/dusk holds 412 scene and 242 traffic-light val frames, which resolves about 3 points. Weather
    slices hold 150–250 frames.
- *Little information per image.* The score is right/wrong, on two- and three-class tasks.
- *Few label draws.* Three draws per fine-tune rung were too few in both directions (P1.2 audit, A3).
- *A fixed probe fit.* The frozen probes fit on one subsample, which the interval never resamples (P1.2 audit, A4).
- *Unsampled conditions.* Every seed of an arm starts from one settled-head well. Re-run on new wells and a slightly
    shorter stream, the same recipe moved MAE-init JE's scene gain from +3.8 to +2.4 ([P1.2.4](../P1.2/P1.2.4.md),
    [P1.2.5](../P1.2/P1.2.5.md)).
- *Run-to-run variation.* Two runs of one seed and config on the HPU differ by up to ~2 kNN points
    ([P1.1.1](../P1.1/P1.1.1.md), [P1.2.4](../P1.2/P1.2.4.md)). It is part of the spread between seeds, not an extra on
    top of it ([P1.3.0](P1.3.0.md#what-changes-when-a-drive-is-repeated)).
- *Few seeds.* Five seeds underestimated a random-walk-like spread ([P1.1.1](../P1.1/P1.1.1.md)). At three seeds the
    bootstrap under-covers (P1.2 audit, E2).
- *Wide families.* P1.2.5 corrected over 148–288 reads at once, which no read could pass by construction
    ([P1.2.5](../P1.2/P1.2.5.md); [L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard) explains why). The test
    also takes the maximum over checkpoints.

**Scale binds the instrument too.** BDD val holds about 10k frames, about 5k of them query frames on the three scenes.
Breadth's 1-point target needs 3–25× that pool, and every train-side reservation comes out of a ~54k-frame pass
([P1.1.4](../P1.1/P1.1.4.md), Part 4). P1.2.4 named the scale caveat: one pass over ~56k frames at 224 px may be too
little new data, or too small a shift, for stream-specific value to show ([P1.2.4](../P1.2/P1.2.4.md)). Within BDD, its
driving videos lift that ceiling. They hold far more frames than its keyframes, and reserving a clip for labels costs
the stream little ([L1](#l1--a-set-of-camera-like-streams)).

**The sizes above were measured on a retired software image.** Every run through P1.2 used the Ubuntu 22.04 Gaudi image
(PyTorch 2.10). P1.3 runs on its successor (Ubuntu 24.04, PyTorch 2.13), which gives different numbers at the same seed
and settings ([Developing](../../../developing.md#which-image-backs-which-results)). The sizes above are a guide to
scale, not baselines. Any earlier number P1.3 subtracts from, or compares against, is re-run on the current image first.

**A fair chance for adaptation.** The setup should let adaptation show what it is worth, if it is worth anything. A
deployed camera sees a world that changes: slowly, as the day passes, and at times abruptly, when it is clear one day
and snowy the next, or a parked car starts up in another light. It does not jump between unrelated datasets. So P1.3's
streams change the way a deployed camera's world does, slowly on some and abruptly on others, its drives run until the
gain levels off, and gains are read where they should be largest: on the regime the stream is in, and on regimes far
from pretraining. The outcome can go either way. A setup that gives adaptation its best fair chance makes a null as
informative as a gain.

**The principle.** P1.3 is a transition. It steps up the realism and the scale of the setup in one move, and designs
every read for a clear signal before it reads. That means:

- a small set of streams, some gradual and some abrupt, correlated frame to frame the way a camera's view is;
- a horizon long enough for gains to level off and for costs to reach the information stage, found by its own substudy;
- a referee whose resolution is bought before the main runs;
- multi-seed designs on every stream, with counts set by the power read;
- every encoder read at its best layer, chosen by one out-of-sample rule;
- claims written down before the data, as a few primary contrasts.

Calibrations bind their setup. So each lever is settled before the reads that depend on it, and no number calibrated on
P1.1's or P1.2's setup is inherited.

## The setup levers

Three levers cut across the substudies. Each names the substudy that builds or settles it.

### L1 — A set of camera-like streams

*Built in P1.3.0. The set is confirmed in P1.3.3.*

**The source: BDD100K's driving videos.** P1.2's walk ordered keyframes, one per video. P1.3 samples frames from the
videos themselves, at 5 frames per second. That gives the camera's own correlation, frame to frame. The rate is fixed at
the highest one extracted: a lower rate is a matter of skipping frames later (2.5, 1.67 or 1 per second), while a higher
one needs a new extraction. Lower rates also shorten the longest stream the clips can fill
([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). At 5 frames per second a batch of 32 from one clip spans about
6 seconds of near-identical frames, so the batch rule (below) carries the choice of how varied a batch is. Sampling the
videos also multiplies the frames available by tens, so a long horizon needs no repeated frame. Labels exist on
keyframes only, so the referee and every labelled reservation stay on keyframes. Each video is a short clip, about 40
seconds, so a stream concatenates many clips from many cars. The videos' size, format, metadata and access terms are
checked in P1.3.0. If the videos are slow to obtain, the fallback is keyframes ordered by each video's metadata (place
and time); later it can serve as a weaker dose of correlation.

**Gradual and abrupt change, both.** P1.2's walk moved between regimes in blocks, ordered by attribute, and left each
regime once. A deployed camera meets both kinds of change. The light drifts through the day. But it can be clear one day
and snowy the next, and a car that was parked starts up in another light or another season. So the set holds both kinds.
On a gradual stream the clips follow a slow path, neighbouring clips look alike, and adaptation gets the least help from
novelty, so a gain there is worth more. On an abrupt stream the shifts are large, so gains and losses should be larger
too, against a referee that resolves about 2 points. It is also where forgetting, and with it the value of monitoring,
should show first. The streams are fixed before any result is read, and every one of them is reported. So a gain cannot
come from picking the stream that shows it. Clock time and place come from the videos' GPS. Regimes are ranges along the
path, or crossings of labels, so a regime the stream has left is well defined.

**A set of streams, not one.** P1.3 runs a small set of streams that differ in meaning: in the regimes they cover, in
the order they visit them, or both. The usual seeds run inside each stream. The order of regimes is fixed within a
stream and varies between streams, never by seed: an order that changed with the seed could not be told from seed noise.
The set ([configs](https://github.com/aidotse/cafl4ds/tree/main/cafl4ds/configs/stream/path)), its dwells still
placeholders that P1.3.3 settles:

- *a fleet day* (gradual): NYC, from day through dusk to night. The time-of-day label sets the regimes, as it does val's
    slices, with the sun's height logged on every frame. The sun's position orders the clips, not the clock: they come
    from 59 dates between February and October, and it predicts their light better
    ([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls));
- *the same day reversed:* starting at night, so a different regime is left behind;
- *the same day with uneven stays:* short and long ones, and jumps straight between day and night;
- *weather crossed with time of day* (abrupt), in two orders, within NYC in March, since nearly all of BDD's snow was
    filmed then ([P1.3.0](P1.3.0.md#what-the-clip-catalogue-holds)). Clear, rain and snow are each met by day and by
    night, so weather and light are not confounded. One order changes the weather within a day, then within a night. The
    other keeps each weather for a day and a night, and changes both at once. Fog is too rare to be a regime (130 of the
    70,000 train keyframes);
- *a place path:* one city, then another.

Which of them run is settled with the budget ([Decisions](#decisions-this-design-needs)), before any result.

What a set buys:

- *Forgetting on several departures.* Each order leaves a different regime behind. Night becomes a past regime in at
    least one stream.
- *Claims between one stream and every drive.* P1.3 aims between two extremes. "X holds on this one stream" is too
    narrow to act on. "X holds on every drive" needs far more streams than P1.3 can run. A claim is read per stream, and
    a claim across the set must hold on every stream in it, or on a number of them fixed in advance. With three or four
    streams the set is a fixed factor: it shows whether a result is consistent across streams chosen to differ, not how
    it would hold on any stream.
- *A measure of how far results travel.* The set also gives the size of the variation between streams, against the
    variation between seeds within a stream. That number tells future work how many representative streams a widely
    generalisable conclusion needs. Reaching that point, with enough signal to scale across a set of representative
    drives, is the aim; P1.3 hands the number on.
- *Held-out streams.* A deployed monitor has no healthy control run on the frames it reads. So a deployable reader must
    hold on a stream nobody ran before, with its reference fitted on some streams and scored on others
    ([P1.6 design notes](../P1.6/design.md)). One stream of the set can be held out for that test. The same split later
    serves a learning controller ([below](#beyond-p13-the-filter-as-a-learning-controller)).

What it costs, and how to contain it:

- Each stream needs its own walk drives, at the full seed count.
- *Shared controls.* Streams built as different orders of one shared pool of clips share their IID control, since
    shuffling removes the order. So the IID drives, which are also the gate's calibration drives, are paid once. Streams
    with different content need their own.
- How many streams, and which share a pool, is fixed once P1.3.0's cost model exists
    ([Decisions](#decisions-this-design-needs)).

**What every stream must provide.**

- *Reservations by ride, not by frame.* Every split so far is disjoint frame by frame. That works only because BDD keeps
    one keyframe per video ([P1.2 audit](../P1.2/audit.md)). With consecutive frames, a near-duplicate of a stream frame
    could sit in the canary, a held-out pool or the selection set. So every reservation is drawn by ride: one car's
    recording session, whose clips share a car, a day and often a place ([P1.3.0](P1.3.0.md#the-video-source)). That
    covers the canary, the breadth pool, the selection set and the head-settle slice. Each is drawn from a fixed seed,
    independent of the drive seed ([P1.0.2](../P1.0/P1.0.2.md)'s canary rule).
- *A labelled pool, paid for in clips.* Reserving a clip costs the stream one clip, and often its ride-mates, and yields
    one labelled keyframe. A clip holds many frames, so the stream stays long enough: with 16,250 labelled clips set
    aside, 72% of the clips remain. A pool of several times val is another matter: 41,250 leave 36%, and few dawn/dusk
    clips ([P1.3.0](P1.3.0.md#what-the-clip-catalogue-holds)). This is still the most direct route to breadth's pools
    and to the larger selection set, but its size is traded against the frame rate and the rare regimes.
- *Two IID controls, pre-registered.* With frame-level correlation, "shuffled" has two meanings. A global frame shuffle
    removes all order. A shuffle of whole clips keeps each clip's frames in order and removes only the path. Both
    shuffle within a cycle, not over the whole stream, so that the opening of a long control is itself a shorter control
    ([L2](#l2--a-horizon-long-enough-to-differentiate)). Every cycle holds every regime, so little order is left. The
    first reads the cost of all correlation, the second the cost of the path alone. Each delivers exactly the walk's
    frames and batch sizes, as [P1.1.0](../P1.1/P1.1.0.md)'s control does, re-verified on the new loader.
- *Long dwells, and returns.* Dwells are long, because mixed stretches undo the walk's specialisation
    ([P1.1.1](../P1.1/P1.1.1.md)). A later return to a regime that was left tests recovery on re-exposure.
- *Keys on every frame.* The loader streams frames rather than decoding them all into memory, as today's does (~9–10 GB
    per process for the train keyframes at 224 px). It carries each frame's clip, time and place. Reservations, regimes,
    streams and controls are built from these keys.
- *A batch rule.* How a batch is formed, from one clip or from several clips at once, is part of the stream. It sets how
    varied each batch is, and with it the strength of every batch statistic: SimSiam's normalisation, DINO's centre,
    VICReg's terms ([Question 8](#question-8--batch-size-in-the-drive-and-in-the-reader)). Several clips at once is like
    a small fleet of cameras feeding one model. The rule is chosen in P1.3.2, and batch diversity is logged at every
    step. It is the baseline for Phase 2's question of whether selection steers batch diversity, and through it health
    ([novelty](../../../project-plan/novelty.md), N-A).

### L2 — A horizon long enough to differentiate

*Found in P1.3.3.*

**What we know about length.** One pass of BDD's train keyframes is ~54k frames: ~1,700 steps at batch 32, ~21 minutes
per drive on one Gaudi2 card at 224 px ([P1.2.1](../P1.2/P1.2.1.md), [P1.2.5](../P1.2/P1.2.5.md)). The gentle rate
levels off within it. The claim arm's rate does not.

**A single pass, kept.** The project's premise is a single-pass stream, on which every frame is new. On BDD's ~70k train
keyframes, a longer horizon would mean repeated passes. That is multi-epoch training, with a different null: a healthy
drive on familiar frames moved further mid-drive ([P1.1.0](../P1.1/P1.1.0.md)). Video frames keep the premise, because
the horizon lengthens without repeating a frame.

**Length is three time constants.** "How long" has three parts, and a stream answers them only if its dwells are long
enough. Each is counted in frames seen, not in steps, so that drives at different batch sizes compare.

- *Time to pay.* After the stream enters a regime, how long until the arm gains on it against frozen?
- *Time to lose.* After the stream leaves a regime, how long until the arm loses on it, if it ever does?
- *The total horizon.* How long until the speed of adapting decays, if it does?

P1.3.3 measures all three. The working target for the total is about ten passes' worth of frames: ~0.5M frames, ~17k
steps at batch 32.

**Every prefix is a shorter drive.** If no schedule depends on the drive's length, the first T steps of a long drive are
exactly a drive of length T on the same stream. So one set of long drives answers "how long" at every length, without a
grid of lengths. It also needs a stream paced by its dwells, not by its total length: a stream lengthens by adding
cycles of fresh clips, so a prefix covers whole cycles ([P1.3.0](P1.3.0.md#the-streams)). And it needs every schedule to
be open-ended.

- *Learning rate.* Re-warming manufactures forgetting, independently of the diet
    ([Phase 0 handover](../../phase0/index.md#handover-to-phase-1)). Decay to zero ends plasticity. And a cosine
    schedule ties every step to the drive's end. So the rate is constant after warmup, and never re-warmed. Weight
    averaging is open-ended, and lifted scene kNN on P1.2.4's selection set without being confirmed
    ([P1.2.4](../P1.2/P1.2.4.md)), so it stays a recipe candidate.
- *DINO's teacher momentum.* It ramps to 1 over the drive's own length. Ramped once over a long horizon, the read
    encoder goes still, so it can neither forget nor adapt, and its tight power and bands come from stillness, not from
    a sharp referee ([P1.1.4](../P1.1/P1.1.4.md)). So the ramp runs over a fixed number of steps, or is capped below 1.
    P1.3.2 chooses, and stillness is measured on the IID drives too.

**Long runs need their full state.** A drive split across jobs resumes its optimizer, RNG and schedule state, DINO's
momentum included. A restarted optimizer jolts MAE's drift for 1–2 readings, and gave restart-only twins a `geometry`
label ([P1.1.3](../P1.1/P1.1.3.md), [P1.1.4](../P1.1/P1.1.4.md)). Branches also continue the schedules from saved state.
That covers P1.4's collapse knobs, the positive controls and the adapt-once copies.

**Checkpoints.** Saved at a steady cadence; P1.2.1's five saves per drive were too coarse. Each holds per-block features
for P1.6, and optimizer and RNG state for P1.4. Saved checkpoints can be denser than read ones. Storage is planned in
P1.3.0. A ViT-B's weights take about 0.35 GB in 32-bit floats, and AdamW's two moment buffers triple that.

### L3 — Seeds, streams, pairing and statistics, as a standard

*Applied from P1.3.2 on. The counts are fixed by P1.3.4's power read.*

- *Three levels.* Stream, then seed, then checkpoint. The streams are fixed ([L1](#l1--a-set-of-camera-like-streams)).
    Within each stream, the seed varies which clips are drawn, the augmentations, MAE's masks and the settled heads. The
    masks need `monitor.keep_device_rng=true` ([P1.3.0](P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)).

- *Seed floors.* No choice and no claim rests on one seed. Every claim rests on at least 5 seeds per stream, IID drives
    and controls included. P1.3.3's discovery drives run at least 3 per stream and recipe. Band calibration uses 10
    calibration seeds and 5 fresh ones, per arm ([the gate](#the-gate)). A claim on a weather regime needs 10 seeds
    (P1.1.4, Decision 2). Selection grids run 5 seeds per cell
    ([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). The exact tests also set floors: at 3 + 3
    seeds a permutation p cannot fall below 0.10, and at 5 pairs a sign-flip p cannot fall below 1/32.

- *The run-to-run floor.* A seed does not pin a drive. Rounding on the HPU sends two runs of one seed apart, by 0.4 to
    1.8 points on the referee at a one-pass drive's end ([P1.3.0](P1.3.0.md#what-changes-when-a-drive-is-repeated)).
    Every seed's drive carries this noise already, so the spread between seeds contains it, and no interval over seeds
    adds it again. It matters where one drive is compared with one other: a branch with its twin, or one seed's walk
    with its IID drive. Such a difference is not read below the floor.

- *Conditions are sampled, not fixed.* Heads are settled per seed, or wells are replicated, so that the variance between
    wells enters the interval.

- *Pairing against the frozen floor.* This contrast is already paired. The analysis bootstrap draws the same query
    images for the adapted encoder and its floor, and with `per_draw=true` the same label draws (`bootstrap_delta`). The
    floor has no seed spread. So the interval comes from the arm's seed spread and from the images on which the two
    disagree. One shared level is not yet paired: the probes' fit subsample. Arm and floor fit on the same subsample,
    resampled jointly. Beyond that, a clearer gap against frozen comes from design, not from statistics: the horizon,
    the streams, tasks with headroom (Question 2), and reads on the regime the stream is in.

- *Which layers are compared.* As P1.2.5 settled it ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)),
    the primary read is symmetric: every encoder, frozen and adapted, at its best layer, chosen by the same
    out-of-sample rule. The standard comparison, both at their outputs, is reported beside it, with the conservative
    bound (the floor at its in-sample best layer)
    ([Question 6](#question-6--the-readout-layer-the-token-and-the-floors)).

- *The margin worth adapting for.* A gain must be large enough to matter, not only detectable. Two tiers, per task and
    slice, on the symmetric read, in the settled score's units. Both need the interval to exclude zero.

    - *Worth adapting for:* the estimate is at least 2 points, and at least the referee's minimum detectable difference on
        that slice (the MDD: the smallest gain it detects at α = 0.05 with 80% power).
    - *Strong:* the estimate is at least twice the MDD, and at least 3 points.

    The bar has an absolute part and a relative part because they guard against opposite failures. P1.3.1 sharpens the
    referee, perhaps toward 1 point. A bar tied only to resolution would then call a 2-point gain strong: real, but
    small. A bar fixed only in points would ask small slices, such as dawn/dusk at about 3 points of resolution, for
    gains they cannot resolve. The rule is fixed before P1.3.3's drives, which apply it with P1.3.1's estimate of the
    MDD. P1.3.4's power read gives the values the claims use.

- *Walk against IID is not paired by seed.* A walk and an IID drive with the same seed share their random draws, but
    that does not make them alike by the end. On P1.2.5's drives they disagree on as many frames as drives with
    different seeds, and pairing them does not tighten the contrast
    ([P1.3.0](P1.3.0.md#what-changes-when-a-drive-is-repeated)). Pairing by seed gained nothing across recipes either
    ([P1.2.5](../P1.2/P1.2.5.md)). So the test treats the two orders' seeds as independent, and a tighter walk − IID
    contrast is bought with more seeds. This departs from P1.2's docs, which expected pairing to tighten the contrast;
    P1.2's numbers were run unpaired, so they stand. The check is repeated on P1.3.3's drives, where the seed also draws
    the stream's frames.

- *A few pre-registered primary contrasts.* A *family* is the set of tests whose combined false-alarm rate a correction
    controls. The larger the family, the stricter the bar each test must clear. P1.2.5 corrected over all its reads at
    once, 148–288 of them. At that size Holm's strictest step asks for a p below about 0.0003, and a bootstrap of 4,000
    resamples cannot give a p below about 0.0005. So no read could pass, by construction ([P1.2.5](../P1.2/P1.2.5.md)).
    P1.3 instead names a few primary contrasts per question before the data, as a clinical trial names its primary
    endpoints. Each question is its own small family, corrected within. Every other read is reported with its interval,
    as description, not as a claim. A bootstrap reported beside a corrected test draws enough resamples to reach that
    level.

- *The deciding test: the count-once test.* It asks whether an effect is larger than chance alone would produce with
    only a few drives. It measures three sources of chance separately: which frames we score on, drives getting
    different borderline frames right, and a whole drive being better or worse. It adds each one once to get a margin of
    error, and widens the margin because a few drives show their own spread poorly.

    The bootstrap, which decided in P1.2, asks the same question by redrawing the drives and the frames thousands of
    times. The catch is how that counts. At five drives it counts the borderline frames 2.6 times and only 80% of the
    whole drives' part, and it makes no allowance for having few drives. So it is too cautious where frames cause the
    noise (1–3% false alarms at a nominal 5%) and too eager where whole drives do (8–11%). The count-once test stays at
    3.5–5.6%. [P1.3.0](P1.3.0.md#the-count-once-test) sets the two side by side.

    The bootstrap's interval is reported beside it. The choice matters little on a gain, P1.2's main read, and more on
    walk − IID. P1.2's verdicts stand as run.

- *Seeds or images, per rung.* The 10-shot rung is dominated by seed noise, up to 3.5× its image part, so more seeds
    help it. Breadth on the linear rung is dominated by image noise, 1.7–12× the seed part, so a larger pool helps it
    ([P1.1.4](../P1.1/P1.1.4.md), Part 4). Seeds, label draws and pools are allocated per rung.

- *Discovery, then confirmation.* P1.3.3's drives choose the horizon and the recipes, so they cannot also confirm claims
    about what they chose. Claims are confirmed on fresh seeds, as P1.1.4's gate confirms its bands on fresh seeds. The
    discovery drives are not wasted. Their spreads size the power read, their IID drives can serve as calibration seeds
    if nothing changes after them, and their reads stand as exploratory results.

## P1.3.0 — The testbed

`[engineering]` *Needs nothing. Hands everything on.*

The engineering every later substudy runs on. It runs no science, but it certifies that the new stack reproduces the old
one where they overlap, and it measures what everything costs. Its detail doc, [P1.3.0](P1.3.0.md), holds the work list.
In outline:

- **The video stream** ([L1](#l1--a-set-of-camera-like-streams)): BDD100K's videos, fetched and extracted ahead into
    shards at 5 frames per second; the candidate streams, the reservations by ride and both IID controls; a network-free
    synthetic clip source for unit tests.
- **Long-horizon drives** ([L2](#l2--a-horizon-long-enough-to-differentiate)): full-state resume, open-ended schedules,
    checkpoints at a set cadence, batch diversity logged at every step.
- **VICReg, both ways,** for P1.3.2's ablation; the **reader upgrades** P1.3.1 compares; and **the audit's fixes**
    switched on (P1.2 audit, A3 and A5).
- **Certification on the new image:** a zero-lr drive returns its start bit for bit and reads the frozen floor exactly
    ([P1.2.2](../P1.2/P1.2.2.md)); the frozen floors and the JE reference drives re-run; the run-to-run floor measured
    ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)).
- **A cost model:** time per step and per ladder read, storage per drive, and the largest batch per card at each
    candidate resolution (Question 8). Its figures set the compute budget ([Decisions](#decisions-this-design-needs)).
- **The resolution baseline:** the smallest effect today's referee and canary can detect, before P1.3.1 changes either.
    P1.3.1 improves on it, and P1.3.4 measures it again on P1.3's own streams and horizon.

**Order of work.** Two tracks, so that P1.3.1 can start before the stream exists. *Track A, which unblocks P1.3.1:*
certification, the resolution baseline, the cost model's compute half and the reader upgrades. P1.3.1's Questions 4 and
8 start as soon as the cost model exists. *Track B, which unblocks P1.3.2:* the video source and the streams,
long-horizon drive support, and VICReg both ways.

*Exit.* Track A's exit can come first: the reference numbers re-run on the new image, the run-to-run floor measured, the
resolution baseline, the cost table, and the reader upgrades tested. Track B's exit: a smoke drive at the target horizon
runs end to end on a candidate stream, logging everything P1.3.3–P1.3.6 read.

## P1.3.1 — The measurement setup

`[analysis + new runs]` *Needs P1.3.0's reader upgrades and resolution baseline, not its stream. Runs beside P1.3.2.*

Its aim is to raise the referee's resolution: the smallest loss it can tell from noise, about 2 points today
([P1.1.4](../P1.1/P1.1.4.md), Part 4). It runs no main drives. Its work is pilots on frozen weights and on saved
checkpoints, plus the smallest new runs a question needs. Questions 1–4 and 6 are levers on the referee, Question 5
sharpens the live alarm beside it, and Question 8 sets the batch the drives and the reader train at. Outside Question 4,
"resolution" means the referee's resolution. Inside Question 4, it means the input resolution, the image size.

Pilots that compare instruments on the same checkpoints can use P1.1.4's and P1.2.5's saved checkpoints, since only the
difference between instruments is read. Questions 4 and 8 run first, or alongside Question 1. The others are read at the
chosen input resolution and batch, and P1.3.2's tuning needs both. The two are chosen together, since they share one
memory budget.

One check from P1.3.0 runs here too: how much MAE's shared masks narrowed the spread between its earlier seeds
([P1.3.0](P1.3.0.md#to-p131--the-measurement-setup)).

**The referee today** is [P1.2.0](../P1.2/P1.2.0.md)'s readout ladder, read on held-out BDD val at every checkpoint,
sliced by regime (time of day × weather).

|  | Today |
| -- | -- |
| Rungs | kNN (k = 20) and a linear probe on frozen features; 10- and 100-shot fine-tunes (encoder + linear head on the pooled embedding, 150 steps, 3 label draws, lr chosen per frozen start on {1e-5, 3e-5, 1e-4}) |
| Tasks, all rungs | `scene` (city street / highway / residential) and cell-balanced `traffic light` presence (the gate tasks) |
| Tasks, frozen rungs only | P1.2.5's breadth panel: `weather` (clear / rainy / snowy), large vehicle, `bus`, `pedestrian` presence; P1.2.5 Part F's 15 exploratory object-size tasks |
| Scoring | balanced accuracy; per-image correctness saved, no probabilities |
| Input | 224 × 224, BDD's 1280 × 720 frames squashed |
| Resolution | 100-shot fine-tune: past-regime losses of 1–2 points on the daytime slice, ~3 on dawn/dusk, at the current pool; breadth at 1 point needs 3–25× the pool at 10 seeds (P1.1.4, Part 4) |

Two facts about its noise shape the options below. The image component shrinks with the pool and with a better score per
image. The seed component is real variation between drives, and only more seeds lower it: pairing drives by seed does
not ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)).

**The baseline every option is judged against** comes from P1.3.0: what today's referee and canary can detect, per rung,
task and slice ([P1.3.0](P1.3.0.md#the-resolution-baseline)). An option is judged by how far it moves that table, and no
difference smaller than its entry is read as an effect. At five seeds the two main contrasts have different limits. A
gain against the floor is limited mostly by the reader's own luck, one probe fit and three label draws, so more fits and
draws sharpen it, then more labelled frames, and more seeds barely do. Walk against IID is read on shared frames. There
more fits help most on the linear rung, and label draws and seeds alike on the 100-shot rung
([P1.3.0](P1.3.0.md#what-limits-a-gain-and-what-sharpens-it)).

### Question 1 — score each image continuously

**Why.** A right/wrong score on a binary or 3-class task carries little information per image, so much of the referee's
image noise comes from the score itself. A continuous score, such as the probe's log-loss or the Brier score, also
counts how confident the model was. It typically resolves a smaller difference from the same images. This is the
cheapest lever on the squeeze, and it reuses every existing task.

**What we know.** The reader (`scripts/read_adaptation.py`) saves only per-image correctness. Frozen rungs can be
re-read from saved checkpoints with probabilities. Fine-tune rungs must be re-run to get them. The frozen probes also
fit on one fixed subsample, which no interval resamples (P1.2 audit, A4). Resampling it is a second lever on the same
rungs.

**How it is decided.** Re-read the frozen rungs on P1.2.5's and P1.1.4's saved checkpoints, with probabilities and with
the probe fit resampled. No drive is needed. A continuous score has another unit than accuracy, so the two detectable
effects cannot be compared directly. The yardstick is P1.1.4's injected damage: the better score is the one that detects
the smaller dose, against the noise of healthy drives. The dose also restates the 2-point target on a score that has no
points. The rule, fixed before the data, is in [P1.3.1](P1.3.1.md#question-1--score-each-image-continuously). Whether
the fine-tune rungs follow is decided on the frozen rungs' result.

### Question 2 — which tasks the referee reads, per arm

**Why.** The referee can only see a loss in information some task depends on. Today it reads mostly whole-image
classification: two gate tasks on every rung, four panel tasks on the frozen rungs. A loss confined to information none
of them needs passes unseen. And a task that is easy for a backbone may hide a loss behind redundant information.

**What we know.**

- *Difficulty depends on the backbone as well as the task.* P1.2.5's screen measured headroom on frozen DINO only. A
    spatial task, per-patch drivable area, was dropped because frozen DINO already reads it nearly at ceiling. That says
    little about other tasks or other backbones: on the same screen, frozen DINO leaves room on weather, scene and the
    presence tasks. Prior art points the same way: DINO's features segment coarse regions well (Caron et al. 2021), and
    no self-supervised model's frozen features lead across task types (Ericsson et al. 2021). Both references are to be
    checked before they are cited as support.
- *Our own headroom numbers depend on our protocol.* P1.2.0 found the scene task's headroom about halved when the
    fine-tune is read at its final step rather than at the epoch a selection set picks. P1.2's ceilings were also never
    tuned (one learning rate, one seed, no early stopping), so they are lower bounds. P1.2.5's numbers are a guide, not
    a ranking to inherit.
- *At 224 px small objects are below one patch.* The median traffic light is 2.4 px wide, so "traffic light presence"
    reads intersection context. Size-thresholded tasks (P1.2.5's large vehicle) avoid this. Full-frame presence tasks
    without cell balancing restate the scene (overlap 0.65–0.71, [P1.2.0](../P1.2/P1.2.0.md)).
- *Bus-sized tasks are underpowered.* Bus had 1,314 query frames (±3.1 points) against 3,000–4,100 for the others (±1.3–
    1.7). Within BDD it cannot reach 1 point, so it is read at 2 points or descriptively.

**The criterion: sensitivity, not only headroom.** P1.2's screens chose tasks by headroom, the room to show a *gain*.
P1.3 reads *losses*. A task can have room to fall and still be insensitive. So each candidate is also scored by how far
it falls on losses of known size, divided by its noise: its resolution per task. Two sources of known loss exist:

- injected damage, weight noise at graded doses. P1.1.4's branches on each arm are saved. Cheaper still: noise applied
    directly to each frozen start, read with no drive at all;
- natural loss, the MAE-started JE walk's daytime loss against its shuffled control (P1.1.4, P1.2.5 checkpoints).

Injected noise is a screen, not a certificate ([P1.1.4](../P1.1/P1.1.4.md)). A task that misses a large injected loss is
ruled out. A task that sees it is not thereby proven sensitive to natural loss, which builds slowly, sits on past
regimes and moves the representation about 10× less per point than surgical damage ([P1.1.3](../P1.1/P1.1.3.md)).

**Candidates.** The existing gate, panel and Part F tasks; multi-label object presence over all ten BDD categories,
size-thresholded, in one head; and the spatial drivable read, re-screened on every arm, not only DINO. Cover different
kinds of information (global: weather; mid-level: scene; objects; spatial), so that a loss specific to one kind cannot
pass every task.

**How it is decided.** Per arm, a candidate is scored on three things:

- headroom (for the gain side), against a tuned ceiling: a learning-rate sweep, early stopping on a selection set, and
    several seeds;
- sensitivity over noise on the known losses (for the loss side);
- overlap with scene and time of day. A task that restates the regime key reads the walk's order, not its content.

A selection rule is written before the candidates are scored. A composite over the chosen tasks is pre-registered as one
read, and every task is also reported on its own.

#### The gain test: labels from before the change

**What today's test cannot show.** The referee fits its head on labels from every condition, night included. So the head
does the adapting, and a frozen encoder looks fine. A deployed stream brings no new labels when conditions change. The
all-conditions test also has little room. On scene, a model fully trained on the labels beats the best frozen DINO read
by 1.6 points (73.9 against 72.3). No adaptation without labels can be expected to win much there.

**The test.** The head is fitted on labels from *before* a change only, and scored on frames from *after* it. Both sides
get the same labels and the same test frames. Only the encoder differs: frozen, or adapted on the unlabelled stream. A
gain counts when the adapted encoder beats the best frozen read outright. The same frozen encoder with fresh labels is
shown beside it. It is a reference for what new labels would buy, not a rival, because a stream does not provide them.

**First evidence** (a pilot on P1.2.5's saved features, exploratory). Head fitted by day, scored on night frames:

| Task | Frozen DINO, fresh labels | Frozen DINO, old labels | DINO-init DINO, old labels |
| -- | -- | -- | -- |
| scene | 70.4 | 62.7 | 62.2 |
| traffic light | 70.0 | 64.1 | 62.9 |
| large vehicle | 83.9 | 76.8 | **81.2** |

Each cell is the better of the two outputs, patch mean and class token. Frozen DINO loses 6–8 points when its labels are
out of date, on scene too. Adapting wins back part of it on one task of three. That gain is mostly there before the
stream reaches night, so it looks like general robustness, not tracking.

**The rule differs per stream.** What counts as "before" follows from the stream's own first change. A change can carry
the test only if old labels fail there on frozen DINO. A screen of the changes our streams make, with no drive involved:

| Change | Where it occurs | What frozen DINO loses with old labels |
| -- | -- | -- |
| day to night | fleet day, uneven day, weather paths | 6–8 points, on all four tasks tried |
| night to day | reversed day | 4–13 points, on all four |
| clear to rain or snow, same light | weather paths | not clear: up to 6 points, margins of 4–7 |
| clear day to snowy night | weather paths, where both change at once | 9–11 points on three tasks, margins of 5–8 |

- *Fleet day:* labels from day; read at dusk and at night. *Reversed:* labels from night; read by day.
- *Uneven day:* labels from the first stay; read at the first entry into the other light. The later returns ask whether
    the gain lasts.
- *Weather paths:* labels from the first dwell. The change of light, alone or with the weather, can carry the test. The
    weather alone cannot yet, because val holds only 270–420 rainy or snowy frames per light.
- *Place path:* not screened. It needs labelled frames per city.

**Fixed before any adapted encoder is read:** per stream, the labels' dwell, the change that carries the claim, the
tasks and the frozen reads. A task enters on a stream if fresh minus old labels leaves room of at least twice max(2, ε),
where ε is the smallest gain the referee detects there. A gain is worth having at max(2, ε) or more
([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). The all-conditions test stays beside it as a "must not
lose" check. Its room, by the same bar and with tuned ceilings, is enough on traffic light (6.3 points) and large
vehicle (6.3), and too small on weather (3.4), pedestrian (1.7), scene (1.6) and bus (none).

*Open, to settle before P1.3.0's canary and reservations change:* the exact rule per stream; labelled train-side frames
for rain, snow and place; and whether the canary carries this test live. In the screen the presence tasks are not
balanced by scene, so its scores are not the referee's.

**The bar for leg (a).** If no arm wins this test over the long horizon on the streams that can carry it, leg (a) fails
on P1.3's setup, and the project plan's reframe applies.

### Question 3 — the fine-tune rung: its noise, its role, and the label

**Why.** Fine-tune accuracy is what a deployment that fine-tunes a task head experiences. It is also the rung that
resolves the smallest past-regime losses today. Two things limit it.

- *Noise.* Ten- and 100-shot fine-tunes over 3 label draws are noisy by construction. P1.1.4's first fine-tune rule
    fired by chance on most healthy drives and had to be recalibrated. Tens of draws per rung are needed, scored
    draw-aware. At three draws, P1.2.2's FAIL sat on its bar and the hybrid's 100-shot effects crossed zero; at 40 draws
    the FAIL held with room to spare and the effects returned
    ([P1.2.2](../P1.2/P1.2.2.md#the-fine-tune-rungs-and-their-label-draw-noise),
    [P1.2.1](../P1.2/P1.2.1.md#the-fine-tune-rungs-at-40-label-draws)). Even ten draws flipped a sign once.
- *Role.* The in-drive label P1.1.4 fixed counts a drive as `degradation` only when the linear canary fires, or when kNN
    fires and a fine-tune read drops with it. A fine-tune drop alone does not label a drive degraded.

**What P1.1.4 found about the role.** The rungs measure different things. kNN reads geometry, a linear probe reads
information, and a fine-tune reads information plus trainability: how good a starting point the weights are, which also
depends on how well they still train. One healthy drive showed the difference. Its linear reads sat in the healthy range
while every fine-tune read fell, by up to about 4 points ([P1.1.4](../P1.1/P1.1.4.md), Findings, trainability). P1.1.4
then re-scored every drive with a fine-tune drop alone counting: with a split error budget, a 2-point size floor, or
both. Every variant broke one arm's false-alarm bar, through that drive. The simplest rule the referee upholds is the
current one. So P1.1.4 keeps the label, and reports beside it a `trainability` flag: the fine-tune panel, read on its
own, firing at least 2 points below the healthy mean.

**What stays open.**

- *Freeze the label before P1.3.3's drives.* The current rule, with `trainability` beside it, is the default. A change
    needs evidence of the kind that settled it: a re-score of P1.1.4's drives, with every label that moves checked on
    the referee. One choice inside the rule is open: the layer the kNN canary reads. It reads the encoder's output,
    which may be the less favourable place to read. [P1.2.1](../P1.2/P1.2.1.md#walk-against-iid-read-per-block) found a
    kNN cost of correlation, about three points at the output, that sits in the last blocks only and is unresolved at
    the layer each encoder would be read from. Read at another layer, some `geometry` and second-route `degradation`
    labels could turn quiet. The risk runs the other way too: the second route caught one referee-confirmed loss that
    the linear canary missed, and a canary at another layer could miss it. So the canary reads at the output and at the
    candidate layers, live (P1.3.0). P1.1.4's saved checkpoints are too sparse to re-score the in-drive panel at its
    cadence.
- *Size floors in points.* Every panel measures distance in units of healthy spread, so it has no sense of size. Where
    an encoder goes still, its spread narrows, and a sub-point drop reads as significant: DINO-init DINO's fine-tune
    panel fired on drops of 0.3–0.75 points. A floor tied to the referee's target fixes that for the `trainability`
    flag. Whether the other panels and the label-free readers need one too is decided here, before their bands are
    re-fitted. Significant is not the same as large: 15 healthy seeds resolve gaps too small to matter, so referee nulls
    get a practical-size floor as well.
- *How the past-regime read treats a fine-tune-only fall.* P1.1.4's Decision 2 pre-registers the 100-shot fine-tune as
    P1.3's per-weather-regime test of a past-regime loss. A fall there can be forgetting of that regime. It can also be
    a drop in trainability, which belongs to the whole encoder and would show on every slice, the past one included. A
    contrast separates the two: the past slice against the slices still being trained on, or against the IID control on
    the same slice. Which contrast is pre-registered is decided here.
- *What `trainability` is.* The one clean case could be a weight-scale effect. The fine-tune runs at one fixed learning
    rate, so weights that grew in scale fine-tune worse, for a reason unrelated to the features. P1.1.4 did not check
    its weight norms. A protocol with a short learning-rate search, or a linear probe before the fine-tune, would
    separate the two.

**Options.**

- More label draws. Settled: ten per seed, each seed its own, which costs about a quarter of 40 shared ones for nearly
    the same precision on a gain ([P1.3.0](P1.3.0.md#to-p131--the-measurement-setup)).
- The fine-tune's batch size (Question 8).
- A two-stage schedule: a linear probe, then the fine-tune. It avoids a random head's early gradients distorting the
    pretrained features (Kumar et al. 2022, cited in P1.2.0), a plausible noise source in a 150-step few-shot fine-tune.
- Probabilities saved, for a continuous score.
- The learning-rate grid per frozen start, extended at its edges. B5-DINO's rate sat at the bottom of the grid, and the
    supervised ViT-B's at the top ([P1.2.5](../P1.2/P1.2.5.md)).
- Fine-tunes extended to the tasks Question 2 selects, if compute allows.

**How it is decided.** Size the protocol by its noise per unit of compute. At 40 draws a ladder re-read costs about an
hour per encoder per card ([P1.2.1](../P1.2/P1.2.1.md)), so at P1.3's cadence the draw count is a budget question too:
the full count at the pre-registered read checkpoints, fewer in between. Re-fit the fine-tune panel on the chosen
protocol, and re-read P1.1.4's healthy drives with it, so that the `trainability` flag's healthy rate is known. Every
encoder that is fine-tuned is checked to be trainable at all (P1.2.5, Handover). The label, the flag and the floors go
into the setup record before P1.3.3's drives start.

### Question 4 — input resolution

**Why.** 224 px was inherited, not chosen for BDD. It is the resolution the released MAE, DINO and ImageNet ViT-B/16
checkpoints were pretrained at, and P1.1.0 moved to those checkpoints. BDD's 1280 × 720 frames are squashed to it.
P1.2.0 tested an aspect-preserving centre crop and kept the squash. A higher resolution might make object and spatial
tasks readable and raise sensitivity.

**What speaks against simply raising it** (e.g. to 512 px):

- *It does not make small objects visible.* Scaled from P1.2.0's medians, a traffic light is ~5.5 px wide at 512 px and
    ~14 px at full resolution, still under one 16-px patch. A pedestrian is ~8.5 px at 512 px. Larger instances gain;
    the median small object does not.
- *It confounds the gain.* The checkpoints were pretrained at 224. At another resolution the position embeddings are
    interpolated, and frozen features lose accuracy at a resolution they were not trained at (the train–test resolution
    gap; Touvron et al. 2019, to be checked). That handicaps the frozen floor, so part of an "adaptation gain" would be
    the model adjusting to the resolution. Settling each start at the new resolution first would remove it.
- *It moves the whole setup.* P1.2's verdicts, P1.1.4's bands and power reads, and the tuned recipes all bind to 224
    (augmentations, crop scales, learning rates). Adopting a new resolution means re-establishing P1.2's question (does
    adapting beat freezing?) on it, not inheriting the answer. The label-free readers bind too. MAE's middle blocks
    (4–11) and DINO-init DINO's middle panel were found at 224, and a block's features change with the number of tokens.
    At a new resolution they remain candidates, and the injected-damage screen is re-run before P1.3.4 scores them.
- *The squash caveat moves with it.* P1.2.4's COCO control retired the squash as the gain's source only on the
    unprotected recipe. Under the protections, the MAE-init COCO margin does not clear the bootstrap
    ([P1.2.4](../P1.2/P1.2.4.md)).
- *Cost.* 512 px is 1,024 tokens against 196: roughly 6–8× the compute per step for ViT-B. The full ladder at every
    checkpoint scales the same way, and the loader must stream frames.

**Candidates.** 224 (today); 384, the usual fine-tuning resolution for ViTs; and a non-square input that keeps BDD's
16:9, such as 224 × 400 (~1.8× the tokens), which also removes the squash.

**How it is decided.** A pilot on frozen weights first: each frozen start at each candidate resolution, on Question 2's
candidate tasks, measuring headroom and sensitivity to noise injected into the frozen start. Adopt a higher input
resolution only if it clearly raises the referee's resolution per unit of cost. If one is adopted, it applies to
training and reading alike, each start is settled at it before any drive, and the P1.2 gain is re-checked on it in
P1.3.5.

**Where a start is settled matters.** Settling on BDD would make the frozen floor partly BDD-adapted. Part of the gain
P1.2 measures would then move into the floor, and the stream's frames would no longer be new to the model (P1.1.0 ruled
out only a large familiarity effect). Generic scene data is not neutral either: Places365 recovers about half of BDD's
gain on its own ([P1.2.4](../P1.2/P1.2.4.md)). So a start is settled on its pretraining data, and the shift that
settling causes is measured. The stop judges on the linear and fine-tune rungs, with kNN as a constraint: P1.1.0's well
stop watched kNN only, and on MAE it missed a linear slide (P1.1 audit, C2). The same stop rule applies to every
head-settle P1.3 runs.

**Order.** Checkpoints trained at 224 cannot be read fairly at another resolution. So if the resolution changes,
Question 2's sensitivity read on drive branches needs new branches at the new resolution.

### Question 5 — the canary

**Why and what.** Agreed in [P1.1.4](../P1.1/P1.1.4.md)'s handover: sharpen the in-drive canary modestly, since the
referee judges. Score each query image continuously beside its accuracy, and add the traffic-light task, or the tasks
Question 2 selects that the canary can afford. Split by weather once the power allows. The canary's reservation is fixed
before P1.3's stream starts, and drawn by ride ([L1](#l1--a-set-of-camera-like-streams)). Its size has a lower bound:
CKA drift needs more probe rows than features (768), or the debiased estimator ([P1.1.3](../P1.1/P1.1.3.md)).

**First: why the canary and the referee disagree in sign.** On a regime the stream has left, the canary can read the
walk as gaining where the referee reads a loss. On MAE-init JE's daytime scene linear, the canary puts the walk 1.9
points above IID, and the referee 1.0 below ([P1.1.4](../P1.1/P1.1.4.md), Findings, 1a). Sharpening the canary would
read that gain more confidently, not correct it. So the cause should be known before the canary is chosen. Four
candidates differ between the two instruments:

- the frames: a train-side reservation against val;
- the support size: 900 against about 3,500;
- the timing: the canary's last 5 readings against the end checkpoint;
- the cell weighting: the canary weights every time-of-day × scene cell equally, so night and dawn/dusk count far more
    than in val's natural mix. Small time-of-day-dependent effects flip sign this way ([P1.2.0](../P1.2/P1.2.0.md)).

The diagnostic needs no new drives. Read the canary's own frames with the referee's ladder at P1.1.4's saved
checkpoints, and re-weight to matched cells. If the flip survives, the frames cause it, and the reservation's draw needs
rethinking. If it vanishes, the protocol does, and the sharpened canary should move toward the referee's. The comparison
uses P1.1.4's method: the paired gap of gaps with an exact permutation test, with time-of-day strata weighted alike
(Decision 6; P1.1 audit, G2).

**How it is decided.** As P1.1.4 suggested: the sharpened canary and the current one are both scored by their injected
MDD on P1.1.4's saved checkpoints, and by whether they catch the small losses that disqualified the re-init controls.
P1.3's drives log both, as an ablation.

**A second known loss: collapse.** Noise and collapse load the canary's two reads differently. Noise damage costs the
linear read at least twice what it costs kNN ([P1.1.1](../P1.1/P1.1.1.md)). Total collapse costs kNN 11.7 points and
linear 1.9 ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). So a canary sharpened against noise
alone may still miss collapse, and both canaries are also scored on collapse. P1.2.5's Part E collapse drives give an
early read (DINO-init DINO, one seed each, end checkpoints only), and P1.4's collapse knobs on P1.3's JE arms give the
full one. This is a check, not a gate: the projector suite, not the canary, calls collapse.

### Question 6 — the readout layer, the token and the floors

**Why.** A frozen encoder holds more information a few blocks before its output. With its layer chosen by cross-fit on
val, B5 gains 1.3 scene linear points over its output read, and 6.6 scene kNN points. A deployment that freezes can read
from that layer at no cost, so the honest floor is the frozen encoder at its best layer. P1.2's gates read every floor
at its output. With both sides' layers chosen out of sample, the claim arm keeps its 3–4 scene points against
layer-chosen floors. The hybrids' scene gain, the protected hybrid's traffic-light gain and most kNN comparisons with
the floor hold only at the output ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors); P1.2 audit, B1).

**The rule.** Every encoder, adapted and frozen alike, chooses its readout layer by the same out-of-sample rule:
cross-fit on held-out data, or a choice on a pool large enough to choose reliably, never an in-sample choice on the
images scored. The symmetric read is primary. The conservative bound (the floor at its in-sample best layer) and the
output read are reported beside it. Reading the arm at its output against a layer-chosen floor is not a substitute: it
is asymmetric, not conservative. The selection sets P1.2 used are not reliable pools. P1.2.1's 150 + 150 set chose
layers too noisily ([P1.2.4](../P1.2/P1.2.4.md#every-read-at-each-encoders-best-layer)); on the repaired MAE it picked
the output, 2.7 val points below block 10 ([P1.2.2](../P1.2/P1.2.2.md#the-repaired-recipe-read-per-block)). P1.2.5's 450
\+ 450 set still picked weak early blocks on traffic light. On traffic-light linear, cross-fit itself read up to 0.9
points below the output, because its two halves chose different blocks.

**What this question settles.**

- *How large a pool chooses reliably,* so that the layer can be chosen on a train-side reservation (by video) rather
    than by cross-fit on val.
- *Fixed or moving.* Is the layer fixed per arm and task in advance, or re-chosen at every checkpoint? A layer re-chosen
    per checkpoint can follow the information around a regime-local loss and hide it. Natural forgetting sat in blocks
    4–11 and was invisible at the output ([P1.1.3](../P1.1/P1.1.3.md)). Every block is reported regardless.
- *The token and the norm.* Mean-pooled patches are primary today, with `cls` secondary. DINO was trained on `cls`. The
    supervised ViT-B's `cls` output beats all its mean-pooled blocks on traffic light, and removes the protected
    recipe's margin there ([P1.2.4](../P1.2/P1.2.4.md)). Block 12 is read before the final norm, with large outlier
    dimensions. Both choices are part of "the best readout".
- *The floors per arm.* Each gain is read against two floors at their best readout: the arm's own frozen start (what
    adaptation adds; the gate), and the best frozen off-the-shelf backbone (whether freezing a better model would do as
    well). The floors on hand are B5 (MAE), B5-DINO, DINO's released student and the supervised ViT-B. The supervised
    ViT-B is best on scene, and DINO on traffic light
    ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)).

**The evidence for the selection filter's layer.** kNN stands in for the filter's input, and the pipeline reads the
output by default. P1.3 need not choose the filter's layer; the choice belongs to the filter's design (Phase 2), and
Phase 1 supplies its evidence. The layer moves both the frozen baseline and the geometry cost of adapting. The repaired
MAE is the exception: its scene kNN cost of about a point runs through every depth, so no layer avoids it
([P1.2.2](../P1.2/P1.2.2.md#the-repaired-recipe-read-per-block)). So P1.3 reads kNN, and its bands, at the output and at
the chosen layers, for every arm and checkpoint. Phase 2's coupling test adds the direct test.

### Question 7 — who decides a branch is damaged

**Why.** A label-free reader is screened on injected damage, and asked for sensitivity only on the branches that count
as damaged. In P1.1.4 the canary's label decides which those are, so every reader's verdict moves with the label's
definition. P1.1.4 met this directly. Under a simpler label, one DINO-init DINO branch dropped out of the called set,
and two readers that had missed only that branch passed. The referee showed the branch had lost information like its
siblings ([P1.1.4](../P1.1/P1.1.4.md), Findings, how much the label depends on its definition). The canary is coarse, so
its label is a noisy judge of which branches are damaged.

**Scope.** P1.3 needs this for the readers it pre-registers: MAE's middle-block panel and DINO-init DINO's. The JE
channel and the specificity anchors belong to [P1.6](../index.md#studies), which reuses the rule.

**The option.** Let the referee decide. A branch counts as damaged when the referee reads it below its twin by a margin
fixed in advance: for example one twin SD (P1.1.4's control rule) or the 2-point target. The referee reads the branch's
start state, right after the damage, so it can confirm the damage at the moment a reader is asked to fire.

**What it costs.** The referee becomes the arbiter of both the controls and the doses, so its own power matters more.
Three seeds give it little, which is why P1.1.4's control rule sits at one twin SD and errs toward rejection. The canary
keeps its job as the live alarm, but stops judging the readers.

**How it is decided.** Re-score P1.1.4's reader screen with referee-called branches, and report which verdicts move. Fix
the rule before P1.3.4 screens any reader.

### Question 8 — batch size, in the drive and in the reader

**Why.** Every drive and every fine-tune so far has run at batch 32. The number was inherited from P1.0.2's harness
default, never chosen, while the reference recipes train at batches of hundreds to thousands. None of our objectives
uses negatives, so the contrastive case for large batches does not carry over directly. But batch statistics do the work
that negatives do elsewhere. SimSiam's normalisation layers act across the batch: without them, SimSiam collapses on
ImageNet (67.9 → 35.1 points; VICReg's Table 4). DINO's centre is a running mean of the teacher's outputs over about the
last ten batches. VICReg's terms are batch statistics too. What they need is a varied batch, and batch size is one route
to it. Batch size also sets the gradient noise, the number of updates per frame and the learning rate, so it is part of
the recipe the bands bind to.

**Why here, not in P1.3.2.** Three of this substudy's own decisions could move with it.

- *Question 4.* Input resolution and batch size share one memory and compute budget. A higher resolution may leave no
    room for a larger batch on one card. So the two are chosen together, from the feasible pairs in P1.3.0's cost model.
- *Question 3.* The fine-tune rung trains at batch 32 too. At 10 shots that is nearly the whole labelled set per step,
    at 100 shots a small fraction of it. So the rung's batch is a lever on its noise per unit of compute, which Question
    3 sizes. The label's `trainability` flag and size floors are also read on drives whose dynamics depend on the batch.
    At a fixed learning rate, a smaller batch takes more steps per frame, so the weights drift further per frame. And
    the one clean `trainability` case may be a weight-scale effect.
- *Question 2.* Task sensitivity to natural loss is read on drive checkpoints, all trained at batch 32. If a larger
    batch changes the kind of loss a drive suffers, the ranking could change with it.

Most of the rest is safe. Pilots on frozen weights involve no training batch. And a comparison of two instruments on the
same checkpoints shifts both alike.

**How it is decided.**

- *The reader's batch,* as part of Question 3's protocol, sized by noise per unit of compute.
- *A batch scout for the drives.* One-pass drives on P1.2's keyframe stream, which this substudy can run before the
    video stream exists. Batch 32 against a larger batch, such as 128 or 256, as far as the cost model allows at the
    candidate resolutions, with the learning rate re-tuned for each, at matched frames seen, at 3 seeds. They run on the
    joint-embedding arms, whose objectives use batch statistics. MAE's objective uses none, so it is read last, if at
    all. P1.3.0's certification drives at batch 32 count toward the scout's first level. The scout reads the gain
    against the frozen floor on every rung, the batch statistics themselves (SimSiam's normalisation, DINO's centre and
    the entropy of its target), the weight norms, and the spread between seeds.
- *A robustness check on this substudy's choices.* The pilots that read drive checkpoints (Question 2's natural-loss
    sensitivity, Question 3's label and flag) are repeated on the scout's larger-batch checkpoints. A choice that flips
    is not settled here.
- *What carries to P1.3.2.* The candidate batch sizes, or a single one if the scout is clear. The keyframe stream is
    less correlated than the video stream, so a batch effect in the scout is likely a lower bound, and a null is not
    conclusive. P1.3.2 makes the final choice on the video stream, together with how each batch is composed.

*Exit of P1.3.1.* The instrument half of the setup record: the resolution of the referee and the canary after the
changes, against P1.3.0's baseline; the input resolution and how each start was settled at it; the referee's score per
rung, with the targets in its units; the task panel per arm, the composite and the rule that chose them; the fine-tune
protocol, draws and learning rates; the label, frozen, with the `trainability` flag and the size floors; the canary's
tasks, score, layers and reservation, and why it disagreed with the referee; the readout-layer rule and the floors per
arm; who decides a branch is damaged; the reader's batch, and the batch candidates for the drives, with the scout's
read.

## P1.3.2 — Recipes

`[new runs]` *Needs P1.3.0's stream and P1.3.1's input resolution. Hands P1.3.3 two recipes per arm.*

Recipe tuning moves here from P1.2. It runs at a short horizon, one to two passes' worth of frames, on the new stream: a
grid at the full horizon would cost a campaign per cell. The catch: a short horizon favours the recipe that pays
fastest, and that can be the one that forgets most later. So each arm hands P1.3.3 two recipes, the chosen one and an
alternate. By default the alternate sits on the other side of the learning-rate trade-off: gentler, or more plastic.
P1.3.3 chooses between the two at the full horizon.

The carried recipes are the starting points:

| Arm | Carried recipe | Source |
| -- | -- | -- |
| DINO-init SimSiam | the protections (layer-wise lr decay 0.75; no weight decay on norms, biases, position embeddings and tokens) at lr 9e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE-init JE | the protections at lr 3e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE | the paper's 512-d × 8 decoder plus the protections | [P1.2.2](../P1.2/P1.2.2.md) |
| DINO-init DINO | the protections; lr to re-choose with the student-drift fix | [P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e) |

- *Collapse.* The carried recipe for DINO-init SimSiam does not last. On P1.3.0's smoke drive (512,000 frames, one seed)
    its encoder's RankMe fell from 276 to 2.4, and scene kNN by 16 points, while the linear read rose. P1.2.5's one-pass
    drives already show the fall, on the walk and shuffled, and more slowly at lower learning rates
    ([P1.3.0](P1.3.0.md#a-drive-at-the-target-horizon)). So a short horizon can pass a recipe that collapses later, and
    each cell's encoder RankMe is read beside its rungs.
- *The rule.* Quality is judged on the linear and fine-tune rungs, with kNN as a constraint. A rate chosen on the linear
    rung spent the others unseen ([P1.2.5](../P1.2/P1.2.5.md)). The choice reads at least scene and traffic light. Gaps
    below the selection set's resolution count as ties, broken by a default stated in advance.
- *The selection set.* About 1,800 query frames per class, four times P1.2.5's, with five seeds per cell. That resolves
    about 1 point against P1.2.5's 2.3, which its choice needed partly by luck
    ([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). It is drawn by ride, and it carries labels
    for every rung the rule reads.
- *The grid.* Both chosen cells sat at the top of their grids, so the grids extend upward. Weight averaging enters the
    grid. Every schedule is open-ended ([L2](#l2--a-horizon-long-enough-to-differentiate)).
- *Batch size and composition.* The final choice, on the video stream, from the candidates P1.3.1's scout hands over
    ([Question 8](#question-8--batch-size-in-the-drive-and-in-the-reader)), together with how each batch is composed:
    frames from one clip, or from several clips at once ([L1](#l1--a-set-of-camera-like-streams)). The learning rate is
    re-tuned for each size, and arms are compared at matched frames seen. The frame rate is fixed at 5 per second (L1),
    so the number of clips in a batch sets how alike its frames are.

**The VICReg ablation.** VICReg (Bardes, Ponce and LeCun 2022, [arXiv 2105.04906](https://arxiv.org/abs/2105.04906))
trains a joint-embedding model with three terms on a batch of embeddings. *Invariance* pulls two views of an image
together. *Variance* keeps the spread of every embedding dimension across the batch above a threshold γ: a hinge on the
standard deviation, so it goes quiet once the spread is large enough. *Covariance* pushes different dimensions to carry
different information. The last two prevent collapse by construction. All three act on the projector's output, for each
view separately.

- *The question.* Should VICReg's terms join the protections as a default? The protections guard against forgetting, by
    keeping the early layers near their pretrained state. The VICReg terms would guard against collapse. Two approaches
    are tried:

    - *the terms as a regulariser,* added to each arm's own objective;
    - *VICReg as the whole objective,* a fifth joint-embedding variant on the DINO and MAE starts.

- *What the paper shows about the first approach.* Added to SimSiam (100 epochs on ImageNet), the variance term alone
    gained 0.2 points, and variance with covariance lost 0.3. Added to BYOL, whose teacher is an average of the student
    as DINO's is, variance gained 0.9 and variance with covariance 0.2 (Table 4, with μ = 1, ν = 0.01). The gains shrink
    with longer training. The authors read them as countering a very slow collapse in methods that rely on a
    stop-gradient or an averaged teacher. A long horizon is where such a slow collapse would show, so the gains could be
    larger here, or smaller. The paper did not test video, ViT-B, DINO, MAE or continued training from a pretrained
    model, and its smallest batch was 128 (1.3 points below its 2,048). So it is a starting point, not a prediction.

- *Why it may help here.* Collapse is driven by low data variance against augmentation variance (Jing et al. 2022). A
    correlated stream lowers the variance within a batch. On BDD's correlated frames, DINO's centred target already goes
    near-uniform ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)), and a camera-like stream
    makes the frames in a batch more alike still.

- *Why it may hurt here: a batch of near-duplicates.* The variance term is computed across the batch, and acts as an
    implicit negative: it forces the embeddings in a batch apart. A batch of consecutive frames holds near-duplicates,
    so the term would push near-duplicates apart, against the stream's own structure.

- *Where the statistics come from.* So the variance and covariance statistics need not come from the received batch. Two
    candidates:

    - the frames currently and recently selected for training, the frames that matter to the model;
    - a preset set of keyframes, re-encoded by the current model every few steps.

    The paper is silent on both, so they are tested, not assumed. Three cautions. Stored embeddings go stale: a queue of
    old embeddings keeps the old spread, and could hide a collapse of the live model. Statistics pooled across
    consecutive batches can be noisy enough to bias the loss (the paper's remark on W-MSE). So a re-encoded keyframe set
    is the safer of the two. And a covariance matrix estimated from n frames has rank at most n − 1. At batch 32 and a
    projector hundreds or thousands of dimensions wide, the covariance term can never reach zero, and fights the
    variance term. A larger statistics set eases this too. The keyframe set is disjoint from every reservation the
    referee and the monitor read.

- *Our projector hides the variance.* Our SimSiam projector ends in a batch normalisation without learned scale
    (`BatchNorm(affine=False)`), which sets every dimension's spread to 1 on each batch. A variance term on its output
    is therefore satisfied by construction. Acting before that last normalisation helps little: the projector's earlier
    batch normalisations rescale whatever spread the encoder has left. Shrinking the settled start's spread 1,000-fold
    leaves the spread there unchanged ([P1.3.0](P1.3.0.md#vicreg-built-both-ways)). So a term in the projector reacts to
    a complete collapse, not to an encoder on its way there. A term on the encoder's own features sees both, and is the
    first candidate for SimSiam.

- *Consecutive frames as views.* The paper's views need not be augmentations of one image: it pairs images with
    captions, and raw audio with spectrograms. So neighbouring frames of a clip could serve as the two views, turning
    the stream's correlation into a training signal. In a batch of consecutive frames, though, invariance would pull
    frame t toward t + 1 while variance pushes the batch apart. This variant needs the statistics from a wider set
    (above).

- *An anchor against forgetting.* The two views need not share weights: VICReg trained well with different weights, and
    even different architectures, in each view (Table 5). So one view could come from the frozen start, or a slowly
    averaged copy of the arm, on the same image. The invariance term then anchors the adapted encoder to what it knew, a
    protection against forgetting in VICReg's own terms. The paper did not test a frozen view, or forgetting. CaSSLe did
    (Fini et al. 2022, [arXiv 2112.04215](https://arxiv.org/abs/2112.04215)): it ties the current encoder to a frozen
    copy of its past self, with VICReg among its six methods, and keeps only the invariance term for the tie. It needed
    a small trainable predictor between the two: without one, the three methods it checked lost 3–6 points (VICReg was
    not among them). So the anchor itself is known. What is new here is the setting: a pretrained start, a camera-like
    stream and no task boundaries. A trainable projector could absorb the drift and weaken the anchor, so the anchor
    acts on the encoder's features or through a fixed map.

- *A dormant guard rail.* With γ set to a fraction of the pretrained model's own spread per dimension, the variance term
    stays quiet on a healthy drive and acts only when a dimension's spread declines. The share of dimensions on which it
    is active is then a cheap health signal in itself. It needs its statistics from the keyframe set: a batch of
    neighbouring frames spreads less than the start did on independent ones, so on the batch it fires on a healthy arm,
    on a share of dimensions that swings from step to step. The paper's fixed γ = 1 is far above what our starts have,
    so there the term pushes the spread up instead of guarding it ([P1.3.0](P1.3.0.md#vicreg-built-both-ways)). The
    covariance term has no hinge, and is never quiet.

- *Per objective.* For the SimSiam arms, the variance term alone is the first candidate, since covariance cost a little
    with a stop-gradient in the paper. For DINO, the terms act at the head's bottleneck: a covariance over its ~65k
    prototype outputs is infeasible. DINO normalises the bottleneck's length afterwards, so there the variance term
    could be satisfied by scale alone, which is untested. For MAE, the terms on the pooled encoder embedding are one
    form of the combined objective that MAE's second pass lists (below). There is no invariance term there, and the MAE
    loss supplies the learning signal, which is untested. The paper's projector, three layers of 8,192, is larger than
    ViT-B itself; a narrower one cost it a few points, so its width is part of the variant.

- *Coefficients.* As an added regulariser, the paper used μ = 1 (variance) and ν = 0.01 (covariance). As the whole
    objective, λ = μ = 25 and ν = 1. It was stable with λ ≈ μ and ν below μ. At our batch size, ν is scaled down, or the
    statistics set enlarged.

- *What it does to the readers.* The plan's collapse suite reads per-dimension variance and covariance
    ([metrics](../../../project-plan/metrics.md)). A loss that optimises those quantities makes them poor readers on
    that arm: a measure that becomes a target stops measuring. On the projector they are pinned outright. The paper
    shows the terms reach the backbone too: they raise the spread, and lower the correlation, of the encoder's features.
    So the backbone's readers, backbone RankMe among them ([P1.1.1](../P1.1/P1.1.1.md)), stay informative but are
    coupled to the loss. They are judged against the arm without VICReg, at matched settings, not against absolute
    bands. How best to measure collapse on an arm that optimises the collapse readers is open, and settled before the
    variant is read. P1.4, which reads collapse, takes the VICReg variant as a contrast.

- *How it is decided.* Per arm, both approaches, at one or two weights and the most promising statistics source, at 5
    seeds per cell, by the recipe rule above, with the collapse watch beside it. A variant becomes a default only if it
    helps, or ties with no cost on any rung. If its read is a tie, it becomes that arm's alternate in P1.3.3, since
    collapse pressure grows with the horizon.

- *Why now.* The bands bind to the recipe. A protection adopted after P1.3.4's calibration would void it.

**MAE's second pass.** It opens MAE's arm ([P1.2.2](../P1.2/P1.2.2.md), Handover). Its one-pass baseline is the repaired
recipe's per-block profile. Its levers:

- the longer horizon, the most promising: the canary was still recovering when P1.2.2's pass ended, with a positive
    slope on every seed;
- the learning rate and a warmup *with* the large decoder. Every lr and warmup arm in P1.2.2 used the small decoder. The
    MAE paper's scaling rule gives about 1.9e-5 at batch 32, against the 1e-4 run;
- a decoder larger than the paper's, since decoder size cuts both ways (P0.5, P1.2.2);
- the mask ratio;
- a combined objective: MAE's loss plus a joint-embedding term, such as the VICReg terms.

It is read with a fine-tune probe, since label-free probing can understate MAE forgetting (Phase 0 handover).

**DINO-init DINO.** P1.2's DINO-objective drives started the student from the released student, so the read encoder
drifted toward it at any rate. The fix is certified on a zero-lr drive. Its first drive at a real rate is here, and is
the direct test of the objective's own gain (P1.2 audit, A2). The learning-rate grid was chosen on drifting drives, so
it is re-chosen. The momentum schedule is chosen here, open-ended ([L2](#l2--a-horizon-long-enough-to-differentiate)).
The arm is read against B5-DINO, with the released student as a second reference. On BDD's correlated frames, DINO's
centred target goes near-uniform, and a camera-like stream makes the frames more alike still. The centre is a running
mean of the teacher's outputs over about the last ten batches (momentum 0.9), so on a correlated stream it may follow
the current regime. Whether that explains the near-uniform target is checked, and a slower centre is a cheap lever. At
lr 1e-5 the target is near-uniform on most steps of P1.3.0's smoke drive too
([P1.3.0](P1.3.0.md#a-drive-at-the-target-horizon)). So this arm's collapse watch starts with its first drive: the
projector suite read against the walk's own healthy spread, backbone RankMe beside it, neither gating the other.

**Settling heads.** Every new head is settled on the frozen encoder before adapting: a larger decoder, a combined
objective, DINO's heads. Plateaus so far took 550 (JE), 1,430 (MAE, 64-d decoder) and 2,522 steps (MAE, 512-d). The stop
rule is Question 4's.

**Fidelity to the reference.** Before the first tuned drive, the frozen encoders' features match the released reference
implementation's, and every recipe default matches the reference recipe or is recorded as a deliberate deviation (P1.2
audit, A5). P1.2.2's undersized decoder was this kind of gap, and it cost a substudy. The known deviations:

- the LayerNorm epsilon: 1e-5, against the released models' 1e-6;
- MAE's reconstruction target: raw pixels, not ImageNet-normalised;
- each crop draws its augmentation once per batch, not per image (DINO and SimSiam);
- DINO runs without the released gradient clip (0.3), last-layer freeze and weight-decay schedule, and the harness clips
    at 1.0;
- DINO's centre is estimated before step 0, because the checkpoint holds none;
- local crops run on interpolated position embeddings;
- every arm trains at batch 32, against the reference recipes' batches of hundreds to thousands, and its learning rate
    was not scaled for it (Question 8).

P1.2 kept the first two, because B5 and every adapted arm share them. P1.3 decides each at its own setup.

*Exit of P1.3.2.* Two recipes per arm, with their selection evidence; the VICReg verdict; the schedules; the fidelity
record.

## P1.3.3 — The horizon

`[new runs]` *Needs P1.3.0–P1.3.2. Hands P1.3.4 the horizon, one recipe per arm, the stream set and the first spreads at
full length.*

How long must a drive run for adaptation to separate from freezing, and for forgetting to show, if they do? Each arm
runs long walk drives on every candidate stream, beside IID drives, with both of its recipes from P1.3.2, at the seed
count a first power estimate supports (at least 3 per stream and recipe). The drives run to the longest horizon the
budget allows, and at least to the working target ([L2](#l2--a-horizon-long-enough-to-differentiate)). Every prefix is a
shorter drive, so one set of drives reads every length. Every rung is read at a dense cadence, on the measurement setup
P1.3.1 settled.

**What it reads.**

- *When does adaptation beat frozen by a margin worth having?* The gain against both floors, per regime, against time
    spent in the regime and against total length. The reads that matter most are on the regime the stream is in, and on
    regimes far from pretraining. The margin is the two-tier rule in
    [L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard), fixed before these drives. Significance alone is not
    enough: a gain worth adapting for has to be large enough to matter.
- *When does degradation show?* Walk against IID on each regime the stream has left, against time since departure, on
    every rung, labelled by the frozen label. These reads choose the horizon. They are not claims: claims are confirmed
    in P1.3.5 and P1.3.6 on fresh seeds, after the gate.
- *Loss of plasticity, a first read.* Time to pay on each newly entered regime, early in the drive against late.
- *The recipe per arm.* The two recipes compared along the whole horizon, by the recipe rule. Their difference is also a
    first map of the trade-off by learning rate: what a faster rate buys on the current regime, and what it spends on
    the regimes left behind.
- *The stream set,* confirmed: which streams show the clearest dynamics, and whether one adds nothing.

**The stopping rule, stated before the drives.** The campaign's horizon is the shortest length at which the gain and the
loss have each either crossed their stated size or flattened. "Flattened" is defined in advance: for example, no change
beyond the run-to-run floor over the last fifth of the drive. If neither crosses by the longest affordable length, that
is itself the finding, and the campaign runs at that length.

**Not a coarse pilot.** A coarse pilot that chooses badly costs more than a campaign at full resolution. So these drives
use the full measurement setup at full resolution: the stream, recipes, cadence and readers the campaign uses. If
nothing changes after them, they join the campaign as its discovery half
([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)).

*Exit of P1.3.3.* The horizon and the cadence; one recipe per arm; the stream set; the first spreads at full length.

## P1.3.4 — The gate, the healthy null and the power read

`[new runs + analysis]` *Needs P1.3.1–P1.3.3. Hands P1.3.5 and P1.3.6 the pre-registration.*

This substudy calibrates the readers on P1.3's own recipes, streams and horizon, sizes the reads, and writes down every
claim before the data. The bands move more with the learning rate than with the start ([P1.1.4](../P1.1/P1.1.4.md)), so
this runs after the recipes are fixed, never before.

### The gate

From [P1.1.4](../P1.1/P1.1.4.md): P1.3 reads degradation on an arm only once both hold.

1. *Its label-side panels pass the false-alarm bars on the recipe P1.3 reads.* The bands are re-fitted on P1.3's own IID
    drives: 10 calibration seeds and 5 fresh ones, named before the data. The bars are at most 2 of 15 false alarms per
    panel and at most 1 of 15 `degradation` labels. Every IID seed gets the full ladder at every read checkpoint. The
    fresh seeds stay out of the fine-tune panel's fit (P1.1 audit, G5). A check that cannot be read is flagged, never
    defaulted to a label.
1. *Its per-regime and breadth pools are sized from the power read,* and the past-regime target is pre-registered: 2
    points, or its equivalent in P1.3.1's score.

A label-free reader is not part of the gate. Arms with no passing reader are read through labels.

### The healthy null and the readers

- *Bands per arm,* on the streams, recipe and horizon P1.3 reads, at the cadence it reads. A reader is calibrated on the
    grid it will be read on: pooled drift fires more often on a dense grid ([P1.1.3](../P1.1/P1.1.3.md)).
- *DINO's objective, at P1.3's rate.* Read post hoc against healthy bands, the projector's signals called both of
    P1.2.5's forced-collapse switches early and stayed mostly quiet on healthy drives. The backbone followed later, on
    one switch only ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). Those bands hold only at
    9e-5, rest on six walks, and carry the walk's order. So they are fitted again at P1.3's rate, on P1.3's streams. The
    projector leaving its band before the backbone is a lead for P1.6.
- *The pre-registered label-free readers.* MAE's middle-block panel (blocks 4–11, from P1.1.3) and DINO-init DINO's
    middle panel are scored out of sample on P1.3's drives (P1.1 audit, B1 and C1). Their injected-damage screen is
    re-run on P1.3's own drives, since the recipe and horizon changed. Every damage screen carries a specificity arm, a
    large weight change with no information loss ([P1.1.2](../P1.1/P1.1.2.md)). Re-init top 4 failed the referee on
    every arm; the next candidate is re-init of the top block alone ([P1.1.4](../P1.1/P1.1.4.md)). Their sensitivity to
    natural loss needs P1.3.6's positive controls.

### The power read

P1.3's pools and seed counts come from the referee's power, and P1.3.1 changed it. So P1.1.4 Part 4 is re-run on the
settled referee: per slice, rung and task (or composite), the minimum detectable past-regime loss at α = 0.05 (Holm) and
80% power, and the pool and seed count each needs to reach the targets. Additions over P1.1.4's version:

- *At the full horizon.* The spread comes from P1.3.3's drives at the horizon actually run, not from one-pass corpora. A
    random-walk-like spread grows with the horizon.
- *Per stream.* Seeds are counted per stream, and the claims say whether they hold per stream or across the set.
- *The targets, restated.* Decision 1: past-regime losses at 2 points, with what 1 point would take also reported.
    Decision 2: per weather regime, the 100-shot fine-tune at 10 seeds, only in cells where 2 points is reachable; kNN,
    linear and the other cells are descriptive. Decision 3: breadth at 1 point, which needs 3–25× the val pool at 10
    seeds on three tasks; bus is read at 2 points or descriptively.
- *The loss's shape.* Power depends on when and how a loss appears: sustained, in the last quarter, or at the final
    reading alone ([P1.1.0](../P1.1/P1.1.0.md)). Natural forgetting builds slowly and sits on past regimes, while
    injected damage is sudden and diffuse. So the simulation injects a gradual, late, regime-local loss, shaped by what
    P1.3.3 saw.
- *The current regime too.* The tracking question reads a gain on the regime the stream is in. Its subsets had ±5–10
    point intervals in P1.2.1, so tracking is sized as well.
- *The reading cadence.* The test takes the maximum over checkpoints, so more read checkpoints raise the bar a loss must
    clear. Denser checkpoints also multiply the ladder's cost. The simulation is run at the cadence P1.3 will read.
- *The reservations, sized together.* The canary, the breadth pool, the selection set and the head-settle slice all come
    out of the stream. Each is disjoint from the others and from all SSL training, drawn by ride from a fixed seed. A
    reserved clip costs the stream few frames ([L1](#l1--a-set-of-camera-like-streams)), but a pool's power grows only
    with the square root of its size. So all four are sized jointly.
- *A per-drive false-alarm budget.* The rule holds α = 0.05 per panel, yet a healthy drive alarmed on about 20% over two
    panels ([P1.1.1](../P1.1/P1.1.1.md)). P1.3 multiplies the panels: tasks per arm, kNN at several layers, middle
    blocks. So a family-wise false-alarm budget per drive is pre-registered.
- *The run-to-run floor.* The spread between seeds already contains it, so it is not added on top. It is re-measured at
    the full horizon, with one repeated seed per arm, for the reads that compare single drives
    ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)).

### The claims and their bars

Written and committed before P1.3.5's first confirmation drive. Each question's primary contrasts form its own small
family ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). P1.3.4 is the first substudy to name families
this way, so its detail doc states why, where it first names them: corrected as one family, P1.2.5's 148–288 reads could
pass nothing, whatever the data ([Phase 1's rule](../index.md#methodology)).

- *What "adapting beats freezing" means.* P1.2's gate judged JE on information (its linear rung) and MAE on trainability
    (its 100-shot fine-tune). One definition is fixed across arms: information, geometry, trainability, or a stated
    combination, such as information up with no trainability lost ([P1.2.1](../P1.2/P1.2.1.md)). The claim needs the
    margin worth adapting for, and says which tier it reaches
    ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). It is the rule P1.3.3 used.
- *What "degraded" means.* Three choices are made explicit ([P1.1.4](../P1.1/P1.1.4.md), Open directions). The
    reference: the frozen start, or the matched IID control. The rung: kNN (geometry), linear (information), fine-tune
    (information plus trainability). The slice: per regime, at every checkpoint. Forgetting is a past-regime loss that
    persists. A transient dip on a regime the stream is not in, which recovers when the stream returns, is
    specialisation, read separately: 3 of 5 healthy JE walks showed one ([P1.1.1](../P1.1/P1.1.1.md)).
- *Which contrast separates the stream from the recipe.* The fall since the stream left a slice cannot separate the
    stream's effect from the recipe's ([P1.1.4](../P1.1/P1.1.4.md)). Only walk − IID per slice can, so it is the primary
    contrast.
- *The hypotheses.* P1.2.5's leads are hypotheses to pre-register here ([P1.2.5](../P1.2/P1.2.5.md)). They are listed
    under P1.3.5 and P1.3.6. P1.3.3's exploratory reads may add more.
- *How the arms are chosen between.* The rule that picks the arm, or arms, carried into Phase 2, fixed before the
    confirmation reads.

*Exit of P1.3.4.* The setup record, complete and frozen: the instrument half from P1.3.1, the recipes from P1.3.2, the
streams and horizon from P1.3.3, the bands and the gate's verdict per arm, the label-free readers kept or returned to
candidates, pool sizes and seed counts per arm and stream, and the claims.

## P1.3.5 — Adaptation over the long horizon

`[new runs]` *Runs the confirmation drives that P1.3.6 also reads.*

The main campaign: per arm, walk drives on every stream of the set, beside their IID controls and the frozen floors (B5
and the positive control are read beside every run, as Phase 1 requires). The confirmation seeds are fresh. P1.3.3's
drives join as the discovery half where nothing changed after them. This substudy reads the plasticity side.

- **Leg (a), re-established.** Does each arm beat its two floors, at their best readout, by the stated margin, on P1.3's
    setup? The main read fits the head on labels from before each stream's change
    ([Question 2](#the-gain-test-labels-from-before-the-change)); the all-conditions read must not lose. Every rung is
    read at every checkpoint, so the time-to-payoff curve covers the whole horizon.
- **Tracking.** While the stream is in a regime, does the arm gain on that regime against frozen, most of all on regimes
    far from its pretraining?
- **Loss of plasticity.** Over the long horizon, does the speed of adapting to a newly entered regime decay? Read with
    dormant-unit and weight-norm diagnostics (Dohare et al. 2024). The weight norms also test whether `trainability` is
    a weight-scale effect (Question 3).
- **MAE's horizon.** Does MAE pass its frozen start with more training?
- **Continuing against adapting once** (a pre-registered ablation; P1.2 audit, D1). P1.2 shows adapting on in-domain
    data beats freezing, but on a fixed domain that equals one offline adaptation. Frozen copies of a drive's
    checkpoints serve as the arms that adapt once, or a few times on a refresh schedule, each run into the rest of the
    stream beside the drive that keeps learning. They are read on the regime the stream is in and on the regimes it has
    left, at every rung. The schedule and the split are fixed in advance. Stopping earlier also trains for less, which
    alone favours the earlier checkpoint on kNN, so the contrast is matched in steps or in schedule
    ([P1.2.5](../P1.2/P1.2.5.md)). P1.2's read is exploratory: no difference detected on gentle recipes, at about ±2–2.5
    points.
- **The use-everything reference.** An offline, multi-epoch drive on all of a stream's frames, IID: the ceiling the
    project plan asks for early (B0, [experiments](../../../project-plan/experiments.md)). It frames how much of that
    ceiling continual learning reaches.
- **Attribution under P1.3's recipes.** JE switches the objective, so a JE gain could come from the switch rather than
    the data. The recipe moved MAE-init JE's attribution verdict: MIXED with the protections, STREAM-SPECIFIC without
    ([P1.2.5](../P1.2/P1.2.5.md)). So the off-domain controls are re-run, not optional. They run under P1.3's recipes,
    at ≥5 seeds, matched in unique images at the long horizon, read by Question 6's rule. They use a tighter off-domain
    filter, since P1.2's COCO and Places365 controls kept some street content (P1.2 audit, B9). Off-domain images have
    no video order, so the controls compare against the IID drive, not the walk.
- **Driving content, or distance from ImageNet?** (an ablation, from P1.2.4). On P1.2.1's recipe, BDD drives beat
    matched off-domain drives. Everyday photos (COCO) recover a tenth to a fifth of the gain, and scene photos
    (Places365) about half. The step from Places365 to BDD is not separated. BDD may help more because it is driving
    data, or because it is newer to an ImageNet-pretrained encoder. Why it matters: in the second case, a deployment
    could adapt once, offline, on any data far enough from ImageNet, and skip its own stream. P1.2.4's yardstick, MAE
    reconstruction error, cannot separate the two, because it mostly tracks image contrast
    ([P1.2.4, A4](../P1.2/P1.2.4.md#the-novelty-measurement-a4)). So the ablation uses a design that needs no yardstick:
    a drive on daytime BDD frames only. They carry driving content, and they read less novel than COCO under every
    version of the yardstick. If they recover BDD's gain, novelty does not explain it. With video frames, daytime BDD is
    no longer limited to 29k keyframes, so the drive can match the others in length. It has no night frames, so its
    night task is confounded, and is read descriptively.
- **Pre-registered hypotheses, gain side** ([P1.2.5](../P1.2/P1.2.5.md)): the 9e-5 recipe's 10-shot gain on night, from
    continuing and from one refresh; freezing early beating continuing on pooled scene kNN; and DINO-init DINO's
    large-vehicle gain at night with labels from the day. No small-object gain is carried: none survives a correction
    with a tuned probe.

**A conditional ablation: the MAE ceiling test** (from P1.2.3). It runs only if MAE still does not pass its frozen start
over the long horizon. MAE starts from a shrunk start, P1.5's shrink-and-perturb dial, and is read against its own
frozen start and against B5. If it gains against its own start, its no-gain at full strength is a ceiling, not an
inability to adapt.

## P1.3.6 — Forgetting and the cost of correlation

`[new runs + analysis]` *Reads P1.3.5's drives. Adds the positive controls as branches.*

The stability side, and the exit gate's leg (b).

- **Forgetting on the JE arms.** Past-regime loss per slice, on every stream and every regime it leaves behind, at every
    checkpoint, on every rung of the readout ladder, on the task panel P1.3.1 chose. It is judged on the referee, with
    P1.1.4's label read against the arm's healthy IID bands: `degradation` when the linear rung drops, or kNN drops with
    a fine-tune rung beside it; `geometry` for kNN alone; `trainability` for a fine-tune drop alone. The canary is the
    live alarm, not the judge.
- **The cost of correlation, by dose.** Walk against each IID control: the global frame shuffle (all order removed) and
    the clip shuffle (only the path removed) ([L1](#l1--a-set-of-camera-like-streams)). Does the cost grow with realism,
    as a camera-like stream predicts?
- **Recovery.** Where a loss appears, does it persist, and does it return on re-exposure? The project plan's offline
    audits apply after a fire: recoverability, and savings on relearning ([metrics](../../../project-plan/metrics.md)).
    P1.1.1's recovery pass is a ready-made design: steps on disjoint IID data, beside a restart-matched control. Each
    loss is summarised as backward transfer and the forgetting measure, per regime left.
- **Positive controls.** The exit gate requires the positive control to fire. On JE, injected damage of known size is
    the control. On MAE, a natural forgetting control is needed, because the middle-block panel's sensitivity on this
    recipe is untested without one: preferably a long single-regime branch from an MAE drive beside a matched twin, or
    Phase 0's task switch run on this recipe ([P1.1.4](../P1.1/P1.1.4.md)). DINO-init DINO's middle panel gets the same:
    its Part E collapse drives saved only their end, so it needs per-block checkpoints or a long single-regime branch.
- **The label-free readers, scored.** The MAE and DINO middle panels against the referee's calls, out of sample. Without
    a referee-confirmed natural loss on this recipe, a panel's sensitivity stays untested and is carried as such.
- **Pre-registered hypotheses, loss side** ([P1.2.5](../P1.2/P1.2.5.md)): the walk costs kNN against IID (6 of 6 drives
    in that direction in P1.2.5, one-sided q = 0.054); scene kNN erodes on the regime windows; costs arrive as geometry,
    then trainability, then information.
- **Learning rate as confound and lever.** At lr 1e-4 the walk cost JE twice the canary loss IID did, but the
    walk-specific excess rests on 1 of 3 seeds ([P1.1.1](../P1.1/P1.1.1.md), [P1.1.3](../P1.1/P1.1.3.md)). A clean test
    sets the rate from the drive's start, never switching mid-drive. P1.3.3's two recipes per arm give the first read.
    The adverse-schedule test the project plan names for a false negative (no replay, long horizon, adverse schedule;
    [risks](../../../project-plan/risks.md)) runs here if the main drives show no forgetting.

## What P1.3 provides to later work

P1.3 itself depends on none of P1.4–P1.6. Its drives provide:

- checkpoints at a steady cadence, with per-block features: P1.6's walk-referenced JE reader is built on them;
- optimizer and RNG state: P1.4's collapse ablation branches from them;
- the full health vector, projector and backbone surfaces both;
- the VICReg variant, as P1.4's anti-collapse contrast;
- a stream set with a stream that can be held out, for P1.6's test on streams nobody ran before
    ([L1](#l1--a-set-of-camera-like-streams));
- the long-horizon recipes, for P1.5's dial (DINO's weights continued with SimSiam at every level, and whether DINO's
    own objective joins the dial once its fix is tested here);
- for Phase 2's coupling test, the arms, streams and regimes where degradation shows most clearly, and the forgetting
    reads its filters are judged against;
- for later scaling, the variation between streams against the variation within them
    ([L1](#l1--a-set-of-camera-like-streams));
- for Phase 2's selection-to-health question, batch diversity logged at every step of drives with no filter: the
    baseline a filter would steer.

## Beyond P1.3: the filter as a learning controller

A hypothesis for Phases 2 and 3, recorded here because P1.3's runs supply its first evidence. Phase 1 does not build it.

**The idea.** The project's filter decides which frames the backbone learns from: it controls the diet. The idea gives
it a wider remit, as a learning controller. It would also decide how hard the backbone learns from what it is fed: the
learning rate, and the strength of the protections (weight decay, layer-wise decay, the VICReg terms' weight). It would
set them live, from what the health monitor reads.

**Where it comes from.** P1.2.5 raised it as a hypothesis. There, the plastic recipes gained on a newly entered regime
and spent geometry and trainability to do it, while the gentle ones spent less and gained nothing detectable there. A
controller with both knobs could steer what adaptation spends, given the situation. The evidence is exploratory and
rests on two drives. After a correction for the many windows read, only the 9e-5 recipe's 10-shot gain on the new regime
survives ([P1.2.5, Handover](../P1.2/P1.2.5.md#handover--what-p13-inherits)). Concurrent student work on the project
proposes a concrete form: reinforcement learning (RL) that sets the learning rate in real time, comparing SAC and PPO.

**As a control problem.**

- *State:* the label-free health vector, loss and gradient statistics, and the stream's novelty, at each reading.
- *Action:* continuous values, such as a learning-rate multiplier and the protections' strengths.
- *Reward:* the gain on the regime the stream is in, minus the loss on the regimes left behind. In research it can be
    read on the referee, an oracle reward. In deployment it must be label-free. The project plan already separates the
    two for the Phase 3 controller (factor K: oracle against label-free).
- *Episode:* a drive.

**SAC against PPO.** PPO (proximal policy optimisation; Schulman et al. 2017) is on-policy: it learns only from episodes
run with its current policy. Its updates are stable, but it needs many episodes. SAC (soft actor-critic; Haarnoja et al.
2018\) is off-policy: it reuses every past transition from a replay buffer, suits continuous actions, and needs fewer
episodes. Here an episode is a drive lasting hours, so sample efficiency weighs heavily. That favours SAC, or learning
offline from logged drives. Either way, the controller is trained on some streams and tested on others.

**The baselines it must beat.** A fixed schedule, the constant rate after warmup that P1.3 runs. A hand rule, such as
lowering the rate when the monitor alarms. And cheap online methods, such as hypergradient descent (Baydin et al. 2018)
and population-based training (Jaderberg et al. 2017). The literature on learned learning-rate control is surveyed
before the design.

**A catch for the readers.** The bands move more with the learning rate than with the start
([P1.1.4](../P1.1/P1.1.4.md)). A controller that moves the rate therefore moves the bands its own monitor reads. So the
monitor must be calibrated across the rates the controller may choose, or read in a way that does not depend on them.

**What P1.3 supplies.**

- *The response:* P1.3.3's two recipes per arm, read per regime and per rung, show what a change of rate buys and what
    it spends (geometry, trainability, information).
- *The episodes:* the stream set gives training and test streams.
- *The state:* the health vector, logged at every reading.
- The reward's label-free form waits on P1.6's readers.

**Where it sits in the plan.** The plan's Phase 3 controller maps the health regime to the filter's coverage–novelty mix
α, its acceptance rate, and replay or rollback (N-E, N-G). The learning rate and the protections' strength are new
actions. The plan asks that every new idea map onto one of its novelty claims, N-A to N-G
([project plan](../../../project-plan/index.md)). This one extends N-E's controller, and that mapping is recorded in the
plan before Phase 2 designs it.

## Moved elsewhere, and out of scope

- *The coupling test, leg (c).* Swapping stock filters (none, reservoir, dedup, the loss gate) to see whether selection
    moves the degradation opens Phase 2. It needs leg (b)'s outcome first, and Phase 2 runs the stock filters as
    baselines for its own, so one set of runs serves both. Its carried checks (what the loss gate selects, dedup's
    layer, whether a geometry cost changes what a filter picks) are in the
    [Phase 1 handover](../index.md#handover-to-phase-2).

- *The selection filter's layer* belongs to the filter's design, in Phase 2. P1.3 supplies the evidence (Question 6),
    and Phase 2's coupling test the direct test.

- *A contrast-corrected informativeness score* is filter design, in Phase 2. The coupling test first checks what the
    stock loss gate selects.

- *The learning controller* belongs to Phases 2 and 3 ([above](#beyond-p13-the-filter-as-a-learning-controller)).

- *Collapse.* P1.4 reads it, partly off P1.3's runs, with the collapse knobs as branches from P1.3's saved JE drives and
    the VICReg variant as a contrast. P1.3 keeps DINO-init DINO's collapse watch and the canary's collapse check.

- *The JE label-free reader, specificity anchors and lead time* belong to P1.6.

- *Lightly pretrained starts and the init dial* belong to P1.5.

- *Whether the canary is good enough as the closed loop's live monitor* is Phase 3's question.

- *Datasets beyond BDD100K.* Phase 1 runs on BDD100K only. ZOD joins in a later phase, on its next release. It is shared
    by Zenseact, the project's primary partner, and a full copy of its current release sits on a share the project can
    read:

    - *single frames:* 100,000 labelled front-camera images (objects, lane markings, road condition; traffic signs and the
        ego road on most), each with rich condition metadata: time of day, weather, road type and condition, and country
        (14 of them). No video surrounds them;
    - *sequences:* 1,459 clips of about 20 s at 10 Hz, about 293,000 frames, with dense GPS and vehicle data. Only their
        keyframe is labelled, and they carry no time-of-day or weather metadata;
    - *drives:* 29 continuous drives of 1–5 minutes at 10 Hz, about 1.6 hours and 58,000 frames in all, with dense GPS and
        no annotations. Fifteen come from one car on one morning;
    - *the camera:* one front fisheye, 3848 × 2168, anonymised by blurring.

    It does not replace BDD100K here, for three reasons. Its video holds about 0.35M frames, against about 14M at 5 fps in
    BDD's train clips. The video carries no condition labels: time of day could be computed from GPS and the sun's
    elevation, weather could not. And its fisheye camera would add a camera shift to the condition shifts P1.3 reads.
    Where it could help later:

    - *a held-out stream from another camera and region,* to test whether a result travels beyond BDD's camera: L1's
        held-out stream, taken a step further;
    - *a second labelled referee pool,* from its single frames, with richer condition labels than BDD's and tasks BDD
        lacks (lane markings, road condition);
    - *its continuous drives,* for camera correlation longer than BDD's 40-s clips.

- *Federated learning.* Phase 1 is centralised. A stream's drive or vehicle key could later serve as a client key.

- *Dense tasks* (detection, full segmentation). They run into the 224 px limit and would change the recipe for every
    downstream study. Revisit only if Question 4 adopts a much higher resolution.

## Where each carried item lands

Every item earlier studies hand P1.3 has a home in this plan.

| Item | Source | Lands in |
| -- | -- | -- |
| Read every encoder at a layer chosen by one out-of-sample rule | P1.2 audit B1; P1.2.5 | Q6 |
| Evidence for the selection filter's layer; kNN at output and chosen layers | P1.2 audit B1; P1.2.2 | Q6; Phase 2's coupling test |
| Tens of label draws per fine-tune rung, draw-aware | P1.2 audit A3 | Q3 |
| Fine-tune the IID drives too | P1.2 audit C1 | The gate |
| Fidelity to the reference before the first read | P1.2 audit A5; P1.2.5 | P1.3.2 |
| The audit's fix flags on | P1.2 audit A3, A5 | P1.3.0 |
| DINO-init DINO without its drift, lr re-chosen | P1.2 audit A2 | P1.3.2 |
| Who decides where two tests disagree | P1.2 audit E2 | L3 |
| Continuing against adapting once | P1.2 audit D1; P1.2.5 F3 | P1.3.5 |
| A tighter off-domain filter; attribution under P1.3's recipe | P1.2 audit B9; P1.2.4; P1.2.5 | P1.3.5 |
| Resample the probes' fit subsample; grid edges | P1.2 audit A4 | Q1, Q3, L3 |
| Driving content or distance from ImageNet | P1.2.4 | P1.3.5 |
| What the loss gate selects | P1.2.4 | Phase 2's coupling test |
| The scale caveat | P1.2.4 | L1 |
| A selection set that resolves ~1 point | P1.2.5 | P1.3.2 |
| A camera-like stream; forgetting on more than one regime | P1.2.5 | L1 |
| DINO-objective healthy bands at P1.3's rate | P1.2.5 | P1.3.4 |
| Leads as pre-registered hypotheses | P1.2.5 | P1.3.4–P1.3.6 |
| A second controller knob | P1.2.5 | Beyond P1.3 |
| MAE's second pass | P1.2.2 | P1.3.2 |
| One definition of "adapting beats freezing" | P1.2.1 | The claims |
| The MAE ceiling test | P1.2.3 | P1.3.5 (conditional) |
| The gate: bands at 10 + 5 seeds, pools from the power read | P1.1.4 | The gate |
| Decisions 1–3: the targets | P1.1.4 | The power read |
| The label frozen, `trainability`, size floors | P1.1.4 | Q3 |
| Why the canary and the referee disagree | P1.1.4; P1.2.0 | Q5 |
| Who decides a branch is damaged | P1.1.4 | Q7 |
| MAE's middle panel out of sample, with a forgetting control | P1.1.3; P1.1.4; P1.1 audit B1, C1 | P1.3.4, P1.3.6 |
| DINO-init DINO's momentum schedule and middle panel | P1.1.4 | L2, P1.3.2, P1.3.6 |
| Longer horizons; sharper evaluation | P1.1.4, Open directions | L2, P1.3.3, P1.3.1 |
| Resume optimizer state; mask or match restarts | P1.1.3; P1.1.4 | L2 |
| A competence stop on linear and fine-tune, kNN as constraint | P1.1 audit C2 | Q4, P1.3.2 |
| Held-out streams for P1.6 | P1.6 design notes | L1 |
| Batch size: inherited at 32, never chosen | This design | Q8, P1.3.2, L1 |
| VICReg's terms as a protection | Project students' work | P1.3.2 |
| An RL controller for the learning rate (SAC against PPO) | Project students' work | Beyond P1.3 |

## Ruled out — not to repeat

- *Choosing on one seed.* Part A's one-seed grid ranked 3e-5 over 9e-5 by 0.002; on three seeds 9e-5 led by 0.022
    ([P1.2.5](../P1.2/P1.2.5.md)).
- *Choosing a recipe on the linear rung alone.* It spends kNN and fine-tuning unseen ([P1.2.5](../P1.2/P1.2.5.md)).
- *Small selection sets for layers.* 150 + 150 and 450 + 450 chose readout layers too noisily
    ([P1.2.2](../P1.2/P1.2.2.md), [P1.2.5](../P1.2/P1.2.5.md)).
- *Three label draws.* Too few in both directions ([P1.2.2](../P1.2/P1.2.2.md)).
- *An undersized MAE decoder.* The 64-d × 2 decoder damages the last blocks, and no learning-rate or warmup change
    rescues it ([P1.2.2](../P1.2/P1.2.2.md)).
- *A fine-tune rule "below every healthy seed at any checkpoint".* It fired by chance on most healthy drives
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *Label variants that count a fine-tune drop alone, or read linear only.* Each broke a bar or missed a
    referee-confirmed loss ([P1.1.4](../P1.1/P1.1.4.md)).
- *A Welch interval over five seeds with an outlier,* and *pooled canary–referee comparisons at unmatched time-of-day
    weights.* Both misread the lead case ([P1.1.4](../P1.1/P1.1.4.md); P1.1 audit, G2).
- *Canary power injected from step 0.* Seeds coincide at the start, which flatters power about twofold (P1.1 audit, G3).
- *Re-init of the top 4 blocks as a specificity control.* It failed the referee on every arm
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *IID-referenced label-free readers on JE.* The healthy walk leaves the IID bands as far as damage does
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *Readers that read the lever, not the information.* Procrustes, intrinsic dimension, cosine drift, uniformity, RankMe
    and loss track weight change, not information loss ([P1.1.2](../P1.1/P1.1.2.md)).
- *Output CKA drift read on past strata, or against a walk-calibrated null.* No better than pooled, or swallows the
    damage ([P1.1.3](../P1.1/P1.1.3.md)).
- *Wells stopped on the SSL loss plateau, or a competence stop on kNN alone* ([P1.1.0](../P1.1/P1.1.0.md)).
- *The canary as collapse arbiter.* A 3-class canary barely sees a large projector collapse
    ([P1.1.1](../P1.1/P1.1.1.md)).
- *MAE reconstruction error as a novelty yardstick.* It tracks image contrast ([P1.2.4](../P1.2/P1.2.4.md)).
- *From-scratch starts.* Their frozen floor is a random network that any training beats, and the tiny from-scratch ViT
    could not learn the canary ([P1.1.0](../P1.1/P1.1.0.md), [P1.2.0](../P1.2/P1.2.0.md)).

## Decisions this design needs

Each carries a recommendation. Only the work that depends on a decision waits for it.

1. *The compute budget, and the campaign's scope.* Settled last, once P1.3.0's cost model gives running times. A tenfold
    horizon makes a drive about 3.5 card-hours at 224 px, before video decoding. The ladder at a dense cadence with
    tens of label draws may cost more than the drives. The guiding rule: strong, definite results first. A coarse pilot
    that chooses badly costs more than a campaign at full resolution, so P1.3.3's drives run at full resolution and are
    reused.
1. *How many streams, and which share a pool.* Settled with the budget. Recommended: three or four streams, most of them
    different orders of one shared pool, so that their IID controls are shared.
1. *The gain test, per stream.* Agreed in spirit: labels from before a change only, the same for the frozen and the
    adapted encoder. Open: the exact rule on each stream, and the extra labelled frames the weather and place paths
    need ([Question 2](#the-gain-test-labels-from-before-the-change)). Recommended: the change of light carries the
    claim on every stream that has one; weather and place are read beside it until they have the frames.

## Artifacts

None yet. Each substudy lists its own.
