# P1.3 design notes — stability and plasticity on longer, more realistic streams

**What this page is.** The scoping document for the whole of P1.3 (see the [Phase 1 overview](../index.md)). It states
what P1.3 asks, why its setup must change before it reads anything, the levers that change it, and the plan: which
substudy settles which lever, and which answers which question. When a substudy starts, it opens its own detail doc, and
the items listed for it here move there. This page keeps the plan and the reasons for it, and what earlier work already
knows about each substudy's question. To work on one substudy, read its section and the levers it names; the rest is
context.

The plan in one line: [P1.3.0](#p130--the-testbed) builds the testbed and sets the standard,
[P1.3.1](#p131--the-measurement-setup) settles how P1.3 measures, [P1.3.2](#p132--recipes) settles how each arm learns,
[P1.3.3](#p133--the-horizon) finds how long a drive must run,
[P1.3.4](#p134--the-gate-the-healthy-null-and-the-power-read) calibrates and pre-registers, and P1.3.5 and P1.3.6 do the
science on one set of drives: [plasticity](#p135--adaptation-over-the-long-horizon) and
[forgetting](#p136--forgetting-and-the-cost-of-correlation).

Phase 1 runs on BDD100K throughout. A larger dataset, such as ZOD, belongs to a later phase.

## What P1.3 asks

P1.3 is Phase 1's primary mode study: the stability–plasticity trade-off of a backbone that keeps learning from a
stream. The loop exists to protect what adaptation adds, so P1.3 reads both sides of the trade-off.

- *Stability, read as forgetting.* Does continued learning on a correlated stream lose information the backbone had, on
    the regimes the stream has left? This is read on three arms. DINO-init SimSiam and MAE-init JE (*the JE arms* on
    this page) have encoders that keep moving to the end of a pass, so a loss can show. DINO-init DINO is the
    best-supported lead on a strong start: it reads above its own frozen start on both gate tasks, without a gate
    ([P1.2.5](../P1.2/P1.2.5.md#the-gates-a)). The catch: its encoder goes still late in a pass, and there it can
    neither forget nor adapt
    ([P1.1.4](../P1.1/P1.1.4.md#4-dino-init-dinos-tight-numbers-come-from-its-encoder-going-still-not-from-a-sharper-referee)).
    How long it keeps moving is set by the teacher's momentum schedule, which [P1.3.2](#p132--recipes) chooses.
- *Plasticity.* Does the backbone keep adapting over a long horizon? Does it gain on the regime the stream is in, most
    of all on regimes far from its pretraining? Does its speed of adapting decay? This is read on MAE, which came close
    to its frozen start over one pass and did not beat it ([P1.2.2](../P1.2/P1.2.2.md)), and on the other arms beside
    it.

Both of the exit gate's legs are read here ([Phase 1 overview](../index.md#exit-gate)). Leg (a), adaptation beats the
frozen floor, passed on P1.2's setup on the MAE start only: MAE-init JE with the protections gains about a point over
its own frozen start, on traffic light. For a strong start it is open. By the table P1.2.5 fixed before its data, the
claim is *Weak for strong starts*, with two leads on DINO's weights ([P1.2.5](../P1.2/P1.2.5.md)). A result binds its
setup, so P1.3 re-establishes leg (a) on its own, and tests both leads there on fresh seeds. Leg (b), the correlated
stream induces measurable degradation, is read on the same runs. One more question decides what the loop is for: does
continuing to learn beat adapting once ([P1.2 audit](../P1.2/audit.md), D1)? Whether swapping a stock selection filter
moves the degradation, leg (c), is Phase 2's opening test. P1.3's drives give it its starting point
([Phase 1 handover](../index.md#handover-to-phase-2)).

**The arms.** Four equal arms: DINO-init DINO (P1.2's best-supported lead on a strong start), DINO-init SimSiam,
MAE-init JE (the one arm that passed a gate in P1.2, and the vehicle its rule names), and MAE on its repaired recipe.
P1.3 leans on none of them in advance. DINO-init DINO never had a generic-photo control, and gets one before any claim
about driving data. The arms are chosen between only after the long-horizon evidence, by a rule fixed in advance
([the claims](#the-claims-and-their-bars)). They share two frozen starts, the released DINO and MAE checkpoints. So a
pilot on frozen weights reads two starts, not four arms. A per-arm read needs drive checkpoints.

## Why the setup changes first

**Every effect so far sits at the edge of resolution.** After one pass, adapting reads one to two points above a model's
own frozen start at best, and on the linear probe no arm beats the best frozen encoder at its best layer
([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)). Forgetting itself is real: after a task switch
without replay, MAE loses about 7 points on the old task. The loss is there on all five seeds and at any regularization
of the probe, and its middle blocks show it ([P1.1.3](../P1.1/P1.1.3.md)). What is not established is forgetting caused
by the driving stream, on P1.2's drives. On the linear rung, no arm's walk clearly loses on a regime the stream has
left, against its shuffled control
([P1.1.4](../P1.1/P1.1.4.md#1b-mae-init-jes-walks-the-canary-dips-on-the-regime-ahead-the-referee-does-not-confirm-it)).
The closest look is at MAE-init JE's daytime scenes, once daytime is behind it. The walk reads level there: +0.3 points
(−0.5, +1.1) at step 1,269 and +0.7 (−0.1, +1.4) at the end ([P1.3.1](P1.3.1.md#result-the-natural-loss)). The referee
resolves past-regime losses of one to two points on its best rung. So gains and resolution are the same size, and a loss
smaller than that would pass unseen. If the referee can only resolve losses as large as the gains, a "no degradation"
result is uninformative.

**One pass is too short for what P1.3 is about.** Three findings from P1.2.5 say so.

- DINO-init DINO's gains build through most of the pass, on both gate tasks
    ([P1.2.5](../P1.2/P1.2.5.md#the-curve-b-time-to-payoff)). SimSiam's scene gain on DINO's weights peaks early and
    shrinks. On MAE's weights, its traffic-light gain comes only in the second half. One pass cannot say where any of
    them ends.
- Costs follow the recipe, not a fixed order. Without the fine-tuning protections, both SimSiam arms lose scene
    information a linear probe can read within one pass, and scene's kNN and fine-tunes fall with it. With them, the
    linear read holds ([P1.2.5](../P1.2/P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). So
    the protections stay on every arm, and a loss of information is not reserved for a longer horizon.
- The gain does not carry forward on the gate tasks. Before the stream reaches night, the linear gain is clear on
    daytime frames, on the SimSiam arms at dawn/dusk too, and on no arm's night frames
    ([P1.2.5](../P1.2/P1.2.5.md#insights)).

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

- *Small slices.* Dawn/dusk holds 412 scene and 242 traffic-light val frames. On the two SimSiam arms that resolves
    past-regime losses of about 2 points on the linear rung and 3 on the 100-shot fine-tune. Weather slices hold 150–250
    frames.
- *Little information per image.* The score is right/wrong, on two- and three-class tasks.
- *Few label draws.* Three draws per fine-tune rung were too few in both directions (P1.2 audit, A3).
- *One pool of fit frames.* The frozen probes fit on one fixed pool of labelled frames, which the interval never
    resamples (P1.2 audit, A4).
- *Unsampled conditions.* Every seed of an arm starts from one settled-head well. Re-run on new wells and a slightly
    shorter stream, the same recipe moved MAE-init JE's scene kNN gain at the end of the drive from +3.0 to +0.1, and
    its scene linear read from −0.1 to −0.8 ([P1.2.4](../P1.2/P1.2.4.md), [P1.2.5](../P1.2/P1.2.5.md)).
- *Run-to-run variation.* Two runs of one seed and config on the HPU differ by up to ~2 kNN points
    ([P1.1.1](../P1.1/P1.1.1.md), [P1.2.4](../P1.2/P1.2.4.md)). It is part of the spread between seeds, not an extra on
    top of it ([P1.3.0](P1.3.0.md#what-changes-when-a-drive-is-repeated)).
- *Few seeds.* Five seeds underestimated a random-walk-like spread ([P1.1.1](../P1.1/P1.1.1.md)). At three seeds the
    bootstrap under-covers (P1.2 audit, E2).
- *Wide families.* Two of P1.2.5's families held 148 and 288 reads, and by construction no read in them could pass
    ([P1.2.5](../P1.2/P1.2.5.md); [L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard) explains why). The test
    also takes the maximum over checkpoints.

**Scale binds the instrument too.** BDD val holds about 10k frames, about 5k of them query frames on the three scenes.
Breadth's 1-point target needs up to 4.4 times that pool on three of its four tasks at ten seeds, and at least 15 times
on bus. Every train-side reservation comes out of a ~54k-frame pass ([P1.1.4](../P1.1/P1.1.4.md), Part 4). P1.2.4 named
the scale caveat: one pass over ~56k frames at 224 px may be too little new data, or too small a shift, for
stream-specific value to show ([P1.2.4](../P1.2/P1.2.4.md)). Within BDD, its driving videos lift that ceiling. They hold
far more frames than its keyframes, and reserving a clip for labels costs the stream little
([L1](#l1--a-set-of-camera-like-streams)).

**The sizes above were measured on a retired software image.** Every run through P1.2 used the Ubuntu 22.04 Gaudi image
(PyTorch 2.10). P1.3 runs on its successor (Ubuntu 24.04, PyTorch 2.13), which gives different numbers at the same seed
and settings ([Developing](../../../developing.md#which-image-backs-which-results)). The sizes above are a guide to
scale, not baselines. Any earlier number P1.3 subtracts from, or compares against, is re-run on the current image first.

**A fair chance for adaptation.** The setup should let adaptation show what it is worth, if it is worth anything. A
deployed camera sees a world that changes: slowly, as the day passes, and at times abruptly, when it is clear one day
and snowy the next, or a parked car starts up in another light. It does not jump between unrelated datasets. So P1.3's
streams move between the conditions a deployed camera meets, in long blocks on some and with sharp jumps on others. Its
drives run until the gain levels off, and gains are read where they should be largest: on the regime the stream is in,
and on regimes far from pretraining. The outcome can go either way. A setup that gives adaptation its best fair chance
makes a null as informative as a gain.

**The principle.** P1.3 is a transition. It steps up the realism and the scale of the setup in one move, and designs
every read for a clear signal before it reads. That means:

- a small set of streams that change in light, in weather or in both, correlated frame to frame the way a camera's view
    is;
- a horizon long enough for gains to level off and for costs to reach the information stage, found by its own substudy;
- a referee whose resolution is bought before the main runs;
- multi-seed designs on every stream, with counts set by the power read;
- every encoder read at its best readout, a layer or the class token, chosen by one out-of-sample rule;
- claims written down before the data, as a few primary contrasts.

Calibrations bind their setup. So each lever is settled before the reads that depend on it, and no number calibrated on
P1.1's or P1.2's setup is inherited.

## The setup levers

Three levers cut across the substudies. Each names the substudy that builds or settles it. The rules in force are stated
once, in [P1.3.0's standard](P1.3.0.md#the-standard). This section holds the reasons behind them, and what is still to
be chosen.

### L1 — A set of camera-like streams

*Built in P1.3.0. The set is confirmed in P1.3.3.*

**The source: BDD100K's driving videos.** P1.2's walk ordered keyframes, one per video. P1.3 samples frames from the
videos themselves, at 5 frames per second. That gives the camera's own correlation, frame to frame. The rate is fixed at
the highest one extracted: a lower rate is a matter of skipping frames later (2.5, 1.67 or 1 per second), while a higher
one needs a new extraction. Lower rates also shorten the longest stream the clips can fill
([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). At 5 frames per second a batch of 32 from one clip spans about
6 seconds of near-identical frames, so the batch rule (below) carries the choice of how varied a batch is. Sampling the
videos also multiplies the frames available by tens, so a long horizon needs no repeated frame. It does not multiply the
scenes: a clip gives about 185 frames that look alike, so 512,000 frames come from fewer than 3,000 clips, where P1.2's
one pass showed about 54,000 ([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). Labels exist on keyframes only, so
the referee and every labelled reservation stay on keyframes. Each video is a short clip, about 40 seconds, so a stream
concatenates many clips from many cars. The videos' size, format, metadata and access terms are checked in P1.3.0. If
the videos are slow to obtain, the fallback is keyframes ordered by each video's metadata (place and time); later it can
serve as a weaker dose of correlation.

**Gradual and abrupt change.** P1.2's walk moved between regimes in blocks, ordered by attribute, and left each regime
once. A deployed camera meets two kinds of change. The light drifts through the day. But it can be clear one day and
snowy the next, and a car that was parked starts up in another light or another season. On a gradual stream the clips
would follow a slow path, neighbouring clips would look alike, and adaptation would get the least help from novelty, so
a gain there would be worth more. On an abrupt stream the shifts are large, so gains and losses should be larger too,
against a referee that resolves one to two points. It is also where forgetting, and with it the value of monitoring,
should show first.

BDD's clips give the abrupt kind. They are short, and come from many cars and dates. The fleet day comes closest to the
gradual kind, and it is still made of blocks: day, dusk and night. By day and at night, neighbouring clips differ in
brightness about as much as any two clips of the block, and between day and dusk the sun jumps back up. Only inside dusk
does the light follow a path ([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). So the set shows what blocks of
different sizes and orders do, not what a slow drift does. No stream in P1.3 drifts slowly. A stark change of light is
the better place to look for forgetting first, and the steps from day to dusk to night provide it. The streams are fixed
before any result is read, and every one of them is reported. So a gain cannot come from picking the stream that shows
it. Clock time and place come from the videos' GPS. Regimes are ranges along the path, or crossings of labels, so a
regime the stream has left is well defined.

**A set of streams, not one.** P1.3 runs a small set of streams that differ in meaning: in the regimes they cover, in
the order they visit them, or both. The usual seeds run inside each stream. The order of regimes is fixed within a
stream and varies between streams, never by seed: an order that changed with the seed could not be told from seed noise.
The set ([configs](https://github.com/aidotse/cafl4ds/tree/main/cafl4ds/configs/stream/path)), its dwells still
placeholders that P1.3.3 settles:

- *a fleet day* (blocks of light): NYC, from day through dusk to night. The time-of-day label sets the regimes, as it
    does val's slices, with the sun's height logged on every frame. The sun's position orders the clips, not the clock:
    they come from 59 dates between February and October, and it predicts their light better
    ([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). Its second version (`fleet_day_10deg`, with its reverse and
    its uneven stays) hands the day over to dusk at a sun of 10°, so that the light does not jump back to midday after
    the day. P1.3.3's drives take that one;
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
    shuffling removes the order. So the IID drives, which are also the gate's calibration drives, are paid once. That
    holds over whole cycles only, so the lengths are whole cycles ([P1.3.3](#p133--the-horizon)). Streams with different
    content need their own.
- How many streams, and which share a pool, is fixed with the compute budget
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
    clips ([P1.3.1](P1.3.1.md#what-a-labelled-clip-costs-the-stream)). This is still the most direct route to breadth's
    pools and to the larger selection set, but its size is traded against the frame rate and the rare regimes.
- *Two IID controls, pre-registered.* With frame-level correlation, "shuffled" has two meanings. A global frame shuffle
    removes all order. A shuffle of whole clips keeps each clip's frames in order and removes only the path. Both
    shuffle within a cycle, not over the whole stream, so that over whole cycles the opening of a long control is itself
    a shorter control ([L2](#l2--a-horizon-long-enough-to-differentiate)). Every cycle holds every regime, so little
    order is left. The first reads the cost of all correlation, the second the cost of the path alone. Each delivers
    exactly the walk's frames and batch sizes, as [P1.1.0](../P1.1/P1.1.0.md)'s control does, re-verified on the new
    loader.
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
per drive on one Gaudi2 card at 224 px ([P1.2.1](../P1.2/P1.2.1.md), [P1.2.5](../P1.2/P1.2.5.md)). Within it, DINO-init
DINO's gains build and level off late. SimSiam's scene gain on DINO's weights passes its peak, sooner at the higher rate
([P1.2.5](../P1.2/P1.2.5.md#the-curve-b-time-to-payoff)). Neither says what a longer stream would do.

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
steps at batch 32. That is ten times the frames, not ten times the scenes: at 5 frames per second they come from fewer
than 3,000 clips. That a longer drive leaves more room to gain is therefore an assumption, and P1.3.3 tests it.

**Every prefix is a shorter drive.** If no schedule depends on the drive's length, the first T steps of a long drive are
exactly a drive of length T on the same stream. So one set of long drives answers "how long" at every length, without a
grid of lengths. It also needs a stream paced by its dwells, not by its total length: a stream lengthens by adding
cycles of fresh clips, so over whole cycles a prefix holds every regime in its full share
([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). The shuffled controls need whole cycles too: they are shuffled
within a cycle, so between two whole cycles a control's opening holds other frames than a shorter control. And it needs
every schedule to be open-ended.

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
momentum included. A restarted optimizer jolts MAE's drift for 1–2 readings, though on two of six twins the alarm still
fires at the third or fourth. It also gave restart-only twins a `geometry` label ([P1.1.3](../P1.1/P1.1.3.md),
[P1.1.4](../P1.1/P1.1.4.md)). Branches also continue the schedules from saved state. That covers P1.4's collapse knobs,
the positive controls and the adapt-once copies.

**Checkpoints.** Saved at a steady cadence; P1.2.1's five saves per drive were too coarse. Each holds per-block features
for P1.6, and optimizer and RNG state for P1.4. Saved checkpoints can be denser than read ones. Storage is planned in
P1.3.0. A ViT-B's weights take about 0.35 GB in 32-bit floats, and AdamW's two moment buffers triple that.

### L3 — Seeds, streams, pairing and statistics, as a standard

*Applied from P1.3.2 on. The counts are fixed by P1.3.4's power read.*

- *Three levels.* Stream, then seed, then checkpoint. The streams are fixed ([L1](#l1--a-set-of-camera-like-streams)).
    Within each stream, the seed varies which clips are drawn, the augmentations, MAE's masks and the settled heads. The
    masks need `monitor.keep_device_rng=true` ([P1.3.0](P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)).

- *Seed floors.* No choice and no claim rests on one seed. That includes a task's ceiling: it averages at least 5 seeds
    before a task is chosen by its room ([Question 2](#question-2--which-tasks-the-referee-reads-per-arm)). Every claim
    rests on at least 5 seeds per stream, IID drives and controls included. P1.3.3's discovery drives run at least 3 per
    stream and recipe. Band calibration uses 10 calibration seeds and 5 fresh ones, per arm ([the gate](#the-gate)). A
    claim on a weather regime needs 10 seeds (P1.1.4, Decision 2). Selection grids run 5 seeds per cell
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

- *Which readouts are compared.* As P1.2.5 settled it
    ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)), the primary read is symmetric: every encoder,
    frozen and adapted, at its best readout, chosen by the same out-of-sample rule. The candidates are its layers and
    its class token. Each linear probe is read at a
    [regularization of its encoder's own](P1.3.0.md#the-probes-regularization). The standard comparison, both at their
    outputs, is reported beside it, with the conservative bound (the floor at its in-sample best readout)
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
    MDD. P1.3.4's power read gives the values the claims use. P1.2's clear linear gains, 0.8 to 1.7 points after one
    pass, exclude zero and would not clear this bar.

- *Walk against IID is not paired by seed.* A walk and an IID drive with the same seed share their random draws, but
    that does not make them alike by the end. On P1.2.5's drives they disagree on as many frames as drives with
    different seeds, and pairing them does not tighten the contrast
    ([P1.3.0](P1.3.0.md#what-changes-when-a-drive-is-repeated)). Pairing by seed gained nothing across recipes either
    ([P1.2.5](../P1.2/P1.2.5.md)). So the test treats the two orders' seeds as independent, and a tighter walk − IID
    contrast is bought with more seeds. P1.2's numbers were run unpaired too, so they stand. The check is repeated on
    P1.3.3's drives, where the seed also draws the stream's frames.

- *A few pre-registered primary contrasts.* A *family* is the set of tests whose combined false-alarm rate a correction
    controls. The larger the family, the stricter the bar each test must clear. Two of P1.2.5's families held 148 and
    288 reads, with p-values from a bootstrap of 4,000 resamples. At that size Holm's strictest step asks for a p below
    about 0.0003, and such a bootstrap cannot give one below about 0.0005. So by construction no read in them could pass
    ([P1.2.5](../P1.2/P1.2.5.md#how-many-of-the-exploratory-leads-survive-a-correction)). P1.3 instead names a few
    primary contrasts per question before the data, as a clinical trial names its primary endpoints. Each question is
    its own small family, corrected within. Every other read is reported with its interval, as description, not as a
    claim. A bootstrap reported beside a corrected test draws enough resamples to reach that level.

- *The deciding test: the count-once test.* It asks whether an effect is larger than chance alone would produce with
    only a few drives. It measures three sources of chance separately: which frames we score on, drives getting
    different borderline frames right, and a whole drive being better or worse. It adds each one once to get a margin of
    error, and widens the margin because a few drives show their own spread poorly.

    The bootstrap, which decided in P1.2, counts some of these sources more than once and others less. So it can be too
    cautious or too eager. [P1.3.0](P1.3.0.md#the-count-once-test) sets the two side by side.

    The bootstrap's interval is reported beside it. The choice matters little on a gain, P1.2's main read, and more on
    walk − IID. P1.2's verdicts keep the bootstrap.

- *Seeds or images, per rung.* The 10-shot rung is dominated by seed noise, up to 5× its image part, so more seeds help
    it. Breadth on the linear rung holds more image noise than seed noise, 1.1–8.6× as much, so a larger pool helps it
    ([P1.1.4](../P1.1/P1.1.4.md), Part 4). Seeds, label draws and pools are allocated per rung.

- *Discovery, then confirmation.* P1.3.3's drives choose the horizon and the recipes, so they cannot also confirm claims
    about what they chose. Claims are confirmed on fresh seeds, as P1.1.4's gate confirms its bands on fresh seeds. The
    discovery drives are not wasted. Their spreads size the power read, their IID drives can serve as calibration seeds
    if nothing changes after them, and their reads stand as exploratory results.

## The audits

Each step of P1.3 fixes something the next one builds on. So P1.3 is audited in steps, each before later work depends on
it. Every step asks whether the next one can safely build on the result. A point about a later substudy's arms or
recipes stands with that substudy, and closes with its audit.

| Audit | Before | Its main question |
| -- | -- | -- |
| [P1.3.0](P1.3.0-audit.md) | P1.3.1 closes on it | Can the setup and the standard be trusted? |
| P1.3.1 | the evaluation is frozen | Is the way encoders are read sound? |
| P1.3.2 and P1.3.3, together | P1.3.4 calibrates on their recipes and horizon | Are both well chosen, and do they last? |
| P1.3.4 | the confirmation drives start | Are the claims, the bars and the power sound? After the data it is too late to change them |
| P1.3.5 and P1.3.6, together | P1.3's conclusions are used elsewhere | Are the conclusions earned? They share their drives |
| All of P1.3, short | P1.3 closes | Do the parts agree with each other, and do the summaries say what they support? |

## P1.3.0 — The testbed

`[engineering]` *Needs nothing. Hands everything on.*

The engineering every later substudy runs on, and [the standard](P1.3.0.md#the-standard) they all work by: what a stream
is, what a long drive is, how an encoder is read, and how a difference is judged. It runs no science. What its drives
showed about a single arm or recipe is kept below, under the substudy that picks it up. Its detail doc is
[P1.3.0](P1.3.0.md). In outline:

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

*Exit, for both: the evaluation rehearsed once.* The reading rules settled so far (a regularization per encoder, 25
probe fits, ten label draws of its own per seed, the count-once test) are built and run together on saved encoders. The
rehearsal finds damage of known size, stays quiet on identical encoders, and gives the same answer when repeated. It
also checks ten label draws of its own per seed against 40 shared ones.

## P1.3.1 — The measurement setup

`[analysis + new runs]` *Needs P1.3.0's reader upgrades and resolution baseline, not its stream. Closes before P1.3.2
chooses a recipe.*

Its aim is to raise the referee's resolution: the smallest loss it can tell from noise, one to two points on its best
rung today ([P1.1.4](../P1.1/P1.1.4.md), Part 4). It runs no main drives. Its work is pilots on frozen weights and on
saved checkpoints, plus the smallest new runs a question needs. Questions 1–4 and 6 are levers on the referee, Question
5 sharpens the live alarm beside it, and Question 8 sets the batch the drives and the reader train at. Outside Question
4, "resolution" means the referee's resolution. Inside Question 4, it means the input resolution, the image size.

Pilots that compare instruments on the same checkpoints can use P1.1.4's and P1.2.5's saved checkpoints, since only the
difference between instruments is read. Questions 4 and 8 run first, or alongside Question 1. The others are read at the
chosen input resolution and batch, and P1.3.2's drives need both. The two are chosen together, since they share one
memory budget.

What it starts from is on [its own page](P1.3.1.md#what-we-already-know). That includes three things from P1.3.0: how
much MAE's shared masks narrowed the spread between its earlier seeds, the canary's tasks and layers, and the labelled
clips to set aside.

**The referee today** is [P1.2.0](../P1.2/P1.2.0.md)'s readout ladder, read on held-out BDD val at every checkpoint,
sliced by regime (time of day × weather).

|  | Today |
| -- | -- |
| Rungs | kNN (k = 20) and a linear probe on frozen features, at a [regularization of each encoder's own](P1.3.0.md#the-probes-regularization), 25 fits averaged; 10- and 100-shot fine-tunes (encoder + linear head on the pooled embedding, 150 steps, 3 label draws, lr chosen per frozen start on {1e-5, 3e-5, 1e-4}) |
| Tasks, all rungs | `scene` (city street / highway / residential) and cell-balanced `traffic light` presence (the gate tasks) |
| Tasks, frozen rungs only | P1.2.5's breadth panel: `weather` (clear / rainy / snowy), large vehicle, `bus`, `pedestrian` presence; P1.2.5 Part F's 15 exploratory object-size tasks |
| Scoring | balanced accuracy; per-image correctness saved, no probabilities |
| Input | 224 × 224, BDD's 1280 × 720 frames squashed |
| Resolution | past-regime losses on the two SimSiam arms, 5 seeds, current pool: linear 1.0–1.4 points on the daytime slice and 1.6–1.9 on dawn/dusk; 100-shot fine-tune 1.2–1.9 and 2.6–3.7. Breadth at 1 point needs up to 4.4× the pool at 10 seeds, bus apart (P1.1.4, Part 4) |

Two facts about its noise shape the options below. The image component shrinks with the pool and with a better score per
image. The seed component is real variation between drives, and only more seeds lower it: pairing drives by seed does
not ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)).

**The baseline every option is judged against** comes from P1.3.0: what today's referee and canary can detect, per rung,
task and slice ([P1.3.0](P1.3.0.md#what-todays-instruments-can-detect)). An option is judged by how far it moves that
table, and no difference smaller than its entry is read as an effect. At five seeds the two main contrasts have
different limits. A gain against the floor is limited mostly by the reader's own luck, one probe fit and three label
draws, so more fits and draws sharpen it, then more labelled frames, and more seeds barely do. Walk against IID is read
on shared frames. There more fits help most on the linear rung, and label draws and seeds alike on the 100-shot rung
([P1.3.0](P1.3.0.md#what-limits-a-gain-and-what-sharpens-it)).

### Question 1 — score each image continuously

**Why.** A right/wrong score on a binary or 3-class task carries little information per image, so much of the referee's
image noise comes from the score itself. A continuous score, such as the probe's log-loss or the Brier score, also
counts how confident the model was. It typically resolves a smaller difference from the same images. This is the
cheapest lever on the squeeze, and it reuses every existing task.

**What we know.** The reader (`scripts/read_adaptation.py`) saves only per-image correctness. Frozen rungs can be
re-read from saved checkpoints with probabilities. Fine-tune rungs must be re-run to get them. A frozen probe also fits
on one subsample of the labelled frames, which no interval resamples (P1.2 audit, A4). Repeating the fit is a second
lever on the same rungs.

**How it is decided.** Re-read the frozen rungs on P1.2.5's and P1.1.4's saved checkpoints, with probabilities and with
the probe fit resampled. No drive is needed. A continuous score has another unit than accuracy, so the two detectable
effects cannot be compared directly. The yardstick is P1.1.4's injected damage: the better score is the one that detects
the smaller dose, against the noise of healthy drives. The dose also restates the 2-point target on a score that has no
points. The rule, fixed before the data, is in [P1.3.1](P1.3.1.md#question-1--score-each-image-continuously). Whether
the fine-tune rungs follow is decided on the frozen rungs' result.

**Settled** ([P1.3.1](P1.3.1.md#what-was-decided)). *Accuracy decides on both frozen rungs.* With each encoder's probe
at a regularization of its own, no continuous score clearly detects a smaller dose. The Brier score is reported beside
it on the linear rung, for a lead on scene. *The second lever works.* Every frozen read averages 25 probe fits, which
lowers what the linear rung detects by 13–44%. The fine-tune rungs do not follow. The one natural case, MAE-init JE's
daytime scenes, shows no loss to check the scores on.

### Question 2 — which tasks the referee reads, per arm

**Why.** The referee can only see a loss in information some task depends on. Today it reads mostly whole-image
classification: two gate tasks on every rung, four panel tasks on the frozen rungs. A loss confined to information none
of them needs passes unseen. And a task that is easy for a backbone may hide a loss behind redundant information.

**What we know.**

- *Difficulty depends on the backbone as well as the task.* P1.2.5's screen measured headroom on frozen DINO only. A
    spatial task, per-patch drivable area, was dropped because frozen DINO already reads it nearly at ceiling. That says
    little about other tasks or other backbones: on the same screen, frozen DINO leaves 6–7 points on bus and the large
    vehicle, and 1 on scene. Prior art points the same way: DINO's features segment coarse regions well (Caron et al.
    2021), and no self-supervised model's frozen features lead across task types (Ericsson et al. 2021). Both references
    are to be checked before they are cited as support.
- *Our own headroom numbers depend on our protocol.* P1.2's ceilings were never tuned (one learning rate, one seed, no
    early stopping), so they are rough: tuning can raise a ceiling, and chance can move it either way. Scene's was too
    low. P1.2.0's ceiling, read at its final step, sits below a linear probe on the frozen encoder. P1.1.0's, read at
    the epoch a selection set picks, would leave two to four points
    ([P1.2.0](../P1.2/P1.2.0.md#the-readout-task-cell-balanced-traffic-light-presence)). Against a tuned ceiling and
    frozen DINO's best readout, on the all-conditions test, only traffic light and the large vehicle have enough room.
    Bus stays under its bar with either ceiling, the tuned one (59.6) or the untuned one, which trained on more labels
    (63.8) ([P1.3.1](P1.3.1.md#question-2--which-tasks-have-room)). So P1.2's numbers are a guide, not a ranking to
    inherit.
- *At 224 px small objects are below one patch.* The median traffic light is 2.4 px wide, so "traffic light presence"
    reads intersection context. Size-thresholded tasks (P1.2.5's large vehicle) avoid this. Full-frame presence tasks
    without cell balancing restate the scene (overlap 0.65–0.71, [P1.2.0](../P1.2/P1.2.0.md)).
- *Bus-sized tasks are underpowered.* Bus had 1,314 query frames (±2.1–2.9 points) against 3,000–4,100 for the others
    (±0.6–1.3). Within BDD it cannot reach 1 point, so it is read at 2 points or descriptively.

**The criterion: sensitivity, not only headroom.** P1.2's screens chose tasks by headroom, the room to show a *gain*.
P1.3 reads *losses*. A task can have room to fall and still be insensitive. So each candidate is also scored by how far
it falls on losses of known size, divided by its noise: its resolution per task. Two sources are at hand:

- injected damage, weight noise at graded doses. P1.1.4's branches on each arm are saved. Cheaper still: noise applied
    directly to each frozen start, read with no drive at all;
- the long drive's collapse, the largest natural loss on hand. DINO-init SimSiam loses 3 to 20 points on scene there,
    depending on the rung, and up to 6 on traffic light ([the long drive](#what-we-already-know-p132)). It is one drive
    per order, on one arm. And it is a collapse, not the forgetting of a regime left behind.

A past-regime loss to test the tasks on does not exist: none is established on one-pass drives. *Open:* whether the
collapse joins the injected damage as a yardstick, or the tasks are chosen on injected damage alone until P1.3's own
drives show a loss.

Injected noise is a screen, not a certificate ([P1.1.4](../P1.1/P1.1.4.md)). A task that misses a large injected loss is
ruled out. A task that sees it is not thereby proven sensitive to natural loss, which builds slowly, sits on past
regimes and moves the representation about 10× less per point than surgical damage ([P1.1.3](../P1.1/P1.1.3.md)).

**Candidates.** The existing gate, panel and Part F tasks; multi-label object presence over all ten BDD categories,
size-thresholded, in one head; and the spatial drivable read, re-screened on every arm, not only DINO. Cover different
kinds of information (global: weather; mid-level: scene; objects; spatial), so that a loss specific to one kind cannot
pass every task.

**How it is decided.** Per arm, a candidate is scored on three things:

- headroom (for the gain side), against a tuned ceiling: a learning-rate sweep, early stopping on a selection set, and
    at least 5 seeds ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). The ceilings read so far have one.
    Weather (3.4 points) and, with equal labels, large vehicle (3.9) sit close enough to the bar of 4 for more seeds to
    change the choice. The reader cannot run several seeds on the same test frames yet
    ([P1.3.0's audit](P1.3.0-audit.md#points-on-the-standard), D11);
- sensitivity over noise on the losses above (for the loss side);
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

**Which changes make old labels fail.** A change can carry the test only if old labels fail there on frozen DINO. A
screen of the changes our streams make, with no drive involved:

| Change | Where it occurs | What frozen DINO loses with old labels |
| -- | -- | -- |
| day to night | fleet day, uneven day, weather paths | 6–8 points, on all four tasks tried |
| night to day | reversed day | 4–13 points, on all four |
| clear to rain or snow, same light | weather paths | not clear: up to 6 points, margins of 4–7 |
| clear day to snowy night | weather paths, where both change at once | 9–11 points on three tasks, margins of 5–8 |

**The rule per stream: its own first change of light.** The labels come from the stream's first stay. The claim is read
on the light that follows, with the encoder as it stands at the end of the drive. A read just before the change stands
beside it. It tells an encoder that tracked the change from one that was more robust all along. Every other change is
described, with no claim.

| Stream | Labels from | The claim is read on | Described only |
| -- | -- | -- | -- |
| fleet day | day | night | dusk |
| fleet day, reversed | night | day | dusk |
| fleet day, uneven stays | day | night | dusk; the later returns, which ask whether the gain lasts |
| weather within a day, then a night | clear day | night, over all weathers | each weather on its own |
| each weather for a day and a night | clear day | clear night | rain and snow |
| place | the first city | none | the second city |

*Why the light.* It is the best guess at where adapting helps most, not a finding: no drive has yet shown an encoder
tracking a change. The guess rests on frozen DINO, whose old labels fail most clearly there. A change of weather alone
cannot carry a claim, because val holds only 270–420 rainy or snowy frames per light. Nor can the train clips fill the
gap: only 2,259 of them are snowy nights. So the path that meets night in the snow is read on night as a whole, which it
has crossed in every weather by the end of a cycle.

*A win on a stream:* at least one of the four tasks (scene, traffic light, large vehicle, pedestrian) gains at least
max(2, ε), with an interval that excludes zero, and none clearly loses. A clear loss is one whose interval excludes
zero. The four are corrected together (Holm).

*Its labelled frames:* about 9,000 more labelled clips are set aside for the test, half by day and half at night. With
val they give about 2.5 times val's frames. Val alone cannot detect 2 points on most reads
([P1.3.1](P1.3.1.md#question-2--which-tasks-have-room)). Every stream still runs well past the target horizon without
those clips.

**Fixed before any adapted encoder is read:** per stream, the labels' dwell, the change that carries the claim, the
tasks and the frozen reads. A task enters on a stream if fresh minus old labels leaves room of at least twice max(2, ε),
where ε is the smallest gain the referee detects there. A gain is worth having at max(2, ε) or more
([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). The all-conditions test stays beside it as a "must not
lose" check. Its room, by the same bar and with tuned ceilings, is enough on traffic light (6.3 points) and large
vehicle (6.3), and too small on weather (3.4), pedestrian (1.7), scene (1.6) and bus (none clear).

*Open:* whether the canary carries this test live. In the screen the presence tasks are not balanced by scene, so its
scores are not the referee's.

**The bar for leg (a).** If no arm wins this test over the long horizon on the streams that can carry it, leg (a) fails
on P1.3's setup, and the project plan's reframe applies.

### Question 3 — the fine-tune rung: its noise, its role, and the label

**Why.** Fine-tune accuracy is what a deployment that fine-tunes a task head experiences. It also reads trainability,
which the frozen rungs miss (below). It is not the sharpest rung for a past-regime loss. With 25 probe fits averaged,
the linear rung resolves smaller ones than the 100-shot fine-tune at three label draws, on seven of the eight cells read
on the two SimSiam arms ([P1.1.4](../P1.1/P1.1.4.md), Part 4). Two things limit the fine-tunes.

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
    which may be the less favourable place to read. [P1.2.1](../P1.2/P1.2.1.md#walk-against-iid-read-per-block) reads a
    kNN cost of correlation, about three points at the output. It is a lead. It sits in the last blocks only, and is
    unresolved at the layer each encoder would be read from. Read at another layer, some `geometry` and second-route
    `degradation` labels could turn quiet. The risk runs the other way too: the second route caught one
    referee-confirmed loss that the linear canary missed, and a canary at another layer could miss it. So the canary
    reads at the output and at the candidate layers, live (P1.3.0). P1.1.4's saved checkpoints are too sparse to
    re-score the in-drive panel at its cadence.
- *Size floors in points.* Every panel measures distance in units of healthy spread, so it has no sense of size. Where
    an encoder goes still, its spread narrows, and a sub-point drop reads as significant: DINO-init DINO's fine-tune
    panel fired on drops of 0.3–0.75 points. A floor tied to the referee's target fixes that for the `trainability`
    flag. Whether the other panels and the label-free readers need one too is decided here, before their bands are
    re-fitted. Significant is not the same as large: 15 healthy seeds resolve gaps too small to matter, so referee nulls
    get a practical-size floor as well.
- *How the past-regime read treats a fine-tune-only fall.* The 100-shot fine-tune is half of P1.3's per-weather-regime
    test of a past-regime loss. A fall there can be forgetting of that regime. It can also be a drop in trainability,
    which belongs to the whole encoder and would show on every slice, the past one included. A contrast separates the
    two: the past slice against the slices still being trained on, or against the IID control on the same slice. Which
    contrast is pre-registered is decided here. The averaged linear rung stands beside it in this test
    ([the power read](#the-power-read)).
- *What `trainability` is.* The one clean case could be a weight-scale effect. The fine-tune runs at one fixed learning
    rate, so weights that grew in scale fine-tune worse, for a reason unrelated to the features. P1.1.4 did not check
    its weight norms. A protocol with a short learning-rate search, or a linear probe before the fine-tune, would
    separate the two.

**Options.**

- More label draws. Settled: ten per seed, each seed its own, which costs about a quarter of 40 shared ones for nearly
    the same precision on a gain ([P1.3.0](P1.3.0.md#each-seed-has-label-draws-of-its-own)).

- The fine-tune's batch size (Question 8).

- A two-stage schedule: a linear probe, then the fine-tune. It avoids a random head's early gradients distorting the
    pretrained features (Kumar et al. 2022, cited in P1.2.0), a plausible noise source in a 150-step few-shot fine-tune.

- Probabilities saved, for a continuous score. Question 1 gives no reason to: the frozen rungs do not favour one.

- A learning rate for each side. *Settled as a rule of [the standard](P1.3.0.md#how-an-encoder-is-read):* each encoder
    is read at its own best rate, per task. P1.2 chose it on the frozen start alone, on scene, and the adapted encoder
    took it over. That can make a gain. With a rate chosen for each side, per task, the traffic-light 100-shot gains on
    DINO's start shrink and are not clear: DINO-init DINO's from +1.6 to +0.9 points, DINO-init SimSiam's from +1.6 to
    +0.5 at 9e-5 and from +1.3 to 0.0 at 3e-5. DINO-init DINO's scene gains stand
    ([P1.2.5](../P1.2/P1.2.5.md#part-a--the-dino-init-gates-primary)). What is left to settle here:

    - *The grid.* On five arms and two frozen starts, 1e-5 or 3e-5 won, and once 1e-4, from 3e-6 to 1e-4. A win at the
        edge is followed one step further. The supervised ViT-B's rate sat at the top of its grid.
    - *One rate per arm, or per encoder.* A rate per encoder follows each drive, but one search is noisy. On DINO-init
        SimSiam the five drives of an arm do not agree on a rate. Of eight picks that differ from P1.2's rate, one leads
        it by more than two standard errors, at ten label draws on a frozen start and four per drive on an arm.
    - *The frames it is chosen on,* and whether 10 and 100 shots share a rate. The searches so far ran at 100 shots. The
        best rate can differ by task: DINO-init DINO's is 1e-5 on scene and 3e-5 on traffic light.
    - *At which checkpoints.* A search over four rates at four draws takes about five minutes per encoder and task. On two
        tasks that adds about two thirds to a ten-draw read, which takes 15 minutes.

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
- *The squash caveat moves with it.* Only an adapted encoder can learn the squashed geometry, so part of a gain could
    come from that. P1.2.4's COCO control, squashed the same way, gains nothing on the unprotected recipe, which settles
    it there. With the protections, COCO gives no clear traffic-light gain either. On scene it is open for the DINO
    starts. SimSiam at 3e-5 gains as much on scene from COCO as from driving frames, and DINO-init DINO had no such
    control ([P1.2.0](../P1.2/P1.2.0.md#the-readout-task-cell-balanced-traffic-light-presence)).
- *Cost.* 512 px is 1,024 tokens against 196: roughly 6–8× the compute per step for ViT-B. The full ladder at every
    checkpoint scales the same way, and the loader must stream frames.

**Candidates.** 224 (today); 384, the usual fine-tuning resolution for ViTs; and a non-square input that keeps BDD's
16:9, such as 224 × 400 (~1.8× the tokens), which also removes the squash.

**How it is decided.** A pilot on frozen weights first: each frozen start at each candidate resolution, on Question 2's
candidate tasks, measuring headroom and sensitivity to noise injected into the frozen start. Adopt a higher input
resolution only if it clearly raises the referee's resolution per unit of cost. The cost depends on the batch and the
number format too, so the three are [one decision](#question-8--batch-size-in-the-drive-and-in-the-reader). If one is
adopted, it applies to training and reading alike, each start is settled at it before any drive, and the P1.2 gain is
re-checked on it in P1.3.5.

**Where a start is settled matters.** Settling on BDD would make the frozen floor partly BDD-adapted. Part of the gain
P1.2 measures would then move into the floor, and the stream's frames would no longer be new to the model (P1.1.0 ruled
out only a large familiarity effect). Generic photos are not neutral either: on DINO-init SimSiam at 3e-5, COCO and
Places365 each give the whole scene gain by themselves ([P1.2.5](../P1.2/P1.2.5.md#attribution-d)). So a start is
settled on its pretraining data, and the shift that settling causes is measured. The stop judges on the linear and
fine-tune rungs, with kNN as a constraint: P1.1.0's well stop watched kNN only, and it missed a linear slide on both
backbones (P1.1 audit, C2). The same stop rule applies to every head-settle P1.3 runs.

**Order.** Checkpoints trained at 224 cannot be read fairly at another resolution. So if the resolution changes,
Question 2's sensitivity read on drive branches needs new branches at the new resolution.

### Question 5 — the canary

**Why and what.** Agreed in [P1.1.4](../P1.1/P1.1.4.md)'s handover: sharpen the in-drive canary modestly, since the
referee judges. Three changes were agreed: score each query image continuously beside its accuracy, add tasks, and split
by weather once the power allows.

*The case for the continuous score is weak.* On the referee's frozen rungs it detects no clearly smaller damage
([Question 1](#question-1--score-each-image-continuously)). At one fixed regularization, which is how the canary reads
today, the log-loss even reads some damage as a gain. So whether the canary gets one is open.

*The tasks need room to gain.* The canary reads scene alone, and on the all-conditions test a model fully trained on the
labels beats the best frozen scene read by only 1.6 points ([Question 2](#the-gain-test-labels-from-before-the-change)).
So a gain can hardly show in it. Traffic light and the large vehicle have room there. Scene still has plenty of room to
fall, so it stays as a check on losses. Which tasks the canary carries, and whether it also carries the gain test's old
labels, is settled with that test's rule per stream.

*Its linear read has a setting to choose.* It is made at one fixed regularization, C = 1, which can hide a collapse
(below). The other way is a C chosen inside the canary's own support frames at each reading. P1.1.4 tried it on its
saved checkpoints, six per drive ([P1.1.4](../P1.1/P1.1.4.md#how-much-the-reads-depend-on-the-probes-regularization)):

- *On three arms the damage call holds.* DINO-init SimSiam, MAE-init JE and MAE call as many damaged branches as at C =
    1, and their healthy drives stay within the false-alarm bar.
- *On DINO-init DINO its linear panel calls 13 of 15 instead of 15.* Both misses are at the smallest dose, and the
    label's second route, kNN with a fine-tune drop, can still catch them. By the rule fixed before that read, the tuned
    canary is the worse one on this arm. Its re-init of the top 4 blocks shrinks too, from 3.2 points to 0.6, and would
    then pass P1.1.4's pilot as a control instead of counting as damage.
- *It follows the referee more closely,* drive by drive, when both have their own C. The median correlation over arms
    and slices is 0.38, against 0.02 between the logged canary and one referee fit at C = 1. MAE is the exception: there
    the two do not follow each other either way.

*So P1.3's canary reads at a C of its own on every arm.* P1.3's first drives log the read at C = 1 beside it. The bands
are fitted again for it, as they are for every retuned recipe. DINO-init DINO is the arm to watch, since the tuned read
is the blunter one there.

The canary's reservation is fixed before P1.3's stream starts, and drawn by ride
([L1](#l1--a-set-of-camera-like-streams)). Its size has a lower bound: CKA drift needs more probe rows than features
(768), or the debiased estimator ([P1.1.3](../P1.1/P1.1.3.md)).

**First: why the canary reads a past regime more kindly than the referee.** The case is MAE-init JE's daytime scenes at
the end of the drive, walk against IID:

- *On kNN the two point opposite ways.* The canary puts the walk 1.0 points above IID and the referee 0.6 below. Neither
    gap is clear alone, but the difference between them is (1.6 points, *p* 0.017;
    [P1.1.4](../P1.1/P1.1.4.md#1a-the-canary-against-the-referee-and-its-re-read-on-1bs-drives)).
- *On the linear rung they agree in sign and differ in size,* each at a C of its own. The canary reads the walk 2.2
    points above IID and the referee 0.7 (difference 1.6, *p* 0.017;
    [P1.1.4](../P1.1/P1.1.4.md#how-much-the-reads-depend-on-the-probes-regularization)). That *p* depends on the random
    folds that pick each C. A second implementation, with folds of its own, gives 1.3 points and *p* 0.20
    ([P1.3.1](P1.3.1.md#question-5--why-the-canary-reads-a-past-regime-more-kindly)).

**What was found** ([P1.3.1](P1.3.1.md#question-5--why-the-canary-reads-a-past-regime-more-kindly)). *The frames carry
the excess, not the protocol.* The canary's read was turned into the referee's one change at a time, on P1.1.4's saved
checkpoints. Reading val's frames instead of the reservation's takes the whole excess away. Three other candidates are
ruled out:

- the support size: 900 frames against the 1,449 each referee probe fits on;
- the timing: the canary's last 5 readings against the end checkpoint. At the end checkpoint the excess is as large, and
    the canary's linear gap moves by 0.4 points or less in 18 of 20 cells;
- the cell weighting: the canary weights every time-of-day × scene cell equally, val as they occur. This difference
    works slightly against the excess.

The likeliest reason is the luck of one draw of frames, not that they come from the train side. That is not proven. On
kNN, the excess at the end checkpoint may itself be chance.

**How the canary uses its reserved frames.** Its read is averaged over ten random splits of the same 1,800 frames into
900 + 900. That costs probe fits and no labels, and one lucky split weighs less
([P1.3.1](P1.3.1.md#question-5--why-the-canary-reads-a-past-regime-more-kindly)). The reservation stays on the train
side, and the frames are counted wherever canary and referee are compared.

*Where the cost sits.* Choosing C takes 6 to 19 seconds per task on one CPU core. One more split at a chosen C takes 0.3
seconds at most ([`canary_cost.json`](artifacts/P1.3.1/canary_cost.json)). A whole health reading takes about 6 seconds
on a SimSiam drive at 224 px ([P1.3.0](P1.3.0.md#what-everything-costs)). So C is chosen once per reading, from three
splits, and all ten are read at it. A C chosen for each split would cost ten times as much. The price: that one number
has seen frames that other splits score. If a drive saves the canary's features, as P1.1.4's did, the fits can run on
the CPU beside it, and a C per split can be tried on a few drives afterwards.

**How it is decided.** As P1.1.4 suggested: the sharpened canary and the current one are both scored by their injected
MDD on P1.1.4's saved checkpoints, and by whether they catch the small losses that disqualified the re-init controls.
The second yardstick can hardly tell them apart. On MAE-init JE and MAE those losses show on the fine-tunes only, which
the canary does not read. On DINO-init SimSiam the canary read about the loss the referee reads on scene linear (0.9 and
0.8 points). So whether it stays is open. P1.3's drives log both canaries, as an ablation.

**A second known loss: collapse.** At the canary's fixed regularization, noise and collapse load its two reads
differently. Noise damage costs the linear read at least twice what it costs kNN ([P1.1.1](../P1.1/P1.1.1.md)). Total
collapse costs kNN 11.7 points and linear only 1.9. The linear read misses it because of that setting. On the larger
selection set, with each encoder's probe at a regularization of its own, the same collapse costs 4.4 points of scene
linear and 7.9 of kNN ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). So a canary sharpened
against noise alone, or read at one fixed setting, may still miss collapse, and both canaries are also scored on it.
P1.2.5's Part E collapse drives give an early read (DINO-init DINO, one seed each, end checkpoints only), and P1.4's
collapse knobs, as branches from P1.3's drives, give the full one. This is a check, not a gate: the projector suite, not
the canary, calls collapse.

### Question 6 — the readout layer, the token and the floors

**Why.** A frozen encoder often reads better away from its output. With the layer chosen by cross-fit on val, the frozen
encoders gain 0.4 to 1.1 scene linear points over their output read, and B5 gains 6.6 scene kNN points. Frozen DINO
reads scene better still on its class token. A deployment that freezes can use any of these at no cost, so the honest
floor is the frozen encoder at its best readout. P1.2's gates read every floor at its output, and the choice decides
what is left of a gain. With both sides' layers chosen out of sample, no arm keeps a clear linear gain on scene over its
own frozen start. Most keep 1.2 to 1.7 points on traffic light. On the linear probe, over the layers, no arm beats the
best frozen encoder on either task, and most kNN comparisons with the floor hold only at the output
([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors); P1.2 audit, B1).

**The rule.** Every encoder, adapted and frozen alike, chooses its readout by the same out-of-sample rule. The
candidates are its layers and its class token. The choice is made by cross-fit on held-out data, averaged over many
splits, or on a pool large enough to choose reliably, never in sample on the images scored. The symmetric read is
primary. The conservative bound (the floor at its in-sample best readout) and the output read are reported beside it.
Reading the arm at its output against a layer-chosen floor is not a substitute: it is asymmetric, not conservative. The
selection sets P1.2 used are not reliable pools. P1.2.1's 150 + 150 set chose layers too noisily
([P1.2.4](../P1.2/P1.2.4.md#every-read-at-each-encoders-best-layer)); for the repaired MAE's traffic-light kNN it picked
block 4, 2.3 val points below block 12 ([P1.2.2](../P1.2/P1.2.2.md#the-repaired-recipe-read-per-block)). P1.2.5's set of
450 per class on each side, read at C = 1, still picked weak early blocks on traffic light. One split of val is noisy
too: a linear gain moves by 0.1–0.4 points (SD) from split to split, which is why P1.2's linear reads average 200 of
them.

**What this question settles.**

- *How large a pool chooses reliably,* so that the readout can be chosen on a train-side reservation (by video) rather
    than by cross-fit on val.
- *Fixed or moving.* Is the layer fixed per arm and task in advance, or re-chosen at every checkpoint? A layer re-chosen
    per checkpoint can follow the information around a regime-local loss and hide it. Natural forgetting sat in blocks
    4–11 and was invisible at the output ([P1.1.3](../P1.1/P1.1.3.md)). Every block is reported regardless.
- *The class token.* P1.2 read the mean-pooled patches first and the token (`cls`) second, though DINO was trained on
    its token. Here it is a candidate for every encoder, because it moves claims both ways. On scene, frozen DINO reads
    73.2 on it, the best frozen read in P1.2, against 71.3 on the patch mean. DINO-init DINO reads 1.2 points above
    that, a lead found after the fact that fresh seeds have to confirm. Both DINO-init SimSiam arms lose on it
    ([P1.2.5](../P1.2/P1.2.5.md#the-gates-a)). On traffic light the supervised ViT-B's token beats all its mean-pooled
    blocks ([P1.2.4](../P1.2/P1.2.4.md#the-floors-a2-and-the-floor-test)). P1.2 read the token at the output only.
    Whether the inner layers' tokens join the candidates is settled here.
- *The norm.* Block 12 is read before the final norm, with large outlier dimensions. That choice is part of "the best
    readout" too.
- *The floors per arm.* Each gain is read against two floors at their best readout: the arm's own frozen start (what
    adaptation adds; the gate), and the best frozen off-the-shelf backbone (whether freezing a better model would do as
    well). The floors on hand are B5 (MAE), B5-DINO, DINO's released student and the supervised ViT-B. Over the layers,
    DINO is best on scene and the supervised ViT-B on traffic light
    ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)). With the class token counted, DINO's is best on
    scene and its released student's on traffic light ([P1.2.5](../P1.2/P1.2.5.md#the-gates-a)).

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
fixed in advance. Both margins at hand have a weakness. One twin SD, P1.1.4's control rule, rests on three twins, and
MAE's three agree on scene to within 0.03 points at that state, by luck or because MAE's seeds shared their masks
([P1.3.0](P1.3.0.md#on-a-card-maes-seeds-shared-their-masks)). The 2-point target leaves out the smallest dose on both
DINO-started arms, which costs 1.8 points of scene linear on DINO-init SimSiam and 0.9 on DINO-init DINO. So the margin
is open. The referee reads the branch's start state, right after the damage, so it can confirm the damage at the moment
a reader is asked to fire.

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
    room for a larger batch on one card. So the two are chosen together, from the feasible pairs in P1.3.0's cost model,
    and the number format with them (below).
- *Question 3.* The fine-tune rung trains at batch 32 too. At 10 shots that is nearly the whole labelled set per step,
    at 100 shots a small fraction of it. So the rung's batch is a lever on its noise per unit of compute, which Question
    3 sizes. The label's `trainability` flag and size floors are also read on drives whose dynamics depend on the batch.
    At a fixed learning rate, a smaller batch takes more steps per frame, so the weights drift further per frame. And
    the one clean `trainability` case may be a weight-scale effect.
- *Question 2.* Task sensitivity is read on drive checkpoints, all trained at batch 32. If a larger batch changes the
    kind of loss a drive suffers, the ranking could change with it.

Most of the rest is safe. Pilots on frozen weights involve no training batch. And a comparison of two instruments on the
same checkpoints shifts both alike.

**Input size, batch and number format are one decision.** They share one memory and compute budget. Training in 16-bit
(bf16) takes about a third less memory on SimSiam and MAE, so it can make a pair of size and batch fit that does not fit
in 32-bit ([the costs](P1.3.0.md#what-everything-costs)). So the candidates are combinations of the three. The input
size and the number format then hold for every arm, drive and read; the reader's batch is sized on its own (below).
Everything so far ran in 32-bit, and 16-bit changes the arithmetic. A combination that uses it is tested before anything
is built on it:

- the softmax in DINO's loss runs in 32-bit, because in 16-bit that loss is not a number from the first step;
- a drive at learning rate 0 still returns its start, on every arm;
- one real drive per objective finishes with valid losses, and its reads agree with 32-bit drives to within
    [the run-to-run spread](P1.3.0.md#what-changes-when-a-drive-is-repeated);
- the reference numbers are run again in 16-bit.

**How it is decided.**

- *The reader's batch,* as part of Question 3's protocol, sized by noise per unit of compute.
- *A batch scout for the drives.* One-pass drives on P1.2's keyframe stream, which this substudy can run before the
    video stream exists. Batch 32 against a larger batch, such as 128 or 256, as far as the cost model allows at the
    candidate resolutions, with the learning rate re-tuned for each, at matched frames seen, at 3 seeds. They run on the
    JE arms and DINO-init DINO, whose objectives use batch statistics. MAE's objective uses none, so it is read last, if
    at all. P1.3.0's certification drives at batch 32 count toward the scout's first level. The scout reads the gain
    against the frozen floor on every rung, the batch statistics themselves (SimSiam's normalisation, DINO's centre and
    the entropy of its target), the weight norms, the [collapse watch](#p132--recipes) on the projector and on the
    encoder, and the spread between seeds.
- *A robustness check on this substudy's choices.* The pilots that read drive checkpoints (Question 2's sensitivity,
    Question 3's label and flag) are repeated on the scout's larger-batch checkpoints. A choice that flips is not
    settled here.
- *What carries to P1.3.2.* The candidate batch sizes, or a single one if the scout is clear. The keyframe stream is
    less correlated than the video stream, so a batch effect in the scout is likely a lower bound, and a null is not
    conclusive. P1.3.2 makes the final choice on the video stream, together with how each batch is composed.

*Exit of P1.3.1.* The instrument half of the setup record: the resolution of the referee and the canary after the
changes, against P1.3.0's baseline; the input resolution, with the batch and the number format chosen with it, and how
each start was settled at it; the referee's score per rung, with the targets in its units; the task panel per arm, the
composite and the rule that chose them; the fine-tune protocol, draws and learning rates; the label, frozen, with the
`trainability` flag and the size floors; the canary's tasks, score, layers and reservation, and why it disagreed with
the referee; the readout rule, layers and class token, and the floors per arm; who decides a branch is damaged; the
reader's batch, and the batch candidates for the drives, with the scout's read.

**The evaluation is frozen here,** once P1.3.1's [audit](#the-audits) is closed. No recipe is chosen before P1.3.1
closes, and no reading rule changes after it. P1.2 shows why: its linear probe took a regularization per encoder only
after the recipes were chosen, and one choice came out differently with it
([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). If a fault forces a change later, every read
already made is made again by the new rule before any comparison.

## P1.3.2 — Recipes

`[new runs]` *Needs P1.3.0's stream and P1.3.1's frozen evaluation. Hands P1.3.3 two recipes per arm.*

### What we already know (P1.3.2)

These findings come from [P1.3.0](P1.3.0.md#a-drive-at-the-target-horizon)'s long drives, which were run to test the
machinery, and from logs P1.2.5 left behind. Their files are in P1.3.0's artifacts. In short:

| Finding | How firm it is | What it leaves open |
| -- | -- | -- |
| DINO-init SimSiam collapses on a long drive at the recipe P1.2.5 chose, and the collapse is damage | It happened, and every kind of read shows it on scene. One seed, so how often is unknown | Which recipe lasts |
| Shuffling the frames slows the collapse, and does not prevent it | That the twin declines too is seen. That the order adds to it is a lead: one drive per order | How much belongs to the stream ([P1.4](../P1.4/design.md)) |
| The collapse starts with one direction taking over. A variance term alone misses that | A lead: one pair of drives | Whether variance and covariance together prevent it |
| The top direction's share rises early | A lead, not a reader: one pair of drives | Whether it warns on other drives |
| DINO's head goes flat while its encoder holds | It happened. One seed, at a ninth of the arm's own rate | What can give its target something to say, and what a flat head costs |
| MAE-init JE's encoder also loses directions within one pass | On all ten of P1.2.5's drives | Whether it goes on to collapse |
| More clips per batch: the drives point both ways | No drive isolates it | Everything |

#### The collapse of DINO-init SimSiam

The smoke drive ran 512,000 frames of the fleet day, from 2,767 clips: 16,000 steps at batch 32, five cycles of day,
dusk and night. One card drove DINO-init SimSiam (lr 9e-5), the other DINO-init DINO (lr 1e-5, momentum ramped over
1,600 steps), one seed each. Both ran with P1.2.5's fine-tuning protections, which keep the early layers near their
pretrained state (layer-wise learning-rate decay, no weight decay on norms and biases). VICReg was off. Neither recipe
is P1.3.2's choice. SimSiam runs at the rate P1.2.5 chose with the linear probe at C = 1. With a C of each encoder's
own, that search would pick 1e-5, without a clear lead
([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). DINO runs at a ninth of its own rate (9e-5). So
this is an engineering check: what it shows about an arm is a warning, not a result, and it does not compare the two
arms.

**A third drive shows what the order does.** It is the *shuffled twin* of the SimSiam drive (the *walk*): the same
start, seed, recipe and frames, shuffled within each cycle. So its batches hold 31 clips instead of one, and count as
9.0 different frames instead of 1.8 (`smoke_twin_check.json`). It was not killed on the way.

**SimSiam's encoder collapses on the walk, and declines more slowly shuffled. DINO's holds.** RankMe is roughly the
number of directions a set of features uses. It is read on the encoder and on the projector, the head behind it. Past
the start, each value is the mean of the readings within 100 steps (`smoke_rankme.json`):

| Read on | Drive | Step 0 | 1,000 | 2,000 | 5,000 | 8,000 | 12,000 | End |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Encoder | SimSiam, walk | 276 | 132 | 82 | 14 | 6.7 | 3.5 | 2.4 |
|  | SimSiam, shuffled twin | 276 | 164 | 124 | 48 | 29 | 15 | 12.6 |
|  | DINO, walk | 276 | 253 | 247 | 239 | 239 | 244 | 249 |
| Projector | SimSiam, walk | 33 | 9.5 | 7.2 | 4.4 | 5.2 | 3.8 | 4.5 |
|  | SimSiam, shuffled twin | 34 | 15 | 12 | 9.8 | 8.7 | 8.9 | 6.7 |
|  | DINO, walk | 53 | 32 | 25 | 17 | 15 | 15 | 16 |

Separate code on 1,500 val frames agrees: 303, 7.3 and 2.5 for the SimSiam walk's encoder at the three read checkpoints,
and 303, 262 and 273 for DINO's. At the walk's end, two different frames have a mean cosine of 0.998 (0.908 at the
start).

*On both walks the projector falls first.* By step 200, the projector of SimSiam's walk had lost 45% of its RankMe and
the encoder 7%. On DINO's walk the projector lost 70% by the end, and the encoder 10%. These are falls from the start,
not calls: no healthy walk of this length exists to read them against. The [collapse watch](#the-plan-for-the-recipes)
reads both surfaces.

**The referee's reads, the walk beside its twin.** The table gives the change from their shared start, in points of
balanced accuracy on val. kNN and linear average 25 probe fits, the linear rung at a C of each encoder's own
([the rule](P1.3.0.md#the-probes-regularization)). The fine-tunes average three label draws. A fine-tune trains the
whole encoder on a few labels, so it asks what the encoder can still become, not only what can be read from it. The
margins are 95% over the test frames, and count no drives, since there is one per order (`smoke_twin.json`).

| Task | Rung | Start, % | Walk, step 7,200 | Walk, end | Twin, step 7,200 | Twin, end |
| -- | -- | -- | -- | -- | -- | -- |
| scene | kNN | 64.7 | −15.6 ± 1.5 | −16.4 ± 1.5 | −4.2 ± 1.4 | −9.4 ± 1.5 |
|  | linear | 71.3 | −3.7 ± 1.0 | **−3.3 ± 1.0** | −1.2 ± 1.0 | −2.0 ± 1.1 |
|  | kNN, class token | 68.6 | −18.7 ± 1.5 | −20.3 ± 1.6 | −5.8 ± 1.3 | −10.8 ± 1.4 |
|  | linear, class token | 73.2 | −5.5 ± 1.1 | −6.6 ± 1.2 | −3.2 ± 1.1 | −5.0 ± 1.2 |
|  | 10-shot | 53.8 | −13.6 ± 1.1 | −12.5 ± 1.2 | −4.6 ± 1.1 | −6.3 ± 1.2 |
|  | 100-shot | 68.6 | −8.5 ± 1.1 | **−19.6 ± 1.4** | −1.7 ± 1.2 | **−8.3 ± 1.2** |
| traffic light | kNN | 59.6 | −3.5 ± 1.4 | −3.2 ± 1.5 | +0.9 ± 1.3 | −1.1 ± 1.5 |
|  | linear | 65.3 | +0.1 ± 1.2 | −0.5 ± 1.2 | +0.5 ± 1.2 | −0.6 ± 1.3 |
|  | kNN, class token | 62.8 | −5.0 ± 1.4 | −5.7 ± 1.5 | −1.2 ± 1.3 | −2.7 ± 1.4 |
|  | linear, class token | 67.7 | −2.0 ± 1.2 | −2.4 ± 1.3 | −1.2 ± 1.3 | −2.5 ± 1.3 |
|  | 10-shot | 52.7 | −0.9 ± 1.1 | −3.3 ± 1.1 | −0.6 ± 1.2 | −5.1 ± 1.4 |
|  | 100-shot | 63.2 | −2.5 ± 1.3 | −4.8 ± 1.3 | 0.0 ± 1.2 | −1.9 ± 1.3 |

*The collapse is damage, not only a change of geometry.*

- *On scene every rung falls,* the linear one and the fine-tunes included. On traffic light the linear rung does not
    clearly move. Read on the class token, the frozen start's better readout, it falls on both tasks.
- *A fixed C hides the fall.* At C = 1 the walk's end reads as a linear gain, +2.9 points on scene and +2.7 on traffic
    light (`smoke_drive.json`), because that C overfits the frozen start more than the collapsed encoder.
- *kNN bottoms out by the middle, the 100-shot fine-tune does not.* So an encoder can go on losing value after the
    nearest-neighbour read has stopped moving.
- *One pass showed only a trace of it.* There, the same recipe costs scene 2.9 points at 100 labels per class
    ([P1.2.5](../P1.2/P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)).
- *The label stays open.* [P1.1.4](../P1.1/P1.1.4.md)'s label `degradation` is defined against healthy drives of the
    same length, and none exist.

*Shuffling slows the collapse, and does not prevent it.* How the pair is read was fixed before the twin's first result,
with three possible outcomes:

- *The twin collapses too* (RankMe below 10 at the end, scene's 100-shot read down by more than 10 points). The recipe
    would be the main suspect.
- *The twin stays healthy* (RankMe above 100, that read within 5 points of the start). That would be a strong lead that
    the walk's order drives the collapse.
- *In between.* Either both contribute, or the twin is only slower.

The third applies. The twin ends at RankMe 12.6, which the walk had reached by step 5,300, a third of the way. On scene
it loses less than the walk on every rung, at both checkpoints. Traffic light is mixed: kNN and the 100-shot rung lose
less on the twin, the linear rung ends level, and the 10-shot rung loses *more* (−5.1 against −3.3). These differences
are described, not tested, since
[two single drives differ by chance too](P1.3.0.md#what-changes-when-a-drive-is-repeated). And the pair cannot say which
part of the order matters: what one batch holds, or the sequence of day, dusk and night.

*DINO's encoder keeps its kNN reads* (+0.7 points on scene and +1.0 on traffic light at the end, ten probe fits). Its
linear rung has no read at a C of its own.

#### How the collapse starts

**One direction takes over first.** An encoder can lose its spread in two ways: feature by feature, or by one direction
swamping the rest. VICReg has a term for each. Its *variance* term acts when a feature's spread falls below a threshold,
its *covariance* term when features move together. Each checkpoint on 192 val keyframes (`smoke_spread.json`):

| Drive | Step | Median spread, against the start | Features below half their start | Covariance term | Top direction's share of the variance |
| -- | -- | -- | -- | -- | -- |
| Both | 0 | 1.00 | 0% | 0.5 | 19% |
| Walk | 800 | 1.65 | 0.1% | 96 | 79% |
|  | 1,600 | 1.49 | 1.3% | 69 | 83% |
|  | 7,200 | 0.61 | 41% | 4.2 | 96% |
|  | End | 0.20 | 94% | 0.03 | 89% |
| Twin | 800 | 2.80 | 0% | 210 | 43% |
|  | 1,600 | 3.53 | 0% | 600 | 45.5% |
|  | 7,200 | 1.76 | 0.7% | 47 | 51% |
|  | End | 1.34 | 4.8% | 35 | 64% |

- *The variance term alone would not see the collapse start.* The direction that takes over *raises* most features'
    spread. With its threshold at half the start's spread, as in [the guard rail tried here](#vicreg-as-built), the term
    is all but silent at step 800, when the canary's kNN has already gone from 0.66 to 0.59. On the twin it stays all
    but silent to the end.
- *The covariance term moves at once, and is no gauge alone either.* On the walk it falls below its start once the whole
    spread has shrunk.
- *The top direction's share may be an early warning.* By step 800 it has quadrupled on the walk, while the logged
    RankMe has lost less than half. On DINO's drive it stays at about a fifth (`smoke_drive.json`). This is one lead,
    not a result. What the direction carries at first is unknown: at step 800 it does not follow a frame's brightness
    (correlation 0.03), and by step 2,400 it does (0.94).

**The decline starts on still images too.** P1.2.5's drives of the same arm streamed keyframes, not video. Their logs
already show the encoder losing directions over one pass. Their learning rate was constant, as the long drives' is after
a warmup of 100 steps, so the rows can be set side by side. RankMe at the same steps, as a mean over seeds
(`smoke_rankme.json`):

| Drive | Seeds | Step 0 | 425 | 850 | 1,275 | 1,691 |
| -- | -- | -- | -- | -- | -- | -- |
| Video walk, lr 9e-5 | 1 | 276 | 221 | 148 | 113 | 94 |
| Video, shuffled twin, lr 9e-5 | 1 | 276 | 212 | 177 | 150 | 128 |
| P1.2.5 walk, lr 9e-5 | 5 | 276 | 159 | 92 | 66 | 55 |
| P1.2.5 shuffled, lr 9e-5 | 5 | 276 | 180 | 122 | 106 | 76 |
| P1.2.5 walk, lr 3e-5 | 5 | 276 | 240 | 187 | 145 | 126 |
| P1.2.5 shuffled, lr 3e-5 | 5 | 276 | 242 | 203 | 173 | 152 |
| P1.2.5 walk, lr 1e-5 | 3 | 276 | 263 | 253 | 235 | 213 |
| P1.2.5 walk, lr 3e-5, *without* the protections | 5 | 274 | 112 | 69 | 48 | 37 |

- *These drives show the start of a decline, not a collapse.* One pass ends with dozens of directions still in use.

- *The protections slow it, but do not stop it.* At lr 3e-5, one pass ends at 126 with them and at 37 without.

- *A lower learning rate slows it.* Whether it stops there, or only takes longer, one pass cannot show.

- *Shuffling slows it, but does not stop it,* on keyframes as on video.

- *The video walk declines more slowly than the keyframe walks* at the same rate, though its batches vary least. From
    step 425 on it sits above all five of them. The warmup explains little of that: it is worth about 50 steps. There is
    one seed on video.

- *More clips per batch is an open lever.* Three drives of 600 steps on video, at the same rate and one seed each, end
    at RankMe 154 (the walk), 213 (frames shuffled) and 86 (clips shuffled, four to a batch). The last fell fastest, but
    it also differs in its order and its clips. So no drive here isolates the lever.

- *MAE-init JE's encoder loses directions within one pass too.* It trains with the same objective. On all ten of
    P1.2.5's drives, walk and shuffled, its RankMe rises from 63 to 73–82 and then falls to 48–63 (`smoke_rankme.json`).

#### What the collapse says, and what it does not

**The protections guard against something else.** They keep the early layers near their pretrained state, which protects
what the encoder already knows. Collapse is a different failure: the encoder maps every image to nearly the same point.
Nothing in the protections forbids that. They slow it, most likely because they make the whole encoder move less. Terms
that keep the features spread out, such as VICReg's, are meant to forbid it. They were off here, and have not been
tested against it. The variance term alone would have been silent as this collapse began. So the first candidate is
variance and covariance together, on the encoder's own features.

**Why it was missed.** P1.2.5 chose the learning rate on the linear read at C = 1, after one pass. At that C a
collapsing encoder reads as an improving one, and one pass ends before the collapse is complete. The signs were there:
kNN had already dropped, and the logged RankMe was falling. Read at a C of its own, this recipe's scene gain also
shrinks from the first checkpoint on ([P1.2.5](../P1.2/P1.2.5.md#the-curve-b-time-to-payoff)).
[P1.1.1](../P1.1/P1.1.1.md) had read a compression of JE's *projector* as benign over 119 steps, and marked that as a
short-horizon verdict. Here the encoder itself compresses, and over 16,000 steps it does not stop.

**It gives the project something to guard against.** This is damage that arises by itself, with no fault injected, on a
recipe chosen in good faith. With 100 labels per class, the collapsed encoder learns the scene task 20 points worse than
its own start. The linear rung falls by 3 points only, so read alone it would understate the damage. A label-free
signal, RankMe, follows the collapse from the first thousand steps. That is the situation a health monitor is meant for.
Whether a monitor could have called it early is open: on DINO-init SimSiam and MAE-init JE, a healthy drive also moves
the label-free signals, and none passed [P1.1.4](../P1.1/P1.1.4.md)'s screen.

**The encoder declines without the stream's order too, and the order may make it worse.** The exit gate asks whether a
*correlated* stream degrades the backbone, so the damage must exceed what the same frames do shuffled. On scene it does,
in the one pair read: the 100-shot fine-tune loses 20 points on the walk and 8 shuffled. That is a lead, not proof. One
drive per order cannot tell the order's effect from chance, and on traffic light's 10-shot rung the shuffled drive loses
more. One pass gives a mixed answer too. RankMe ends lower on the walk than shuffled at both learning rates (55 against
76, and 126 against 152). But the fine-tunes lose alike on both (100-shot scene −0.5 ± 1.1 points apart, at 40 label
draws). At either length the shuffled drives decline as well, so part of the damage belongs to the recipe. How much
belongs to the stream is P1.4's question.

#### DINO's flat head

The head turns each image into a distribution over 65,536 outputs. The student learns to match the teacher's version of
it, the *target*: the teacher's output with its running average, the *centre*, taken off. The entropy says how even such
a distribution is. At 11.09 nats it is the same everywhere, and says nothing about the image. On 32 val keyframes
(`smoke_dino_head.json`):

| Entropy, nats | Step 0 | 800 | 12,000 | End |
| -- | -- | -- | -- | -- |
| Target | 10.94 | 11.02 | 11.05 | 10.98 |
| Teacher without the centre | 3.93 | 10.54 | 11.03 | 10.93 |
| Student | 6.24 | 11.07 | 11.08 | 11.06 |

- *The target is nearly even before the first step.* P1.2.5 traced that to BDD's frames, which look alike to the teacher
    ([its check](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)).
- *Training towards it flattens the pretrained head,* within 800 steps. The projector's RankMe shows it too, from 53 to
    15 by step 8,000.
- *The loss alone could not tell.* From step 600 on it is within 0.05 of ln 65,536 = 11.09 on 88% of the steps. It takes
    that value whenever the student's output is even, whatever the target is.

So DINO's stable encoder is no evidence that its objective withstands the horizon, least of all at the higher rate
P1.2.5 chose. It may have held because its rate was low, or because there was little to learn. It is one drive.

#### Settings the builds showed

- **Starts for the new stream.** P1.2.5's settled starts were settled on other reservations, so a video drive refuses
    them unless `resume_check_split=false`. P1.3.2 settles its own.
- **How varied a batch is.** At batch 32 the walk holds about 1.8 effectively different frames from one clip and 3.6
    from four; the frame shuffle holds 9.0.

#### VICReg as built

P1.3.0 built VICReg both ways and switched it off ([its checks](P1.3.0.md#vicreg-built-and-switched-off)). The
covariance term is off unless it is given a weight. A start settled at one constant threshold is refused at another, so
a cell with a constant of its own settles its own heads. *Strength:* leads, from one run each, on 100 steps.

*The choices P1.3.2 has* (`cafl4ds/ssl/vicreg_terms.py`, `cafl4ds/ssl/vicreg.py`):

- *Where the terms act* (`surface`): in the head or on the encoder's features.
- *Where the statistics come from* (`source`): the batch, the most recent frames, or a reserved set of keyframes
    (`stream/reservations=p125_sizes_statistics`). The last two keep images and re-encode them with the live model, so
    an old embedding cannot hide a collapse. The keyframe set takes clips from the stream, so every arm in a comparison
    reserves it.
- *The threshold* (`gamma`, or `gamma_from_start` as a fraction of the start's own spread).
- *The views* of the whole objective (`views`): two augmentations, two neighbouring frames, or a frozen or slowly
    averaged copy of the arm as an anchor. Between the arm and its anchor stands nothing, a fixed map, or a trained
    predictor as in CaSSLe (`anchor_map`). Each step logs the anchor's error with and without the map, which shows a map
    that absorbs drift.

*What building it showed:*

- *In SimSiam's projector, the variance term cannot see the encoder shrink.* On the settled start, the encoder's spread
    was scaled down and the spread before the projector's last batch normalisation read off. The mean over five random
    sets of 64 val keyframes (`bn_spread.json`):

    | Encoder's spread | × 1 | × 0.01 | × 0.001 | × 0.00001 | × 0 |
    | -- | -- | -- | -- | -- | -- |
    | Spread the term sees | 0.77 | 0.78 | 0.77 | 0.16 | 0 |

- *The paper's threshold of 1 does not fit our starts.* Their mean spread on 128 keyframes is 0.33 (SimSiam's encoder),
    0.76 (before its last batch normalisation), 0.09 (MAE) and 0.05 (DINO's bottleneck). At threshold 1, MAE's canary
    kNN fell from 0.54 to 0.47 in 100 steps, where plain MAE held 0.55. That is one run each.

- *As a guard rail, it is quiet only on keyframes.* At half the start's spread, no dimension fired in 100 steps on the
    keyframe set. On the batch, the share that fired swung between 0% and 99% from step to step (median 48%), with what
    the batch happened to hold. On recent frames it began at 77% and settled near 2%.

- *A trained predictor can absorb drift.* Between the first and the last 20 of 100 steps, the anchor's error through the
    predictor stayed at 0.24, while the error between the features themselves doubled, from 0.09 to 0.18.

- *As the whole objective, it lost rank and kNN with the keyframe set.* In 100 steps RankMe went from 277 to 195 and the
    canary's kNN from 0.66 to 0.59. With the batch's own statistics it was 277 to 248, and 0.66 to 0.64. That is one run
    each (`vicreg_trial.json`).

- *On MAE, much of the spread the variance term sees comes from the masks.* So the term could stay quiet on an encoder
    that no longer tells images apart. One review found this, and its source is not tracked.

*Cost, on a busy host,* in seconds per step at batch 32: SimSiam 0.37 plain, 0.36 with the terms on the batch, 0.42 with
the keyframe set re-encoded every 4 steps. The whole objective takes 0.27–0.41.

**Not tested:** more than 100 steps, more than one seed, heads settled to a plateau, and the paper's full-size
projector.

*Tests to add before first use.* These breaks would go unnoticed today: the statistics set drawing from the drive's own
random generator; DINO's terms acting on the local crops; MAE's terms with the class token; the anchor not taken at the
start.

#### Files and commands

All in P1.3.0's
[`artifacts/P1.3.0/`](https://github.com/aidotse/cafl4ds/tree/main/docs/experiments/phase1/P1.3/artifacts/P1.3.0),
beside [the drives' own launchers and checks](P1.3.0.md#artifacts):

- *The smoke drives, read:*

    - `smoke_twin.py` and `.json`: every rung on the walk and its twin against their start, with the C each encoder got.
        Their linear and kNN reads come from `run_p130_smoke_tuned.sh`, the walk's fine-tunes from
        `run_p130_smoke_finetune.sh`.
    - `smoke_finetune.py` and `.json`: the walk's fine-tunes per label draw.
    - `smoke_rankme.py` and `.json`: RankMe on the three long drives, on the one-pass drives (MAE-init JE's too) and on
        the 600-step video drives, each with its recorded learning rate and schedule.
    - `smoke_spread.py` and `.json`: the features' spread, VICReg's covariance term and the top direction's share, on the
        walk and its twin.
    - `smoke_dino_head.py` and `.json`: the entropy of DINO's target, teacher and student.

- *VICReg:* `vicreg_trial.json` (the 25 trial cells: step times, each term per step, the first and last health reading;
    and the starts' own spreads), and `bn_spread.py` with `bn_spread.json` (what the variance term sees in the projector
    while the encoder shrinks).

The launchers run from the pinned checkouts [P1.3.0 names](P1.3.0.md#how-to-run). Its shuffled twin on one card, then
the reads: the fine-tunes of the walk, and the linear rung of both drives at a C of each encoder's own. The analyses
after them run on CPU, in seconds to a few minutes each:

```bash
A=docs/experiments/phase1/P1.3/artifacts/P1.3.0
CARD=0 setsid nohup bash $A/run_p130_smoke_long_iid.sh > /dev/null 2>&1 &
bash $A/run_p130_smoke_finetune.sh && bash $A/run_p130_smoke_tuned.sh 0  # the card
export PYTHONPATH=$PWD
for s in smoke_twin smoke_twin_check smoke_finetune smoke_rankme smoke_spread smoke_dino_head bn_spread; do
  uv run python $A/$s.py
done
```

#### Audit points from P1.3.0 (P1.3.2)

[P1.3.0's audit](P1.3.0-audit.md) found six points on how the arms behaved on its long drives. They bear on the recipes,
not on the testbed, so they stand here and close with P1.3.2's audit. They keep their letters. "The page" in an *Issue*
is P1.3.0's detail doc as the audit read it.

- **B2 — VICReg's variance term would not see the collapse begin.**

    - **Issue.** The page hands P1.3.2 a guard: VICReg's variance term on the encoder's own features. That term fires when
        a single feature loses its spread. SimSiam's collapse starts the other way round. One direction takes over, and
        that *raises* most features' spread. By step 800 of the long drive the canary's kNN had already dropped, while
        almost no feature had lost half its spread. The covariance term sees the takeover at once, but it is off by
        default, and it is no gauge alone either. The design notes made the variance term the first candidate alone, and
        the page stated as fact that such a term prevents collapse. Nothing in the repo shows that on this arm.

    - **Remediation.** `[analysis]` Read the spread at every checkpoint: done, in
        [how the collapse starts](#how-the-collapse-starts). `[wording]` Say everywhere that acting on the encoder is
        necessary, and variance alone is not enough: done. *Left:* `[new runs]` test variance with covariance as the first
        candidate, past step 2,000.

    - **Conclusion.** *Open.*

- **B3 — DINO's head collapsed to a uniform output; the page reports only that its encoder holds.**

    - **Issue.** The page reads a loss of ln 65,536 as a target spread evenly over all outputs. The loss cannot show that.
        It takes this value whenever the *student's* output is even, whatever the target is. The checkpoints settle it:
        the target is nearly even from the start, and training on it flattens the pretrained head within 800 steps. The
        logged projector RankMe shows it too, and the page did not mention it. One seed.

    - **Remediation.** `[wording]` Say that the head collapsed and the encoder did not, and give the projector's RankMe
        for both arms: done, in [DINO's flat head](#dinos-flat-head). `[engineering]` Log the target's entropy: done.
        *Left:* what can give the target something to say.

    - **Conclusion.** *Open.*

- **C1 — "Damage" was claimed without the read that decides it.**

    - **Issue.** The page calls the collapse damage, and offers the recipe to P1.4 on that ground. By P1.1.4's labels, a
        kNN loss with the linear rung intact is a change of geometry, not damage. It counts as degradation when the linear
        read or a fine-tune falls too. The fine-tune rungs were switched off, which the page does not say. Read on a card
        with the referee's own protocol, they fall on scene and on traffic light. The label itself needs healthy drives at
        this horizon, and none exist. It is one drive, so no margin counts drives.

    - **Remediation.** `[new runs]` The fine-tune rungs on the three saved checkpoints. `[wording]` Rest the word "damage"
        on that read.

    - **Conclusion.** **Resolved — strengthens the ✅.** The collapse is damage by the fine-tunes too. The rule stays in
        [the standard](P1.3.0.md#what-counts-as-damage-and-as-collapse), and the evidence is
        [above](#the-collapse-of-dino-init-simsiam). Whether the stream's correlation causes it stays open
        ([P1.4, D1](../P1.4/design.md#audit-point-from-p130)).

- **C2 — The page sets aside a fair comparison, on a false premise.**

    - **Issue.** The page says P1.2.5's drives followed a cosine schedule, so their decline cannot be set beside the long
        drive's. Their recorded settings hold no schedule: the rate was constant. The rows differ in the stream and in a
        short warmup. Read side by side, the video walk loses directions *more slowly* than the keyframe walks, though its
        batches vary least. A set of 600-step video drives points the same way. The run with four clips per batch fell
        fastest (RankMe 86, against 154 for the walk). That run also differs in its order and its clip pool. So "more
        clips per batch", a lever handed to P1.3.2, has no support yet, and some evidence against it. One seed per video
        drive.

    - **Remediation.** `[wording]` Correct the sentence and the deck's setup note, state the comparison, and mark the
        lever as open: done, in [how the collapse starts](#how-the-collapse-starts). *Left:* a comparison that isolates
        the lever.

    - **Conclusion.** *Open.*

- **E2 — One direction's share of the variance flags the collapse early.**

    - **Issue.** At step 800 one direction holds 79% of the encoder's variance, up from 19%, while the logged RankMe has
        lost less than half. From step 2,400 on, that direction follows a frame's brightness (correlation 0.95). At step
        800 it does not (0.04), so what takes over first is unknown. On one drive this is a lead, not a reader.

    - **Remediation.** `[engineering]` *Left:* log the share beside RankMe in the collapse watch, whose first step is the
        projector.

    - **Conclusion.** *Open.*

- **E3 — MAE-init JE's encoder already loses directions within one pass.**

    - **Issue.** On all ten of P1.2.5's drives, walk and shuffled, RankMe rises from 63 to 73–82 and then falls to 48–63.
        The page says only that this arm is watched the same way.

    - **Remediation.** `[wording]` One sentence for P1.3.2: done, in [how the collapse starts](#how-the-collapse-starts).
        *Left:* watch this arm as closely as the other.

    - **Conclusion.** *Open.*

### The plan for the recipes

P1.2 leaves recipe tuning to this substudy. It runs at a short horizon, one to two passes' worth of frames, on the new
stream: a grid at the full horizon would cost a campaign per cell. The catch: a short horizon favours the recipe that
pays fastest, and that can be the one that forgets most later. So each arm hands P1.3.3 two recipes, the chosen one and
an alternate. By default the alternate sits on the other side of the learning-rate trade-off: gentler, or more plastic.
P1.3.3 chooses between the two at the full horizon.

The carried recipes are the starting points:

| Arm | Carried recipe | Source |
| -- | -- | -- |
| DINO-init SimSiam | the protections (layer-wise lr decay 0.75; no weight decay on norms, biases, position embeddings and tokens); lr open: of its two confirmed rates 3e-5 reads better on val than 9e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE-init JE | the protections at lr 3e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE | the paper's 512-d × 8 decoder plus the protections | [P1.2.2](../P1.2/P1.2.2.md) |
| DINO-init DINO | the protections at lr 9e-5, chosen on drives with the student drift; chosen again with the fix | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |

- *Collapse.* At 9e-5, DINO-init SimSiam does not last ([above](#what-we-already-know-p132)). So a short horizon can
    pass a recipe that collapses later, and how long a drive must be to show that a recipe lasts is part of the
    question. More seeds of the walk and its shuffled twin belong to P1.4.

- *The collapse watch.* It follows Phase 1's [three steps](../index.md#methodology), and is logged in every cell.

    1. *The projector calls it,* on the three arms that have one (DINO-init SimSiam, MAE-init JE and DINO-init DINO), by
        its RankMe and uniformity.
    1. *The encoder says how far it got,* by its RankMe and by the share of its variance that its top direction holds.
        Both are read beside the projector at every reading. The encoder can follow later, or not at all, so a quiet
        encoder does not cancel the projector's alarm. On one collapse dial its RankMe even fell before the projector's
        ([P1.1.1](../P1.1/P1.1.1.md#projector-compression-and-forced-collapse-part-on-the-backbone-on-one-knob)). The top
        direction's share is logged to test it as an early warning ([the lead](#how-the-collapse-starts)).
    1. *The rungs,* on the selection set here and on the referee in the campaign, say what it costs.

    A projector also compresses on healthy walks. So it is judged against the arm's own healthy walks at the same learning
    rate, not against its start. Those bands do not exist while the rates are still being chosen. Until
    [P1.3.4](#the-healthy-null-and-the-readers) fits them, the watch is read as trends, cell against cell.

- *The rule.* Quality is judged on the linear and fine-tune rungs, with kNN as a constraint. A rate chosen on the linear
    rung spent the others unseen ([P1.2.5](../P1.2/P1.2.5.md)). Every linear read takes a
    [regularization of its encoder's own](P1.3.0.md#the-probes-regularization). The choice reads at least two tasks with
    room to gain. On the all-conditions test those are traffic light and the large vehicle, and scene stays beside them
    as a check that nothing is lost ([Question 2](#the-gain-test-labels-from-before-the-change)). Whether a recipe is
    also chosen on labels from before a change is open, and settled with that test's rule. Gaps below the selection
    set's resolution count as ties, broken by a default stated in advance.

- *The selection set.* About 1,800 query frames per class, four times P1.2.5's, with five seeds per cell. At C = 1 that
    resolves about 1 point, against 2.3 for P1.2.5's. There, the choice rested on a lead the set could not resolve. It
    came with the probe's setting, and it did not hold on val
    ([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). It is drawn by ride, and it carries labels
    for every rung the rule reads.

- *The grid.* For SimSiam's objective it reaches down, to 1e-5 at least. P1.2.5 chose 9e-5 on DINO's weights with every
    probe at C = 1. With a C of its own for each encoder, the same grid leans to 1e-5, without a clear lead
    ([P1.2.5](../P1.2/P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). The collapse speaks for
    a lower rate too. DINO-init DINO's 9e-5 sat at the top of its grid, so that one extends upward. The risk on that
    side is known. The projector's RankMe falls faster at higher rates, and at 1e-3 the objective collapses on its own
    ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). So how far up it reaches is open. Weight
    averaging enters the grid. Every schedule is open-ended ([L2](#l2--a-horizon-long-enough-to-differentiate)).

- *Batch size and composition.* The final choice, on the video stream, from the candidates P1.3.1's scout hands over
    ([Question 8](#question-8--batch-size-in-the-drive-and-in-the-reader)), together with how each batch is composed:
    frames from one clip, or from several clips at once ([L1](#l1--a-set-of-camera-like-streams)). The learning rate is
    re-tuned for each size, and arms are compared at matched frames seen. The frame rate is fixed at 5 per second (L1),
    so the number of clips in a batch sets how alike its frames are. More clips per batch is an open lever against
    collapse: the drives at hand point both ways ([above](#how-the-collapse-starts)).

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
    leaves the spread there unchanged ([the trials](#vicreg-as-built)). So a term in the projector reacts to a complete
    collapse, not to an encoder on its way there. To guard the encoder, a term has to act on the encoder's own features.

- *Variance alone does not see the collapse begin.* Acting on the encoder is necessary, not enough, because the collapse
    starts with one direction taking over, and that widens most features ([the read](#how-the-collapse-starts)). So
    variance and covariance are tested together, on the encoder's features. Nothing shows yet that the pair prevents the
    collapse on this arm.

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
    is active is then a cheap health signal in itself, though a late one. At half the start's spread, 1.3% of the
    features would have fired at step 1,600 of the long drive, when the encoder had lost about two thirds of its RankMe.
    It needs its statistics from the keyframe set: a batch of neighbouring frames spreads less than the start did on
    independent ones, so on the batch it fires on a healthy arm, on a share of dimensions that swings from step to step.
    The paper's fixed γ = 1 is far above what our starts have, so there the term pushes the spread up instead of
    guarding it ([the trials](#vicreg-as-built)). The covariance term has no hinge, and is never quiet.

- *Per objective.* For the SimSiam arms, variance with covariance is the first candidate, for the reason above. In the
    paper the pair cost SimSiam 0.3 points, so the rungs are read for that cost. For DINO, the terms act at the head's
    bottleneck: a covariance over its ~65k prototype outputs is infeasible. DINO normalises the bottleneck's length
    afterwards, so there the variance term could be satisfied by scale alone, which is untested. For MAE, the terms on
    the pooled encoder embedding are one form of the combined objective that MAE's second pass lists (below). There is
    no invariance term there, and the MAE loss supplies the learning signal, which is untested. The paper's projector,
    three layers of 8,192, is larger than ViT-B itself; a narrower one cost it a few points, so its width is part of the
    variant.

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
    seeds per cell, by the recipe rule above, with the collapse watch beside it. The cells run past step 2,000. At step
    1,600 of the long drive most features still spread wider than at the start, so a shorter cell would not show whether
    the variance term ever acts. A variant becomes a default only if it helps, or ties with no cost on any rung. If its
    read is a tie, it becomes that arm's alternate in P1.3.3, since collapse pressure grows with the horizon.

- *Why now.* The bands bind to the recipe. A protection adopted after P1.3.4's calibration would void it.

**MAE's second pass.** It opens MAE's arm ([P1.2.2](../P1.2/P1.2.2.md), Handover). Its one-pass baseline is the repaired
recipe's per-block profile. This substudy's plan picks which of its levers comes first:

- the longer horizon. Whether it helps MAE is open: with a probe tuned to each encoder, MAE is level from step 423 of a
    pass to its end ([P1.2.2](../P1.2/P1.2.2.md#the-confirmation-bdd-val-5-seeds));
- the learning rate and a warmup *with* the large decoder. Every lr and warmup arm in P1.2.2 used the small decoder. The
    MAE paper's scaling rule gives about 1.9e-5 at batch 32, against the 1e-4 run;
- a decoder larger than the paper's, since decoder size cuts both ways (P0.5, P1.2.2);
- the mask ratio;
- a combined objective: MAE's loss plus a joint-embedding term, such as the VICReg terms.

It is read with a fine-tune probe, since a frozen probe can understate MAE, whose features are built to be fine-tuned
(He et al. 2022, the MAE paper).

**DINO-init DINO.** P1.2's DINO-objective drives started the student from the released student, so the read encoder
drifted toward it at any rate. The fix is certified on a zero-lr drive, and P1.3.0's long drive ran with it as an
engineering check. The direct test of the objective's own gain, at a rate chosen for it, is here (P1.2 audit, A2). The
learning rate was chosen on drifting drives, so it is re-chosen. The momentum schedule is chosen here, open-ended
([L2](#l2--a-horizon-long-enough-to-differentiate)). The arm is read against B5-DINO, with the released student as a
second reference.

*Its first risk is its head* ([what P1.3.0 saw](#dinos-flat-head)). An encoder that holds under a flat target is no
evidence that the objective withstands the horizon. A slower centre has little room to help, because at step 0 the
centre is already the mean over the whole reserved pool. Two questions are open. What can give the target something to
say about these frames? And does a flat head cost the encoder anything? The first is settled here. The second is P1.4's
question, read on the referee with the collapse knobs. So this arm runs under the collapse watch above from its first
drive: on the long drive the encoder's RankMe hardly moved, so a watch on the encoder alone could have missed the head's
collapse. The entropy of the target and of the student's output is logged with it.

**Settling heads.** Every new head is settled on the frozen encoder before adapting: a larger decoder, a combined
objective, DINO's heads. In P1.1 and P1.2, the plateau took 550–757 steps (SimSiam's heads), 1,430–1,554 (MAE, 64-d
decoder) and about 2,520 (MAE, 512-d). The stop rule is Question 4's.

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

### What we already know (P1.3.3)

From [P1.3.0](P1.3.0.md#the-video-stream-and-its-controls):

- *There is enough video.* At 5 frames per second every path holds the 512,000 frames of the working target. The weather
    paths run out first, at about 0.8 million frames. The paths' dwells are placeholders until this substudy sets them.
    *Open:* whether one long sweep serves better than repeated cycles, once P1.3.2 and this substudy have their first
    numbers.

- *More frames are not more scenes.* The long drive's 512,000 frames came from 2,767 clips, against about 54,000 in
    P1.2's pass, one keyframe each. So the room to gain is an assumption. It holds if new frames of a scene are enough
    to gain from, and fails if a gain needs new scenes. Nothing measured so far says which.

- *DINO's gains may need length.* In P1.2.5 the gains of DINO's own objective built until late in the pass. That is one
    pass of keyframes, not video.

- *Room to forget is there.* The video streams leave several regimes, more than once, at a pace the design sets.

- *A health reading every 25 steps is dear on a long drive* ([the costs](P1.3.0.md#what-everything-costs)).

- *Tests to add before first use.* These breaks would go unnoticed today: a frame's time taken from its place in the
    clip, not from the clip's own record; the sun's bound at night left out; a reversed day with another dusk dwell.

### The plan for the horizon

How long must a drive run for adaptation to separate from freezing, and for forgetting to show, if they do? Each arm
runs long walk drives on every candidate stream, beside IID drives, with both of its recipes from P1.3.2, at the seed
count a first power estimate supports (at least 3 per stream and recipe). The drives run to the longest horizon the
budget allows, and at least to the working target ([L2](#l2--a-horizon-long-enough-to-differentiate)). Every prefix is a
shorter drive, so one set of drives reads every length. Every rung is read at a dense cadence, on the measurement setup
P1.3.1 settled.

**The lengths are whole cycles.** Otherwise a control cannot serve two orders of one pool, and the opening of a long
control is not a shorter one ([P1.3.0](P1.3.0.md#the-video-stream-and-its-controls)). With the present dwells:

| Streams | One cycle, frames | Lengths near the target, frames |
| -- | -- | -- |
| Fleet day, the same day reversed, and the place path | 102,400 | 512,000 (5 cycles) |
| Weather, both orders | 96,000 | 480,000 (5) or 576,000 (6) |
| Fleet day with uneven stays | 179,200 | 537,600 (3) |

**What it reads.**

- *When does adaptation beat frozen by a margin worth having?* The gain against both floors, per regime, against time
    spent in the regime and against total length. The main read takes labels from before a change only
    ([Question 2](#the-gain-test-labels-from-before-the-change)). The reads that matter most are on the regime the
    stream is in, and on regimes far from pretraining. The margin is the two-tier rule in
    [L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard), fixed before these drives. Significance alone is not
    enough: a gain worth adapting for has to be large enough to matter.
- *When does degradation show?* Walk against IID on each regime the stream has left, against time since departure, on
    every rung, labelled by the frozen label. These reads choose the horizon. They are not claims: claims are confirmed
    in P1.3.5 and P1.3.6 on fresh seeds, after the gate.
- *Loss of plasticity, a first read.* Time to pay on each newly entered regime, early in the drive against late.
- *The recipe per arm.* The two recipes compared along the whole horizon, by the recipe rule. Their difference is also a
    first map of the trade-off by learning rate: what a faster rate buys on the current regime, and what it spends on
    the regimes left behind.
- *Do more frames of the same scenes help?* The horizon counts frames, and a long stream holds few clips. So equal
    numbers of steps are compared at two frame rates, which varies the clips per frame. (A batch then spans more time
    too, so its diversity is read beside it.) On the fleet day, 512,000 frames come from 2,767 clips at 5 frames per
    second and from 5,590 at 2.5.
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

### What we already know (P1.3.4)

From [P1.3.0](P1.3.0.md), all measured on the clips and the drives at hand:

- *Two seeds share footage.* At 512,000 frames it is about 12% of the clips on the fleet day and 40% on the weather
    paths. In the scarce regimes it is 35% at dusk (48% on the fleet day that hands over at 10°) and 56% in rain at
    night ([the overlap](P1.3.0.md#the-video-stream-and-its-controls)). So there the spread between seeds is too small a
    measure of the choice of clips. *Open:* by how much.
- *Labelled clips set aside shorten the stream* ([the trade](P1.3.1.md#what-a-labelled-clip-costs-the-stream)).
- *Walk against IID needs more than five seeds,* or a stream that costs more
    ([the smallest effects](P1.3.0.md#what-todays-instruments-can-detect)). That is read on P1.2.5's one-pass drives.
- *The readers for loss of plasticity are not built.* These are weight norms and dormant units, which P1.3.5 reads. They
    can be computed from saved checkpoints, so no drive has to be repeated for them. They are built here, before the
    claims that use them are pre-registered.
- *One test to add before the power read:* the noise estimate's lower bound (`Noise.truth` in `cafl4ds/resolution.py`)
    could be dropped unnoticed.

### The gate

From [P1.1.4](../P1.1/P1.1.4.md): P1.3 reads degradation on an arm only once both hold.

1. *Its label-side panels pass the false-alarm bars on the recipe P1.3 reads.* The bands are re-fitted on P1.3's own IID
    drives: 10 calibration seeds and 5 fresh ones, named before the data. The bars are at most 2 of 15 false alarms per
    panel and at most 1 of 15 `degradation` labels. Every IID seed gets the full ladder at every read checkpoint. The
    fresh seeds stay out of the fine-tune panel's fit (P1.1 audit, G5). A check that cannot be read is flagged, never
    defaulted to a label.
1. *Its per-regime and breadth pools are sized from the power read,* and the past-regime target is pre-registered: 2
    points.

A label-free reader is not part of the gate. Arms with no passing reader are read through labels.

### The healthy null and the readers

- *Bands per arm,* on the streams, recipe and horizon P1.3 reads, at the cadence it reads. A reader is calibrated on the
    grid it will be read on: pooled drift fires more often on a dense grid ([P1.1.3](../P1.1/P1.1.3.md)).
- *The collapse watch's bands, on the three arms with a projector.* The [watch](#p132--recipes) judges a projector
    against the arm's own healthy walks, not against the IID bands: on DINO-init DINO a healthy walk itself sits far
    outside those ([P1.1.4](../P1.1/P1.1.4.md)). So its bands are fitted on walks, per arm, at P1.3's rate and on P1.3's
    streams. The evidence so far is on DINO's objective. Read post hoc against healthy bands, the projector's signals
    called both of P1.2.5's forced-collapse switches early and stayed mostly quiet on healthy drives. The backbone
    followed later, on one switch only ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). Those
    bands hold only at 9e-5, rest on six walks, and carry the walk's order. *Open:* what certifies a walk as healthy at
    the full horizon, since the one long walk on DINO-init SimSiam collapsed. The projector leaving its band before the
    backbone is a lead for P1.6.
- *The pre-registered label-free readers.* MAE's middle-block panel (blocks 4–11, from P1.1.3) and DINO-init DINO's
    middle panel are scored out of sample on P1.3's drives (P1.1 audit, B1 and C1). Their injected-damage screen is
    re-run on P1.3's own drives, since the recipe and horizon changed. Every damage screen carries a specificity arm, a
    large weight change with no information loss ([P1.1.2](../P1.1/P1.1.2.md)). No re-init tried as a control survived:
    the top 4 blocks on DINO-init SimSiam and the top 2 on MAE-init JE and MAE failed the referee, and on DINO-init DINO
    the top 4 already failed the pilot. The next candidate is re-init of the top block alone
    ([P1.1.4](../P1.1/P1.1.4.md)). Their sensitivity to natural loss needs P1.3.6's positive controls.

### The power read

P1.3's pools and seed counts come from the referee's power, and P1.3.1 changed it. So P1.1.4 Part 4 is re-run on the
settled referee: per slice, rung and task (or composite), the minimum detectable past-regime loss at α = 0.05 (Holm) and
80% power, and the pool and seed count each needs to reach the targets. Additions over P1.1.4's version:

- *At the full horizon.* The spread comes from P1.3.3's drives at the horizon actually run, not from one-pass corpora. A
    random-walk-like spread grows with the horizon.
- *Per stream.* Seeds are counted per stream, and the claims say whether they hold per stream or across the set. Two
    seeds are not two free draws of clips ([above](#what-we-already-know-p134)). So in the scarce regimes the spread
    between seeds is too small a measure of chance, and a claim there says so.
- *The targets.* P1.1.4 fixed three. With 25 fits at a regularization of each encoder's own, the reads they lean on add
    the linear rung to the second and leave part of the third open ([P1.1.4](../P1.1/P1.1.4.md#handover)).
    - *Decision 1: past-regime losses at 2 points, with what 1 point would take also reported.* Two points is the least
        P1.3 counts as a gain worth adapting for ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)), so a
        loss of that size undoes one. On the two SimSiam arms the linear rung resolves less than that on both slices,
        1.0–1.4 points by day and 1.6–1.9 at dawn/dusk. P1.2's clear linear gains are smaller still, 0.8 to 1.7 points. So
        a loss the size of those gains can stay under the target.
    - *Decision 2: per weather regime, the averaged linear rung and the 100-shot fine-tune at 10 seeds, only in cells
        where 2 points is reachable; kNN and the other cells are descriptive.* On the two SimSiam arms the linear rung
        reaches 2 points in 17 of 20 such cells, the 100-shot fine-tune in 16. So the two are read as a pair, the linear
        rung with 25 fits averaged and each encoder at its own C. Each covers what the other misses. The linear rung is
        the sharper on injected damage. The 100-shot saw the long drive's collapse more clearly, and only a fine-tune sees
        a loss of trainability.
    - *Decision 3: breadth at 1 point, on a pool reserved from the stream; bus is read at 2 points or descriptively.* On
        P1.2.5's panel at 10 seeds, three tasks need 1.0–4.4 times val's pool, and bus at least 15 times. Of that panel
        only the large vehicle has room to gain on the all-conditions test
        ([Question 2](#question-2--which-tasks-the-referee-reads-per-arm)), and it needs at most 2.0 times. So breadth is
        read on tasks with room, and its pool is sized again on those. *Open:* which tasks they are, and whether breadth
        still needs a reservation of its own.
- *Gains near one point.* P1.2's clear linear gains are 0.8 to 1.7 points on the gate tasks, against an arm's own frozen
    start. Its five seeds and val pool call a gain from about 1 to 1.5 points up, and from about 3 on bus
    ([P1.2.5](../P1.2/P1.2.5.md#the-protections-ablation-and-every-rung-at-every-checkpoint-g)). So the gain reads are
    sized to detect about 1 point. The bar for a gain worth having stays higher, at 2 points or the MDD
    ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). The two do different jobs. With this sizing, a gain
    of P1.2's size is called real and too small, not missed.
- *The loss's shape.* Power depends on when and how a loss appears: sustained, in the last quarter, or at the final
    reading alone ([P1.1.0](../P1.1/P1.1.0.md)). Natural forgetting builds slowly and sits on past regimes, while
    injected damage is sudden and diffuse. So the simulation injects a gradual, late, regime-local loss, shaped by what
    P1.3.3 saw.
- *The current regime too.* The tracking question reads a gain on the regime the stream is in. In P1.2.1 its subsets had
    intervals of ±2–4 points on the linear probe and up to ±10 on the other rungs, so tracking is sized as well.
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
this way, so its detail doc states why, where it first names them: P1.2.5's bootstrap families of 148 and 288 reads
could pass nothing, whatever the data ([Phase 1's rule](../index.md#methodology)).

- *What "adapting beats freezing" means.* P1.2's gate judged JE on information (its linear rung) and MAE on trainability
    (its 100-shot fine-tune). One definition is fixed across arms: information, geometry, trainability, or a stated
    combination, such as information up with no trainability lost ([P1.2.1](../P1.2/P1.2.1.md)). The main read takes
    labels from before a change, the same for the frozen and the adapted encoder
    ([Question 2](#the-gain-test-labels-from-before-the-change)). The claim needs the margin worth adapting for, and
    says which tier it reaches ([L3](#l3--seeds-streams-pairing-and-statistics-as-a-standard)). It is the rule P1.3.3
    used.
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

- **Leg (a), re-established.** Does each arm beat its two floors by the stated margin, on P1.3's setup? On DINO's
    weights this is the test of P1.2's two leads, on fresh seeds. Every encoder, frozen and adapted, is read at its best
    readout, a layer or the class token, by [Question 6](#question-6--the-readout-layer-the-token-and-the-floors)'s
    rule. The main read fits the head on labels from before each stream's change
    ([Question 2](#the-gain-test-labels-from-before-the-change)); the all-conditions read must not lose. Every rung is
    read at every checkpoint, so the time-to-payoff curve covers the whole horizon.
- **Tracking.** While the stream is in a regime, does the arm gain on that regime against frozen, most of all on regimes
    far from its pretraining? The labels follow the main read's rule.
- **Loss of plasticity.** Over the long horizon, does the speed of adapting to a newly entered regime decay? Read with
    dormant-unit and weight-norm diagnostics (Dohare et al. 2024). The weight norms also test whether `trainability` is
    a weight-scale effect (Question 3).
- **MAE's horizon.** Does MAE pass its frozen start with more training?
- **Continuing against adapting once** (a pre-registered ablation; P1.2 audit, D1). P1.2's gains from adapting on
    in-domain data are narrow, and on a fixed domain they equal one offline adaptation. Frozen copies of a drive's
    checkpoints serve as the arms that adapt once, or a few times on a refresh schedule, each run into the rest of the
    stream beside the drive that keeps learning. They are read on the regime the stream is in and on the regimes it has
    left, at every rung. The schedule and the split are fixed in advance. Stopping earlier also trains for less, which
    alone favours the earlier checkpoint on kNN, so the contrast is matched in steps or in schedule
    ([P1.2.5](../P1.2/P1.2.5.md)). P1.2's read is exploratory. It covers seven drives, and DINO-init DINO is not among
    them. On the linear rung, continuing into night gained nothing there on any of them, at about ±1.2–1.5 points. On
    the 10-shot rung it gained on one recipe, DINO-init SimSiam at 9e-5.
- **The use-everything reference.** An offline, multi-epoch drive on all of a stream's frames, IID: the ceiling the
    project plan asks for early (B0, [experiments](../../../project-plan/experiments.md)). It frames how much of that
    ceiling continual learning reaches.
- **Attribution under P1.3's recipes.** Does driving data help more than generic photos? P1.2 leaves it open. On scene,
    driving frames do no better. On traffic light they read up to about a point better, and whether that edge clears the
    bar changes with the recipe and with the layer each encoder is read at ([P1.2.5](../P1.2/P1.2.5.md#attribution-d)).
    DINO-init DINO, P1.2's best-supported lead on a strong start, never had a generic-photo control. So the off-domain
    controls are re-run, not optional, and they cover DINO-init DINO. Until its controls are read, any gain it shows
    counts as a gain from adapting, and says nothing about driving data. On the SimSiam arms the controls also test the
    switch of objective, which could produce a gain on any images. The controls run under P1.3's recipes, at ≥5 seeds
    and enough of them to resolve about one point, matched in unique images at the long horizon, read by Question 6's
    rule. They use a tighter off-domain filter, since P1.2's COCO and Places365 controls kept some street content (P1.2
    audit, B9). Off-domain images have no video order, so the controls compare against the IID drive, not the walk.
- **Driving content, or distance from ImageNet?** (an ablation, from P1.2.4). On P1.2.1's recipe, BDD drives read about
    a point above matched off-domain drives on traffic light: clearly above everyday photos (COCO), just short of the
    bar above scene photos (Places365). On scene they read no better, and no drive gains there against the frozen start.
    P1.2.5's drives show an edge of the same size or smaller. An edge of about a point, on one task, may be too small to
    split between two causes. So whether this ablation is worth its drives is open until P1.3's own controls show the
    size of the edge. BDD may help more because it is driving data, or because it is newer to an ImageNet-pretrained
    encoder. Why it matters: in the second case, a deployment could adapt once, offline, on any data far enough from
    ImageNet, and skip its own stream. P1.2.4's yardstick, MAE reconstruction error, cannot separate the two, because it
    mostly tracks image contrast ([P1.2.4, A4](../P1.2/P1.2.4.md#the-novelty-measurement-a4)). So the ablation uses a
    design that needs no yardstick: a drive on daytime BDD frames only. They carry driving content, and they read less
    novel than COCO under every version of the yardstick. If they recover BDD's edge, novelty does not explain it. Video
    frames lift the limit of 29k daytime keyframes, so the drive can match the others in length. It has no night frames,
    so its night task is confounded, and is read descriptively.
- **Pre-registered hypotheses, gain side** ([P1.2.5](../P1.2/P1.2.5.md)): DINO-init SimSiam's 10-shot gain on night at
    9e-5, from continuing and from one refresh; freezing early beating continuing on pooled scene kNN; DINO-init DINO's
    large-vehicle gain at night with labels from the day; and its scene gain read on the class token. The first was
    found at a rate that collapses on a long drive ([the long drive](#what-we-already-know-p132)), so whether it carries
    to the rate P1.3.2 chooses is open. No linear gain by object size is listed, because none survives a correction.

**A conditional ablation: the MAE ceiling test** (from P1.2.3). It runs only if MAE still does not pass its frozen start
over the long horizon. MAE starts from a shrunk start, P1.5's shrink-and-perturb dial, and is read against its own
frozen start and against B5. If it gains against its own start, its no-gain at full strength is a ceiling, not an
inability to adapt.

## P1.3.6 — Forgetting and the cost of correlation

`[new runs + analysis]` *Reads P1.3.5's drives. Adds the positive controls as branches.*

The stability side, and the exit gate's leg (b).

- **Forgetting on DINO-init SimSiam, MAE-init JE and DINO-init DINO.** Past-regime loss per slice, on every stream and
    every regime it leaves behind, at every checkpoint, on every rung of the readout ladder, on the task panel P1.3.1
    chose. It is judged on the referee: P1.1.4's label, its words and its rules, is applied to the ladder on val,
    against the arm's healthy IID bands. [P1.2.5](../P1.2/P1.2.5.md#walk-against-iid-secondary) reads the label on the
    referee too, with plain intervals, since it had no bands. It reads `degradation` when the linear rung drops, or kNN
    drops with a fine-tune rung beside it; `geometry` for kNN alone; `trainability` for a fine-tune drop alone. The same
    label on the in-drive canary is the live alarm, not the judge. The two can differ on one walk. The canary says
    `movement` when only the label-free signals fired, and the referee can read a kNN drop on the same walk and say
    `geometry`. On DINO-init DINO, a flat read late in a drive counts as "no forgetting" only while its encoder still
    moves ([above](#what-p13-asks)).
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
- **Pre-registered hypotheses, loss side** ([P1.2.5](../P1.2/P1.2.5.md)): the walk costs scene kNN against IID (clear of
    zero on four of seven drives in P1.2.5, one-sided q = 0.054 after the correction; on one of the four, the protected
    MAE-init JE, the cost shrinks from −1.9 to −0.9 points (−2.2, +0.4) once P1.1.4's ten shuffled drives join P1.2.5's
    five); scene kNN erodes on the regime windows; within a drive kNN gives way most, the fine-tunes next, and scene
    linear by about a point; and SimSiam's objective on DINO's weights loses on large buses, on the linear probe against
    the frozen start. *Open:* whether DINO-init SimSiam's gain at 3e-5, a lead from P1.2.5, is pre-registered beside
    them. P1.3.2 chooses the rate again, so 3e-5 itself may not run.
- **Learning rate as confound and lever.** At lr 1e-4 the walk cost JE twice the canary loss IID did. That is a weak
    lead ([P1.1.1](../P1.1/P1.1.1.md#a-higher-learning-rate-costs-the-walk-more-canary-accuracy)). The walk-specific
    excess rests on 1 of 3 seeds. And it is read at C = 1 only: on the IID control, the higher rate shows no clear loss
    at a C of each encoder's own. So whether the walk loses information is open. A clean test sets the rate from the
    drive's start, never switching mid-drive, and reads saved encoders at a C of their own. P1.3.3's two recipes per arm
    give the first read. The adverse-schedule test the project plan names for a false negative (no replay, long horizon,
    adverse schedule; [risks](../../../project-plan/risks.md)) runs here if the main drives show no forgetting.

## What P1.3 provides to later work

P1.3 itself depends on none of P1.4–P1.6. Its drives provide:

- checkpoints at a steady cadence, with per-block features: P1.6's walk-referenced JE reader is built on them;
- optimizer and RNG state: P1.4's collapse ablation branches from them;
- the collapse watch's record, and the evidence P1.4 starts from ([its design notes](../P1.4/design.md));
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
    baseline a filter would steer. Before a filter runs, a test has to show that it is read on the batch *after* the
    filter.

## Beyond P1.3: the filter as a learning controller

A hypothesis for Phases 2 and 3, recorded here because P1.3's runs supply its first evidence. Phase 1 does not build it.

**The idea.** The project's filter decides which frames the backbone learns from: it controls the diet. The idea gives
it a wider remit, as a learning controller. It would also decide how hard the backbone learns from what it is fed: the
learning rate, and the strength of the protections (weight decay, layer-wise decay, the VICReg terms' weight). It would
set them live, from what the health monitor reads.

**Where it comes from.** P1.2.5 raised it as a hypothesis. There, the learning rate and the protections clearly set what
a drive spends: geometry, trainability and linear information all fall faster when they are loosened. A controller with
both knobs could steer that, given the situation. Whether loosening also buys anything on a newly entered regime is the
open half. The evidence is exploratory and rests on one arm and one rung, DINO-init SimSiam's 10-shot gain on night
frames. At 9e-5 it comes from continuing and from one refresh after the shift, at 3e-5 from the refresh only. All three
reads survive a correction for the many windows read, the one at 3e-5 just. On the linear rung no drive gained there
([P1.2.5, Handover](../P1.2/P1.2.5.md#handover--what-p13-inherits)). Concurrent student work on the project proposes a
concrete form: reinforcement learning (RL) that sets the learning rate in real time, comparing SAC and PPO.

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

- *Collapse.* P1.4 reads it, partly off P1.3's runs, with the collapse knobs as branches from P1.3's saved drives and
    the VICReg variant as a contrast. P1.3 keeps the [collapse watch](#p132--recipes) on the arms with a projector, and
    scores the canary on collapse as a check of the canary, not as the judge.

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
| Read every encoder at a layer chosen by one out-of-sample rule, the class token among the candidates | P1.2 audit B1; P1.2.5 | Q6 |
| Read every linear probe at a regularization of its encoder's own | P1.2.5; P1.3.0 audit A2 | [P1.3.0](P1.3.0.md#the-probes-regularization), L3 |
| A test on which freezing can fail: labels from before a change | P1.2.5 | Q2, P1.3.5 |
| Evidence for the selection filter's layer; kNN at output and chosen layers | P1.2 audit B1; P1.2.2 | Q6; Phase 2's coupling test |
| Tens of label draws per fine-tune rung, draw-aware | P1.2 audit A3 | Q3 |
| A fine-tune learning rate for each side | P1.2.5 | Q3 |
| Fine-tune the IID drives too | P1.2 audit C1 | The gate |
| Fidelity to the reference before the first read | P1.2 audit A5; P1.2.5 | P1.3.2 |
| The audit's fix flags on | P1.2 audit A3, A5 | P1.3.0 |
| DINO-init DINO without its drift, lr re-chosen | P1.2 audit A2 | P1.3.2 |
| Who decides where two tests disagree | P1.2 audit E2 | L3 |
| Continuing against adapting once | P1.2 audit D1; P1.2.5 F3 | P1.3.5 |
| A tighter off-domain filter; attribution under P1.3's recipe | P1.2 audit B9; P1.2.4; P1.2.5 | P1.3.5 |
| A generic-photo control for DINO-init DINO | P1.2.5 | P1.3.5 |
| Resample the probes' fit subsample; grid edges | P1.2 audit A4 | Q1, Q3, L3 |
| Driving content or distance from ImageNet | P1.2.4 | P1.3.5 |
| What the loss gate selects | P1.2.4 | Phase 2's coupling test |
| The scale caveat | P1.2.4 | L1 |
| A selection set that resolves ~1 point | P1.2.5 | P1.3.2 |
| Gains near one point; breadth on tasks with room | P1.2.5 | P1.3.4 |
| Variance with covariance, past step 2,000; the top direction's share; more clips per batch | P1.3.0 audit [B2, E2, C2](#audit-points-from-p130-p132) | P1.3.2 |
| DINO's head collapses while its encoder holds | P1.3.0 audit [B3](#audit-points-from-p130-p132) | P1.3.2 |
| A camera-like stream; forgetting on more than one regime | P1.2.5 | L1 |
| Collapse called at the projector, with the backbone read beside it | P1.1.1; P1.1.4 (Decision 5); P1.2.5 | P1.3.2, P1.3.4 |
| DINO-objective healthy bands at P1.3's rate | P1.2.5 | P1.3.4 |
| Leads as pre-registered hypotheses | P1.2.5 | P1.3.4–P1.3.6 |
| A second controller knob | P1.2.5 | Beyond P1.3 |
| MAE's second pass | P1.2.2 | P1.3.2 |
| One definition of "adapting beats freezing" | P1.2.1 | The claims |
| The MAE ceiling test | P1.2.3 | P1.3.5 (conditional) |
| The gate: bands at 10 + 5 seeds, pools from the power read | P1.1.4 | The gate |
| Decisions 1–3: the targets, and what is open in the third | P1.1.4 | The power read |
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

- *Choosing on one seed.* For DINO-init SimSiam, one seed put 3e-5 above 9e-5 by 1.3 points, and three seeds put it 0.6
    below. The selection set could resolve neither gap. On val, 3e-5 reads no worse on scene and better on traffic light
    ([P1.2.5](../P1.2/P1.2.5.md)).
- *Choosing a recipe on the linear rung alone.* It spends kNN and fine-tuning unseen ([P1.2.5](../P1.2/P1.2.5.md)).
- *One fixed regularization for every encoder's linear probe.* It favours the adapted encoder. It can hide a collapse
    ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)), or show a past-regime loss that a C of
    each encoder's own does not ([P1.3.1](P1.3.1.md#result-the-natural-loss)).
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
- *Canary power injected from step 0.* Seeds coincide at the start, which flatters power: up to twofold on three arms,
    more on DINO-init DINO (P1.1 audit, G3).
- *Re-init of the top 4 blocks as a specificity control, or of the top 2 where 4 failed the pilot.* None survived on any
    arm ([P1.1.4](../P1.1/P1.1.4.md)).
- *IID-referenced label-free readers on JE.* The healthy walk already leaves the IID bands, on DINO-init SimSiam as far
    as damage does ([P1.1.4](../P1.1/P1.1.4.md)).
- *Readers that read the lever, not the information.* Procrustes, intrinsic dimension, cosine drift, uniformity, RankMe
    and loss track weight change, not information loss ([P1.1.2](../P1.1/P1.1.2.md)). As readers of *collapse*, the
    projector's RankMe and uniformity stay, with the encoder's RankMe beside them
    ([the collapse watch](#p132--recipes)).
- *Output CKA drift read on past strata, or against a walk-calibrated null.* No better than pooled, or swallows the
    damage ([P1.1.3](../P1.1/P1.1.3.md)).
- *Wells stopped on the SSL loss plateau, or a competence stop on kNN alone* ([P1.1.0](../P1.1/P1.1.0.md)).
- *The canary as collapse arbiter.* A 3-class canary, its linear read at C = 1, barely sees a large projector collapse
    ([P1.1.1](../P1.1/P1.1.1.md)). The projector calls collapse, and the referee says what it costs.
- *The backbone alone as the collapse watch.* On DINO's objective it followed the projector late on one switch, and
    never on the other ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)).
- *MAE reconstruction error as a novelty yardstick.* It tracks image contrast ([P1.2.4](../P1.2/P1.2.4.md)).
- *From-scratch starts.* Their frozen floor is a random network that any training beats, and the tiny from-scratch ViT
    could not learn the canary ([P1.1.0](../P1.1/P1.1.0.md), [P1.2.0](../P1.2/P1.2.0.md)).

## Decisions this design needs

Each carries a recommendation. Only the work that depends on a decision waits for it.

1. *The compute budget, and the campaign's scope.* Settled last, on P1.3.0's
    [running times](P1.3.0.md#what-everything-costs). A tenfold horizon makes a drive 2.9 card-hours on DINO-init
    SimSiam and 5.2 on DINO-init DINO at 224 px. The ladder at a dense cadence with tens of label draws may cost more
    than the drives. The guiding rule: strong, definite results first. A coarse pilot that chooses badly costs more
    than a campaign at full resolution, so P1.3.3's drives run at full resolution and are reused.
1. *How many streams, and which share a pool.* Settled with the budget. Recommended: three or four streams, most of them
    different orders of one shared pool, so that their IID controls are shared.
1. *The gain test, per stream.* Settled ([Question 2](#the-gain-test-labels-from-before-the-change)): the stream's first
    change of light carries the claim, a win is at least max(2, ε) on one of four tasks with no clear loss, and about
    9,000 more labelled clips are set aside for it. Weather and place are described only.
1. *How P1.3's ideas sit in the project plan.* Six decisions, needed before P1.3.2 starts: whether the learning
    controller counts under N-E; whether N-E cites test-time adaptation as its closest prior work; how VICReg appears;
    how strictly the drift rule reads; whether from-scratch stays the primary start; and whether the plan's stale
    statements are updated in one change. Recommended: yes to the first two; VICReg as recipe work, not a contribution;
    a drift rule that allows supporting work; from-scratch as one level of P1.5; and one change for the stale
    statements, once the other five are settled.

## Artifacts

None yet. Each substudy lists its own.
