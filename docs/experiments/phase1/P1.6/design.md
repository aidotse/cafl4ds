# Health-monitor track — design notes (P1.6)

Working notes for [P1.6](../index.md), the health-monitor track. They are a brainstorm, not a design. They collect what
the study must weigh before it is broken into sub-studies. The track's three deliverables stay as the
[Phase 1 overview](../index.md) states them: the walk-referenced JE reader, a specificity anchor for the passing readers
of MAE and DINO-init DINO, and lead time. This note adds a fourth problem that sits under all three.

## The problem: every reference so far needs the stream in advance

- A degradation reader is only as good as its reference: the healthy behaviour a reading is compared against. Every
    reference Phase 1 has used is built from runs on the same frames as the drive being read.
- **The null bands** ([P1.1.1](../P1.1/P1.1.1.md), the single-trajectory rule). One drive is read without an ensemble,
    but against bands fitted on healthy IID drives over the same frames, at matched checkpoints. They answer "is this
    drive worse than a healthy run on this exact data?" A deployed monitor has no shuffled control of frames that have
    not arrived yet.
- **The twin** ([P1.1.1](../P1.1/P1.1.1.md), [P1.1.4](../P1.1/P1.1.4.md)). An undamaged copy of a damaged branch. It is
    experimental scaffolding: it sizes the damage the bands should catch, and absorbs the optimizer-restart jolt. It is
    not part of any rule a monitor could apply.
- **The walk-referenced reader, as currently worded** (deliverable 1). "Healthy walks at matched steps" has the same
    problem as the IID bands: it needs healthy walks over the same stream. Only its second option, the drive's own path,
    needs no foreknowledge.
- So the question for deployment is not only "which reader" but "against what". A reader that passes P1.1's screen
    against same-stream bands has not yet shown it can work on a stream nobody has run before.

## Why it bites

- **The walk already breaks the IID reference on our own streams.** On the JE arms, DINO-init SimSiam and MAE-init JE, a
    healthy correlated walk already leaves the IID bands. On DINO-init SimSiam it goes as far as injected damage does.
    On MAE-init JE the damage goes further: per-block CKA drift peaks at *z* 10.2–10.4 on the five healthy walks, and
    starts at 12.0–22.4 on the 12 damaged branches. So a threshold set on walks could tell the two apart there, a lead
    for deliverable 1 that was read after the fact ([P1.1.4](../P1.1/P1.1.4.md), Parts 2 and 3). Deployment is one step
    further: no IID control exists at all.
- **The bands are tied to the recipe.** The healthy spread depends more on the learning rate than on the starting model,
    so P1.1.4's bands are certified for the handover recipes only, and a retuned recipe has its bands re-fitted.
- **In deployment the stream's regimes, order and length are unknown.** A stream entering a new regime should move the
    instruments. That is healthy adaptation, and a reference must expect it rather than fire on it.
- **Drift levels always grow.** Drift behaves like a random walk (lag-1 autocorrelation ~0.98,
    [P1.1.1](../P1.1/P1.1.1.md)), so its level alone cannot be compared across drives of different lengths or histories.

## What partly escapes it

- **The label side is less exposed, but not free.** The canary and the referee read fixed held-out sets, so the frames
    they are scored on do not depend on the stream. Their healthy movement still does: the canary's bands are fitted on
    the same frames as the drive. Whether label-side bands transfer to a new stream is untested.
- **The deployable form must be label-free** (P1.6's motivation). A small labelled set held on the federated server
    might still be a fallback alarm. Whether that is allowed is a project decision, not a P1.6 one.

## Directions to weigh

None is ranked yet. Each would be screened by P1.1's method (injected damage of known size beside an undamaged twin,
bars fixed in advance, judged on the referee) plus the transfer test below.

1. **Read the drive against its own past, as changes.**
    - Watch increments, not levels: a CUSUM or change-point test against the drive's recent baseline, which turns the
        random-walk drift into something comparable.
    - Calibrate its false-alarm rate on many healthy walks, not on IID shuffles.
    - This is deliverable 1's "own path" option made concrete.
    - Risks: slow damage may look like healthy drift, and a regime change or an optimizer restart looks like a jolt
        ([P1.1.3](../P1.1/P1.1.3.md): on MAE the restart jolt lasts 1–2 readings, though on two of six twins the alarm
        still fires at the third or fourth).
1. **Index the bands on what the monitor knows at runtime.**
    - Instead of "checkpoint k on this stream": the step count, the learning-rate schedule, the frames seen, and the
        novelty of the incoming batch (how far the new frames' features sit from the recent past).
    - A walk entering a new regime is then expected to move, in proportion to how new the regime is.
    - P1.1.4's finding that the learning rate sets most of the healthy spread supports a recipe index.
    - Risk: needs many streams to fit, and damage that coincides with a novel regime is excused as adaptation.
1. **Build the counterfactual live.**
    - A shadow model trained on a reservoir buffer, a roughly shuffled sample of the stream so far. Comparing the live
        model to the shadow recreates the walk-vs-IID contrast with no foreknowledge.
    - Cost: roughly double the training compute. That fits the federated server more easily than the clients.
    - Questions: how far a reservoir sample is from the true IID control, and whether the shadow shares the damage when
        the damage does not come from correlation (a bad update, a corrupted client).
1. **Use the frozen start as an anchor.**
    - Free and always available; P1.3's referee already compares against it.
    - It cannot tell healthy adaptation from damage by itself, since both move away from it.
    - Paired with direction 1 or 2, it gives a fixed zero point: how far from the start a drive is, against how far a
        healthy drive with this recipe and this novelty would be.

## The test that would earn a deployable reader

- **Transfer.** Fit the reference on some streams and score streams it never saw. A reader passes only if it holds its
    false-alarm bar and its sensitivity there.
- Held-out streams can differ by order, by seed, or by leaving a regime out (time of day, weather, and cities if BDD's
    metadata supports a split).
- This is a stricter bar than P1.1.1's out-of-sample test, where the fresh seeds still drive the same frames.

## Open questions

- **What data can fit across streams?** P1.3 runs its drives on a small set of streams that differ in the regimes they
    cover and the order they visit them, and one of them can be held out for this test
    ([P1.3's design notes](../P1.3/design.md#l1--a-set-of-camera-like-streams)). Whether P1.6 needs more streams than
    that, or can build its own from P1.3's checkpoints, is settled before P1.3's drives are fixed.
- **Which instruments carry over?** Per-block CKA drift is deliverable 1's first candidate. Directions 1 and 2 may
    favour different instruments.
- **Where does the monitor sit in the federated loop?** Per client or on the aggregated model. This is a Phase 2 and 3
    question, but it decides which direction is affordable.
