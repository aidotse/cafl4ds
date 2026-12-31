# P1.3 — stability and plasticity on longer, more realistic streams

Study-level summary of the P1.3 group. [P1.3.0](P1.3.0-summary.md) builds the testbed and sets the standard the others
work by, and [P1.3.1](P1.3.1-summary.md) sharpens the measurements. Recipes, the horizon, the gate, adaptation and
forgetting follow (P1.3.2 to P1.3.6). The plan for all of them is in the [design notes](design.md).

## The value proposition

A camera that keeps learning faces a trade-off. It should gain from what it sees now, without losing what it learned
before. P1.3 measures both sides on the same drives.

P1.2 showed that learning online can beat a frozen model, but the gains were small and the stream was short. Models can
forget: one that switched to a second dataset lost part of the first (P1.1). But a loss caused by the driving stream
itself could not be established. So P1.3 changes the setup before it asks again:

- **Streams that look like a camera.** Real driving video replaces shuffled-together still images. Several streams visit
    different conditions in different orders.
- **Drives long enough to differentiate.** About ten times as many frames as in P1.2, with none repeated. They come from
    far fewer videos, so that they leave more room to gain is still an assumption.
- **Instruments that can see the effect.** Before any claim, we measure the smallest effect each instrument detects.

Why it matters: if a camera's stream costs the model nothing, there is nothing for a monitor to guard. If it costs
something, P1.3 says where, how much, and after how long.

## Results

- **The testbed stands on certified ground.** The new software image reproduces P1.2's findings, and a drive that does
    not learn returns its starting model exactly.

- **There is one way of working.** What a stream and a long drive are, how a model is read, and how a difference is
    judged are fixed once, for every study that follows. The rules were checked one by one, and are still to be run
    together.

- **The limits of our instruments are known.** A gain is blurred mostly by the luck of a single test fit, so repeating
    the test sharpens it, without new labels or new drives. Rare conditions still need more labelled images. The cost of
    a correlated stream needs more repeats and more seeds: at P1.2's size, five were too few to see it.

- **The video streams are built.** They cover a day in blocks of light and abrupt changes of weather, with matched
    shuffled controls and labelled images kept apart from the training footage.

- **The labelled test can be made sharper at no cost in training.** It rests on a small classifier, fitted on a sample
    of labelled images. Averaging over many samples instead of one lets it detect clearly smaller effects.

- **The testbed runs at full length, and one old recipe does not.** On a first long drive, one model collapsed with the
    recipe carried over from P1.2, and became much worse at learning from labelled examples. On the same images in
    shuffled order it declined too, more slowly. One run in each order gives a lead, not an answer. So the recipes are
    settled before the long drives, with collapse watched from the start
    ([what we know so far](design.md#what-we-already-know-p132)).

No result on gains or forgetting exists yet: those come with the long drives.

## The one-line takeaway

P1.3 first makes sure it can see the effects it is looking for. The testbed is ready; the yardstick is being sharpened,
and the recipes must be made to last before the long drives.
