# Collapse dynamics — design notes (P1.4)

[P1.4](../index.md) asks whether a correlated stream collapses a joint-embedding model. It is not split into substudies
yet, and its plan is not written. This page holds what earlier work hands to it.

## What we already know

P1.3.0 ran three long drives to test its machinery. One of the models collapsed on its own, with no fault injected. The
tables are in [P1.3's design notes](../P1.3/design.md#what-we-already-know-p132), because P1.3.2 has to find a recipe
that lasts. What matters for P1.4:

- **A natural collapse exists, and it is damage.** On 512,000 frames of driving video, at the recipe P1.2.5 chose,
    DINO-init SimSiam's encoder went from about 276 directions in use to 2.4. On scene, kNN fell by 16 points, the
    linear rung by 3 and the 100-shot fine-tune by 20. *Strength:* it happened, on one seed of one arm. *Open:* how
    often it happens. This arm and recipe are P1.4's main candidate.
- **The stream's order may add to it.** The same frames shuffled end at 12.6 directions, and lose 8 points on the
    100-shot fine-tune on scene. On traffic light's 10-shot rung the shuffled drive loses more than the walk.
    *Strength:* a lead, because there is one drive per order, and two single drives are never compared. *Open:* how much
    of the damage belongs to the stream. That takes several seeds of each order, at about 3 hours for a walk and 5 for a
    shuffled drive. It also takes a contrast that separates what one batch holds from the order of the conditions.
- **The recipe carries part of it.** The shuffled drives decline too, at either length. P1.2.5's drives show the start
    of the decline within one pass of still images, on the walk and shuffled, and more slowly at lower learning rates.
    *Strength:* a result for one pass, on three to five seeds per recipe. It shows a decline, not a collapse.
- **A head can collapse while its encoder holds.** On DINO-init DINO's long drive the head went flat within 800 steps,
    and the encoder kept its directions (276 at the start, 249 at the end). *Strength:* one seed, at a ninth of the
    arm's own rate. *Open:* what a flat head costs the encoder. P1.4 reads it on the referee, with its collapse knobs.
- **A label-free signal follows the collapse early.** RankMe falls from the first thousand steps. *Strength:* one drive.
    *Open:* whether a monitor could call it in time. On DINO-init SimSiam and MAE-init JE a healthy drive also moves the
    label-free signals, and none passed [P1.1.4](../P1.1/P1.1.4.md)'s screen.
- **One case has no name yet: the encoder's RankMe falls while the projector's is level.** By the
    [phase's method](../index.md#methodology) the projector calls a collapse, so this case goes uncalled. It happens: on
    P1.1.1's collapse dial the encoder fell first
    ([P1.1.1](../P1.1/P1.1.1.md#projector-compression-and-forced-collapse-part-on-the-backbone-on-one-knob)). *Open:*
    what to call it. P1.4 fixes that before it reads a drive.

## Audit point from P1.3.0

[P1.3.0's audit](../P1.3/P1.3.0-audit.md) left one point to P1.4, and it closes with P1.4's audit. "The page" is
P1.3.0's detail doc as the audit read it.

- **D1 — The collapse rests on one drive, and its cause is open.**

    - **Issue.** The page says so, and does not over-read it. The gap remains: no second seed, and no shuffled twin at
        that length. P1.4 and the exit gate need the twin, since only it can show whether the *stream* is to blame.

    - **Remediation.** `[new runs]` The shuffled twin, at the same seed: done,
        [under P1.3.2](../P1.3/design.md#the-collapse-of-dino-init-simsiam). *Left:* more seeds of both orders, at about 3
        h for a walk and 5 h for a shuffled drive.

    - **Conclusion.** *Open.*
