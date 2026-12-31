# P1.2 — does a backbone that keeps learning beat one left frozen?

Study-level summary of the P1.2 group, which has to earn the project the right to *continue* training:
[P1.2.0](P1.2.0-summary.md) the readout tools, [P1.2.1](P1.2.1-summary.md) the gate read, [P1.2.2](P1.2.2-summary.md)
the MAE recipe diagnosis, [P1.2.4](P1.2.4-summary.md) attribution and widening, [P1.2.5](P1.2.5-summary.md) strong
starts, the payoff curve and a wider task panel. The lightly pretrained start (P1.2.3) is covered by P1.5's init sweep,
and its MAE question by P1.3. Detail lives in the substudy distillates linked here and, one level down, in the detail
docs beside it (`P1.2.{0,1,2,4,5}.md`). The study was peer-reviewed in its [audit](audit.md).

## The value proposition

The project assumes that a backbone living on a data stream should keep learning from it. Everything else it builds —
the selection filter, the health monitor, the controller that re-aims selection — exists to make that learning safe. So
the first question is blunt: does continued self-supervised training on the stream beat freezing a good off-the-shelf
encoder? If not, a deployment should freeze and skip the loop, and the project reframes to *selection for efficiency*.
This is the first of the Phase-1 exit gate's two tests.

The test is built to be fair. Adapted and frozen encoders start from identical weights. The encoder trains on a
correlated "walk" through driving conditions (day, rain, dusk, night), as a car's camera sees them. It is scored on
evaluation frames it never trained on, at several label budgets. Those frames share the training frames' distribution,
so the domain is new but fixed. A "gain" is always a difference against a frozen encoder, the *floor*: mainly the
model's own start, and also the best frozen encoder available, so that a weak start cannot flatter the result. The gates
read every encoder at its output. A deployment that freezes can read whichever inner layer works best, though, so each
side is also read at its best layer. And the gain must not come more cheaply, from a one-off adaptation on generic
images.

The main read is a linear probe, a simple classifier on frozen features. It has one setting, its regularization, and
each encoder gets its own. One shared setting would flatter the adapted encoders
([how](P1.2.0.md#how-the-linear-rung-is-read)).

The main gate's two backbones share one MAE-pretrained start. MAE continues it with its own objective, rebuilding hidden
patches. The "joint-embedding" backbone (JE) continues it with SimSiam, which pulls two views of a frame together, so JE
is a hybrid, not an independent model. P1.2.5 then adapted an independent, stronger start: DINO.

## Results

- **P1.2.0 — the tools, and a hidden artifact.** A readout ladder scores an encoder three ways: a nearest-neighbour read
    (the *geometry* the selection filter uses), a linear probe (the *information* a simple classifier can read) and a
    short fine-tune (how well it trains on a few labels). The early dip in earlier continued-training runs came mostly
    from randomly initialized training heads, on the nearest-neighbour read, so heads train first on the frozen encoder.
    The scene label has little room: a linear probe on the frozen encoder already matches a model fine-tuned on far more
    labels. So a second task joined it, whether a traffic light is present, where there is clear room.
- **P1.2.1 — the gate: JE is inconclusive, MAE fails.** After one pass over ~56,000 new frames, JE reads traffic lights
    about a point better than its frozen start. Whether that clears the bar depends on the random numbers behind the
    interval, so it is not read as a pass. On scene it loses about two points. MAE reads worse on every scene measure.
- **P1.2.2 — MAE's failure was the recipe, but fixing it is not enough.** The training decoder was far smaller than
    MAE's own design, and it damaged the encoder's last layers. Repaired, and with fine-tuning protections that keep the
    early layers near their pretrained weights, MAE comes close to its frozen start but does not gain: a FAIL under the
    pre-registered bars. It covers one pass over a fixed domain, so MAE stays in the programme as one of P1.3's arms.
- **P1.2.4 — a gentler recipe helps, but no strong claim follows.** With the protections, JE's scene loss is gone and
    its traffic-light gain clears the bar. Read at the output, it also gains on nearest neighbours and on every
    fine-tune. Most of those gains are gone by the end of P1.2.5's repeat. It does not beat the best frozen encoder on
    either task. Do driving images matter? On traffic light they beat everyday photos, and just miss the bar against
    photos of non-road scenes. So the attribution is *mixed* and the best frozen encoder *not beaten*. The study's own
    table of claims has no row for that pair. It falls between "Qualified" and "Weak", and no level is assigned.
- **P1.2.5 — a strong start leaves two leads, and no passed gate.** The weak start's gain repeats: JE under the gentler
    recipe passes again, on traffic light alone. DINO's weights, continued with DINO's own objective, read about 1.5
    points above frozen DINO on both main tasks. They also read higher on scene nearest neighbours and on both scene
    fine-tunes. But this arm has no gate. The rules read it as one only if a forced collapse, DINO's known failure,
    shows on the health signals and on a small labelled check, and that check stayed quiet. Continued with SimSiam
    instead, the result depends on the learning rate. The gentler rate reads above frozen DINO on both tasks. The higher
    one, chosen by a search on held-out training frames, is the one the gate reads, and it is inconclusive. It costs
    fine-tuning on scene, and scene geometry at the output. The protections matter from both starts: without them, scene
    information is lost. Gains on other tasks are few. Against a shuffled control, the same frames in random order, the
    correlated stream costs no linear accuracy within one pass.

**Three questions, answered plainly,** on the linear probe.

|  | Scene | Traffic light |
| -- | -- | -- |
| Does adapting beat the model's own frozen start? | At the output, two of ten recipes read clearly above it, both leads on the strong start. With each side at its best layer, none | Yes for eight of ten recipes at best layers: six by one to two points, two by just under one |
| Does it beat the best frozen encoder? | No | No |
| Does driving data help more than generic photos? | No | By about a point; not clear for every recipe |

DINO with its own objective, the best-supported lead on a strong start, was never tested against generic photos. So
nothing can be said about whether its gain needs driving data. One lead points further. Read through its class token, a
summary output that DINO trains directly, this arm beats the best frozen scene read found anywhere in the study. That
was noticed after the fact, and fresh seeds have to confirm it.

**The exit gate's adaptation test passes for the weak start only.** That is JE, on MAE's weights with the gentler
recipe, on traffic light alone, by about a point, in two sets of drives. For a strong start the test is open. By
P1.2.5's table, fixed before the data, P1.2's claim is "Weak for strong starts": adaptation pays for the weak start
only. (P1.2.4's "Weak" is a level of another table, for a gain that generic photos reproduce in full.) The level says
what was shown under the rules, not that strong starts do not gain. The two leads on DINO's weights are small, and
measured against the model's own frozen start. With each side at its best layer, only their traffic-light gains stay
clear, and their scene gains are clear in the daytime frames only. P1.3 tests both on fresh seeds, on its own setup.

**Status: P1.2 closes ✅\*.** Each substudy is completed work. The asterisk carries three qualifiers:

- the claim is in-domain adaptation, on a fixed domain, not yet continuous learning;
- it covers one weak pretrained start; on a strong one P1.2 has leads, and the lightly pretrained start is P1.5's;
- it is measured against a model's own frozen start: no arm beats the best frozen encoder on the pre-registered reads,
    and driving data is not shown to be needed.

**What P1.2 hands to P1.3.**

- **Four equal arms.** P1.3 runs DINO's weights with DINO's own objective, DINO's weights with SimSiam, the MAE-started
    hybrid and MAE as peers, and chooses after a longer horizon. The first gets a generic-photo control before any claim
    about driving data. Recipe tuning moves to P1.3, because the learning rates here were chosen with one shared
    regularization, and choosing on more than one readout is safer. A second MAE pass from P1.2.2's repaired recipe
    opens MAE's arm.
- **Gains are about one point,** so P1.3 has to size its seeds and frames for that.
- **A test on which freezing can fail.** P1.2 fits its classifiers on labels from every condition, which hides what a
    frozen encoder cannot do. On scene, even a model fully trained on the labels beats frozen DINO's best read by only
    1.6 points. A real stream brings no new labels when conditions change. So P1.3's main test uses labels from before a
    change only, for the frozen and the adapted encoder alike
    ([design notes](../P1.3/design.md#the-gain-test-labels-from-before-the-change)).
- **Read geometry and information, every readout at every checkpoint.** The two disagreed throughout P1.2. Against the
    shuffled control, the walk's nearest-neighbour cost reads as reorganized geometry on DINO's weights at the higher
    rate, because the shuffled drives fine-tune like the walk. On the hybrid, read at the output, a fine-tune falls with
    it, which counts as a sign of damage. No such call survives a correction for the many comparisons read. And the
    hybrid's cost under its gentler recipe shrinks to within noise once more shuffled drives are counted. So all are
    leads, not established.
- **Measurement rules, collected in [P1.3's design notes](../P1.3/design.md#where-each-carried-item-lands).** Every
    encoder, frozen and adapted alike, read at a regularization of its own and at a layer chosen by one out-of-sample
    rule. Tens of labelled-example draws per fine-tune, since a few are too noisy at low label budgets, and a learning
    rate chosen for each side. Fine-tunes on the shuffled drives too, so the rule can tell reorganized geometry from
    damage. A task panel fixed in advance, and a held-out pool large enough to resolve gains near one point.
- **Continuous learning still has to beat adapting once.** On a fixed domain, learning on the stream amounts to one
    offline adaptation. In a first, exploratory read, continuing into a new driving regime pays on no recipe's linear
    probe. After a correction for the many windows read, only a 10-shot gain stands. It shows on DINO's weights under
    SimSiam's objective alone, and it costs geometry. P1.3 runs the question as a pre-registered ablation over its
    longer, shifting horizon.
- **The readers belong to other studies.** Label-side reading of degradation on every P1.3 arm is
    [P1.1.4](../P1.1/P1.1.4-summary.md)'s; the label-free readers a deployment needs are P1.6's.
- **The numbers are bound to their software image.** Every P1.2 run used the Gaudi image retired after P1.2 (Ubuntu
    22.04, PyTorch 2.10). P1.3 runs on its successor, which gives different numbers at the same seed and settings. So
    P1.2's verdicts carry forward, but its gains, floors and bands are not baselines to subtract from a P1.3 number:
    re-run them on the current image first (see [Developing](../../../developing.md#which-image-backs-which-results)).

## The one-line takeaway

P1.2 gives leads, not a definitive answer. The one gain that passed its gate is a weak start's, on one task: about a
point on a linear probe. A strong start reads a little above its frozen self too, best with DINO's own objective, and
P1.3 has to confirm it. No backbone beats the best frozen encoder there, and driving data is not shown to be needed.
Which backbone carries the project waits on P1.3's longer horizon.
