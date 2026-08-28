# QSPN v23: Annealed Routing Curriculum — Results

**Verdict: outcome 2. The operators partially survive; the routing policy
reverts. A curriculum is not sufficient — the fix has to be architectural.**

Scaffolding the router with correct routing and then withdrawing it retains
**about 40% of the forced-routing transfer benefit** and costs training
accuracy. The router collapses back to depth-ordering as soon as it is free.

---

## Setup

`v23-anneal` trains exactly like `v23-forced-out` (correct operator on
scored output positions) except the forcing probability decays as
`exp(-3e-5 * t)`:

| episodes | P(forced) |
|---|---|
| 0 | 1.00 |
| 25k | 0.47 |
| 100k | 0.05 |
| 175k | 0.005 |

Supervision is effectively gone by 175k, well before the 300k cap, and all
evaluation is fully unforced.

---

## Headline table

| model | episodes | train | zero-shot | transfer | forgetting | pos-cons |
|---|---|---|---|---|---|---|
| v23-forced-out | 175k | **0.969** | 0.259 | **713** | 0.436 | 0.203 |
| **v23-anneal** | 300k (capped) | 0.889 | 0.292 | **1083** | 0.531 | 0.338 |
| v23 (free) | 300k (capped) | 0.931 | 0.309 | 1349 | 0.684 | 0.249 |
| v23-1step (control) | 125k | 0.951 | 0.256 | 1320 | 0.683 | n/a |

---

## What the numbers say

### 1. Partial retention, on the metric that matters

Transfer cost, from best to worst:

```
forced (supervision kept)   713
annealed (withdrawn)       1083   <- ~40% of the benefit retained
free routing               1349
1-step control             1320
```

The scaffold leaves a real trace: 1083 beats both free-routed v23 and the
parameter-matched control, and that is a genuine improvement over anything
free routing achieved on its own. But it recovers only 266 of the 636
episodes that separated forced from free. The compositional organization
degrades substantially the moment the router takes over.

### 2. The curriculum costs training accuracy

`v23-anneal` reached 0.889 at the 300k cap — worse than forced-out (0.969
at 175k) and worse than free-routed v23 (0.931, same cap). Withdrawing the
scaffold was more expensive than never having had one.

That is the signature of the model being pulled between two solutions:
early training shapes operators for a compositional routing that late
training then abandons, and the operators are left half-adapted to a policy
that no longer holds.

### 3. Position-consistency drifted the wrong way

0.203 (forced) → **0.338** (annealed) → 0.249 (free). The prediction worth
testing was whether operators would keep their pinned roles once free; they
did not. Consistency rose *above* the free-routed baseline while accuracy
fell, which is the same decoupling seen in `v23-forced`: uniform behaviour
is not competent behaviour.

### 4. Routing collapsed harder than before

```
A    -> [0, 13, 13]      A.B  -> [0,  6, 13]
B    -> [0,  6, 13]      B.A  -> [0, 13, 13]
C    -> [0, 13, 13]      A.C  -> [0, 13, 13]
D    -> [6, 13, 13]      B.C  -> [0, 13, 13]
```

Only **3 distinct operators** are used across all 10 tasks (reuse_ratio
7.67, vs 8-10 operators in v23/v23b). Step 3 is operator 13 universally;
step 1 is operator 0 almost universally. `A`, `C`, `B.A`, `A.C` and `B.C`
all route identically.

One small positive: `B` and `B.A` now differ (`[0,6,13]` vs `[0,13,13]`),
where in v23b they were identical. So a trace of order-sensitivity
survived. It is not enough to matter.

### 5. Interference improved relative to free routing

0.531 vs 0.684/0.683 for the free-routed models, though worse than
forced-out's 0.436. Same ordering as everything else here: the scaffold
helps, withdrawal erodes it.

---

## What this settles

The decision this experiment existed to make:

> Is the fix a curriculum, or is it architectural?

**Architectural.** Outcome 1 (solution stable, curriculum suffices) is
ruled out — accuracy fell and transfer regressed 50% of the way back to
baseline. Outcome 3 (nothing survives) is also ruled out — 1083 beats free
routing and the control. The result sits squarely in outcome 2: correct
routing shapes usable operators, but nothing holds the routing policy in
place once the gradient stops being told what to do.

Depth-organization is not a shortcut the model takes when a cue is
available (v23b ruled that out) and not something supervision can teach it
out of (this run). It is where the free router lands under this
architecture.

---

## Next

**Variable program length** is now the indicated move, and it is the only
one of the original candidates that attacks the attractor directly. If the
number of compute steps varies per input — sampled, or halting-based —
then "step 2" stops being a stable category for an operator to specialize
to. Every other intervention tried so far left that category intact and
merely removed its label.

Concretely, for a v23c:

1. Sample `compute_steps` per episode from the true program length (the
   task already provides it: programs are 1-3 primitives long).
2. Keep everything else identical, so the comparison to this table is
   clean.
3. Report the same metrics, plus program-length/accuracy correlation.

The forced-routing run gives a target to aim at: **713 transfer episodes at
0.969 accuracy** is what correct routing achieves on this architecture.
Anything that closes the gap between 1349 and 713 without supervision is
progress; the curriculum closed 40% of it and cost accuracy.

I would still not start v24. The open question is unchanged — can the
router discover this on its own — and variable-length programs are the next
cheap test of it, not a new architecture.

---

## Reproducing

```
python benchmark_v23.py --target-acc 0.95 --chunk 25000 --max-chunks 12 \
    --transfer-episodes 8000 --n-scratch 4 \
    --models v23-anneal --out analysis/v23_anneal.json
```

Raw numbers in `analysis/v23_anneal.json`, log alongside. Runtime ~25 min.
