# QSPN v23: Variable Program Length — Results

**Verdict: partial movement, and a benchmark flaw exposed.**

On held-out *pairs* — the only clean comparison — variable program length
is the best free-routed model measured: **884 episodes to criterion, vs
1110 for v23 and 927 for the parameter-matched control**, with the highest
free-routed training accuracy (0.961) reached in the fewest episodes
(150k). It closes ~31% of the gap to the forced-routing target (376).

On *triples* it is the worst model measured (3368), for a reason that is a
defect in the benchmark rather than a fact about the architecture.

Also surfaced: **the plateau genesis trigger is unstable** and destroyed a
converged run.

---

## Setup

`variable_steps=True`: an episode runs exactly as many operator
applications as its program has primitives; steps beyond that are skipped
(state passes through, decode happens earlier).

The intent was to destroy "step N" as a stable category. Under fixed depth,
position 3 is always the step immediately before decode, which is what
operators specialized to. With variable depth, position 1 is the *last*
operator for a 1-primitive program and the *first* for a 3-primitive one.

---

## Results

Transfer cost split by held-out program length:

| model | train | pairs | triples |
|---|---|---|---|
| v23-forced-out *(target: routing supplied)* | 0.969 | **376** | 1219 |
| **v23-varlen-nogen** | **0.961** | **884** | 3368 |
| v23-1step (control) | 0.959 | 927 | 1864 |
| v23 (free) | 0.931 | 1110 | 1708 |
| v23-anneal | 0.889 | 1247 | 836 |
| v23b-1step | 0.921 | 1424 | 3044 |
| v23b | 0.841 | 1459 | 4044 |

Other metrics for `v23-varlen-nogen`: zero-shot 0.251, forgetting 0.695,
position-consistency 0.239, task-consistency 0.559.

---

## What the numbers say

### 1. On pairs, this is the best free-routed result in the line

884 beats both free-routed v23 (1110) and the parameter-matched 1-step
control (927). Every previous free-routed configuration was tied with or
worse than the control; this is the first that is not.

It also reached the highest free-routed accuracy (0.961) in the fewest
episodes (150k vs 300k caps elsewhere). Removing the fixed-depth structure
made the task *easier* to learn, not harder — worth noting, since skipping
steps also reduces compute for short programs.

Still 2.35x the forced-routing target of 376. Supplying routing remains
far better than any structural pressure found so far.

### 2. The triples result is a benchmark defect, not a finding

`TRAIN_PROGRAMS` contains only length-1 and length-2 programs, while the
held-out set contains triples.

* Under **fixed** 3-step depth this was harmless: every program, however
  short, consumed all three compute steps, so a held-out triple was not
  structurally novel.
* Under **variable** depth, 3-step computation is *never exercised during
  training*. Held-out triples then demand a depth the model has never run.

This penalizes precisely the intervention designed to vary depth, and it
is a train/test mismatch introduced when the splits were written. The
pairs column is the valid comparison; the triples column should not be
read as evidence about variable length.

### 3. Plateau genesis is unstable and destroyed a run

The first variable-length run (`v23-varlen`, genesis enabled) climbed
normally to 0.904 at 175k, then collapsed to 0.278 and never recovered.
Cause: **101 operators created, 90 alive**.

The plateau trigger fires whenever the residual is above threshold *and*
flat — which is the condition a converged-but-imperfect model occupies
permanently. It therefore fired on nearly every maintenance check, injecting
fresh operators with full learning rate and random router rows into a
working solution, where they captured routing and destabilized it.

This is the same class of error as the z-scored trigger it replaced: **the
condition describes a state the model sits in, not an event.** v23b did not
expose it because it plateaued lower and fired less.

Fix requires one of: a refractory period after each activation, a cap on
live operators, or firing on the *transition into* plateau rather than on
the plateau itself. Left unfixed for now — `v23-varlen-nogen` disables
genesis so the variable-length question is isolated from it.

### 4. Position-consistency did not improve

0.239, essentially unchanged from free-routed v23's 0.249. Whatever
produced the pairs improvement, it was not operators becoming more
position-independent. The transfer gain and the identity metric continue
to move independently.

---

## Against the stopping rule

The rule set before the run:

> Transfer moves meaningfully toward 713 → the attractor was the problem,
> build v24. Transfer stays near 1349 → the premise is wrong, stop.

The outcome is neither, and the rule cannot be applied as written because
the aggregate transfer number it referred to is contaminated by the
train/test length mismatch. On the uncontaminated subset the movement is
real but modest: 1110 → 884 against a target of 376.

Honest reading: **variable length helps, and is the first structural
intervention that beats the control, but it does not come close to
recovering what supervision provides.**

---

## What to do next

The benchmark now has a known defect that affects every triples number in
every table in this line. Two options:

1. **Fix the splits and re-run.** Add length-3 programs to `TRAIN_PROGRAMS`
   so depth 3 is exercised, then re-run v23, v23-1step, v23-forced-out and
   v23-varlen together. This is a benchmark change, so cross-run comparison
   with the existing tables is invalidated and roughly four runs (~2 hours)
   are needed. It produces the first clean answer about variable length.
2. **Stop the line here** and record the result as partial. The
   forced-routing gap (376 vs 884 on pairs) has proven durable against
   five interventions; a sixth is unlikely to close it.

I lean to (1), narrowly, because the pairs result is the only time a
free-routed compositional model has beaten the control, and it was obtained
under a benchmark that handicapped it. That is worth one clean measurement
before concluding. But it should be the *last* one: if a properly-matched
benchmark still leaves free routing at ~2x the supervised cost, the
conclusion is that a learned router does not discover composition here, and
further hyperparameter work is not the answer.

Separately, and regardless: **fix the genesis trigger**. It is a live bug
that silently destroyed a converged run, and any future result with genesis
enabled is suspect until it is repaired.

---

## Reproducing

```
python benchmark_v23.py --target-acc 0.95 --chunk 25000 --max-chunks 12 \
    --transfer-episodes 8000 --n-scratch 4 \
    --models v23-varlen,v23-varlen-nogen --out analysis/v23_varlen.json
```

Raw numbers in `analysis/v23_varlen.json` (genesis on, collapsed) and
`analysis/v23_varlen_nogen.json` (genesis off), logs alongside.
