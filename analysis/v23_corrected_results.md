# QSPN v23: Corrected Benchmark — Results

**This run reverses the central conclusion of the v23 line.**

With the training split fixed, free-routed 3-step composition beats the
parameter-matched 1-step control by **2.5x on transfer and by a wide margin
on zero-shot**. The earlier "composition does not pay" finding was an
artifact of a defect in my benchmark, not a property of the architecture.

---

## What was wrong

`TRAIN_PROGRAMS` originally contained only length-1 and length-2 programs.
The held-out set contained pairs *and* triples.

The consequence was worse than the "triples are unfair" framing in
`v23_varlen_results.md`. The real problem is that **the training
distribution never required more than two composed operations**, so a
3-step model was never given a task whose solution needed three steps. Its
extra depth was pure overhead during training, and the 1-step control was
solving an easier problem than the architecture was built for.

Every "composition does not beat the control" result in this line was
measured under that handicap.

Fix: `TRAIN_PROGRAMS` now spans lengths 1-3 (14 programs: 4 singles, 6
pairs, 4 triples), held-out pairs and triples still fully disjoint.

---

## Results on the corrected benchmark

All four models re-run together; these numbers are internally consistent
and **cannot be compared to the earlier tables**, since the training
distribution changed.

| model | episodes | train | pairs | triples | transfer | zero-shot | forget | pos-cons |
|---|---|---|---|---|---|---|---|---|
| **v23** (3-step, free) | 300k | 0.913 | **588** | **1253** | **754** | **0.376** | 0.725 | 0.380 |
| v23-1step (control) | 225k | 0.969 | 1499 | 3050 | 2119 | 0.228 | 0.680 | n/a |
| v23-varlen-nogen | 300k | 0.776 | 2512 | 1951 | 2287 | 0.178 | 0.575 | 0.160 |
| v23-forced-out (target) | 250k | 0.959 | 318 | 437 | 366 | 0.280 | 0.418 | 0.278 |

*From scratch: 7090 episodes or never.*

---

## What the numbers say

### 1. Composition pays, without supervision

```
transfer, free routing:   v23  754   vs   control 2119     (2.8x)
  pairs:                       588            1499         (2.5x)
  triples:                    1253            3050         (2.4x)
zero-shot:                   0.376           0.228
```

This is the result the whole line was trying to obtain, and it was
suppressed by the benchmark. Multi-step routed composition transfers to
held-out programs roughly three times more cheaply than a
parameter-matched single-step model, and generalizes better zero-shot.

The margin holds on both pairs and triples, so it is not an artifact of one
program length.

### 2. The gap to supervised routing narrowed sharply

```
forced-out (routing supplied)   366
v23        (routing learned)    754      2.1x
control                        2119
```

Previously free routing sat at 1349 against a 713 target while the control
matched it — i.e. composition bought nothing and supervision bought
everything. Now free routing captures most of the distance between the
control and the supervised ceiling. **The router does discover useful
compositional structure**; it just needed training tasks that required it.

### 3. Training accuracy is not the metric that matters

The control has the *highest* training accuracy (0.969 vs 0.913) and the
*worst* transfer (2119 vs 754). It is the better memorizer and the worse
generalizer.

This vindicates the original benchmark design decision — scoring cost and
reuse rather than final accuracy. A benchmark reporting only training
accuracy would have ranked these models exactly backwards.

### 4. Variable program length is now clearly harmful

`v23-varlen-nogen` is the worst model: 0.776 training accuracy, 2287
transfer, 0.178 zero-shot. Under the old split it looked like the best
free-routed model.

Both readings were benchmark artifacts. When training programs were short,
skipping unused steps was a saving; when the training distribution actually
requires three composed operations, cutting compute for shorter programs
removes capacity the model needs to build shared structure. The
fixed-depth model can use all three steps to develop operators that
transfer; the variable one cannot.

### 5. Position-consistency remains uninformative

v23 rose to 0.380 while transferring best; varlen fell to 0.160 while
transferring worst; forced-out sits at 0.278. Across every run in this
line, the metric has not tracked competence. It answered its original
question — "is reuse functional or nominal?" — but is not a usable
optimization target, and I would not steer on it.

### 6. Interference is unchanged and still bad

Forgetting stays at 0.68-0.73 for the free-routed models. Composition
improves transfer without improving retention; these are separable
capabilities, and the sequential-acquisition problem is untouched.

---

## Correction to the record

The following claims from earlier documents in this line are **wrong** and
were caused by the benchmark defect:

* `v23_results.md`: "the compositional hypothesis is not supported"
* `v23b_results.md`: "at matched accuracy composition still loses"
* `v23_SUMMARY.md`: "composition is representable and worth ~2x on
  transfer, but only when routing is supplied"
* `v23_varlen_results.md`: "variable length is the best free-routed model"

The methodological findings in those documents stand (the learning-unit
issue, the forced-routing scaffold confound, consistency vs competence,
the genesis trigger bugs). The comparative conclusions do not.

`v23_SUMMARY.md` has been rewritten. The individual run documents are kept
as-is with pointers to this one, since the sequence of errors is itself
part of the record.

---

## What this cost, and the lesson

Five experiments and roughly six hours of compute produced a confident
negative result that was an artifact of the training split. The tell was
visible earlier than it was caught: the held-out set contained a program
length the training set did not, which is a train/test mismatch that should
have been checked when the splits were written, not after it produced a
surprising result in the sixth run.

The specific hazard: **a benchmark can under-test the exact capability it
was built to measure.** The splits were designed to test whether *known
primitives* recombine, and correctly held out unseen combinations — but by
capping training at two primitives, they never asked the model to build a
three-step solution in the first place. Held-out difficulty was controlled;
training difficulty was not.

---

## Where the line now stands

The original question:

> Can sparse locally-learned experts become reusable computational
> primitives, and can composing them make later tasks cheaper?

**Yes, materially: ~2.8x cheaper than a parameter-matched non-compositional
control, with better zero-shot generalization, under free routing.**

Remaining gaps, in order of interest:

1. **Supervision still beats learning by 2.1x** (366 vs 754). Routing
   discovery is improved but not solved.
2. **Zero-shot is 0.376**, well short of the ~0.8 that genuine primitives
   would give. Operators compose usefully without being clean primitives.
3. **Forgetting is 0.725** and untouched by any of this.

A v24 is now justified, where it was not before. The most promising
direction is the one that was never properly tested: whether *deeper*
programs and a richer primitive set widen the margin, since the margin only
appeared once the training distribution demanded real composition.

Before that, two cheap things worth doing:

* Re-run v23b and v23-anneal on the corrected benchmark. Their conclusions
  (positional cue is a symptom; curriculum does not fix it) were drawn
  under the defect and may not survive.
* Confirm the margin on a second seed. This is a single run per model, and
  a 2.8x effect deserves a replication before it is built on.

---

## Reproducing

```
python benchmark_v23.py --target-acc 0.95 --chunk 25000 --max-chunks 12 \
    --transfer-episodes 8000 --n-scratch 4 \
    --models v23,v23-1step,v23-varlen-nogen,v23-forced-out \
    --out analysis/v23_fixed_benchmark.json
```

Raw numbers in `analysis/v23_fixed_benchmark.json`, log alongside.
Runtime ~2 h on CPU.
