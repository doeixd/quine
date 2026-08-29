# QSPN v23: Compositional Sparse Experts — Summary of the Line

Six experiments, one question:

> Can sparse locally-learned experts become reusable computational
> primitives, and can composing them make later tasks cheaper?

> **SUPERSEDED IN PART -- see `v23_corrected_results.md`.**
>
> The comparative conclusions below were measured under a defective
> training split (`TRAIN_PROGRAMS` capped at two primitives, while the
> held-out set contained triples), which meant the training distribution
> never required a 3-step solution. On the corrected benchmark, free-routed
> composition beats the parameter-matched control **2.8x on transfer**
> (754 vs 2119) with better zero-shot (0.376 vs 0.228).
>
> The methodological findings in this document stand. The head-to-head
> results do not. This file is kept because the sequence of errors is part
> of the record.

**Short answer (corrected): composition works, and pays ~2.8x on transfer
under free routing -- but only when the training distribution actually
requires composed solutions. Supervised routing is still 2.1x better again,
so routing discovery is improved rather than solved.**

**Short answer (as originally concluded, and wrong): composition is
representable and worth ~2x on transfer, but only when routing is supplied.**

---

## The architecture

v18 experts are functions `f_i(x) -> y`. v23 experts are state operators
`f_i(z, x) -> z'`, and the router is re-invoked after each of 3 compute
steps, so an observation is processed by a short *program*:

```
z1 = f_i1(z0, x)   ->   z2 = f_i2(z1, x)   ->   z3 = f_i3(z2, x)   ->   y = W_decode @ z3
```

Plus: consolidation keyed on task diversity rather than activation count,
an MDL penalty on routing to fresh operators, and genesis/pruning over a
dormant pool.

## The benchmark

Existing tasks could not answer the question, so `tasks_compositional.py`
builds operator worlds with known hidden primitives:

```
A = rotate-left   B = xor-mask   C = reverse   D = increment
```

Episodes are `CUE(program) SEP x SEP y`, scored on the `y` slots. 10
training programs; 6 held-out pairs and 4 held-out triples never trained
on. Primitives are non-commutative (`A.B != B.A`), so order carries real
information.

Metrics are about **cost and reuse**, not final accuracy: episodes to
criterion, transfer vs. from-scratch, zero-shot, routing trajectories,
operator identity, forgetting.

---

## Results

**The table below is from the DEFECTIVE benchmark. Corrected numbers are in
`v23_corrected_results.md`; the corrected headline is v23 754 transfer /
0.376 zero-shot vs control 2119 / 0.228.**

| model | routing | episodes | train | zero-shot | transfer | forget | pos-cons |
|---|---|---|---|---|---|---|---|
| v23 | free | 300k capped | 0.931 | 0.309 | 1349 | 0.684 | 0.249 |
| v23-1step | free (control) | 125k | 0.951 | 0.256 | 1320 | 0.683 | n/a |
| v23b | free, no step cue | 300k capped | 0.841 | 0.317 | 1976 | **0.542** | 0.307 |
| v23-forced | supervised (all tokens) | 300k capped | 0.430 | 0.153 | never | 0.194 | 0.410 |
| **v23-forced-out** | **supervised (outputs)** | **175k** | **0.969** | 0.259 | **713** | 0.436 | 0.203 |
| v23-anneal | supervised, withdrawn | 300k capped | 0.889 | 0.292 | 1083 | 0.531 | 0.338 |
| v18 | — | — | 0.000 | 0.000 | never | — | n/a |
| *from scratch* | — | — | — | — | *7090 / never* | — | — |

`v23-1step` is the control: parameter-matched to 0.1% (201,038 vs 201,294),
identical machinery, composition removed. `v18` is a floor, not a rival —
its purely local one-step rule cannot carry the operand across an episode.

---

## What was established

### 1. Transfer is real and large  [SECOND CLAUSE RETRACTED]

*Corrected: transfer IS compositional. Under the fixed split v23 transfers
2.8x more cheaply than the control. The text below reflects the defective
benchmark.*

### 1a. Transfer is real, large, and not compositional (superseded)

Every trained model acquires held-out programs in 0.7–2k episodes where a
fresh model needs 7k or never gets there. That substrate is robust to every
intervention. But the **parameter-matched 1-step control gets the same
transfer as free-routed v23** (1320 vs 1349), across two independent runs
including one at matched accuracy. Whatever is being reused does not
require composition.

### 2. Experts specialize by pipeline position, not by computation

The clearest signature, from v23's routing trajectories:

```
A -> [14, 6, 4]        C -> [14, 6, 4]        (identical)
B -> [10, 11, 4]       A.B -> [10, 11, 4]     (identical)
```

Step 3 is operator 4 almost everywhere. The model found a lightly-gated
3-layer network, not an operator library.

### 3. The positional cue was a symptom, not a cause

Removing the step-index one-hot (v23b) moved position-consistency only
0.249 → 0.307, and depth-specialization survived: step 2 is operator 1,
step 3 is operator 3, with *no step signal available*. The router
reconstructs position from the latent state — after one application the
state is recognisably mid-pipeline.

Note the operator pool and router were **already shared across all steps**;
there were never per-position weights. The one-hot was the only asymmetry,
and it was not load-bearing.

### 4. Composition is representable, and worth ~2x — given routing  [SUPERSEDED]

*Corrected: composition pays under FREE routing too (754 vs control 2119).
Supervision remains better (366) but is no longer the only thing that works.*

Supplying the correct program on output positions:

```
forced (supervision kept)    713 episodes, 0.969 accuracy
free routing                1349 episodes, 0.931
1-step control              1320 episodes, 0.951
```

This is the only configuration where composition beats the control on
anything. The earlier negative results were measuring the *router's*
failure to find a solution that exists.

### 5. A curriculum does not fix it

Scaffolding with correct routing and annealing it away retains ~40% of the
benefit (1083) and **costs accuracy** (0.889, below even free-routed v23's
0.931). The routing policy reverts once free; only 3 distinct operators
remain across 10 tasks. Depth-organization is not a habit supervision can
break.

### 6. Genesis: the original trigger could never fire

The z-scored surprise trigger activated **zero** operators in 300k
episodes, exactly as the mechanism implies — sustained error drags the
running mean up until the z-score vanishes. Replacing it with absolute
residual + plateau detection works: 16 → 55 live operators, 104 created, 49
pruned. It did not improve task performance; structural growth has nothing
useful to grow into while routing organizes by depth.

### 7. Sparsity protects against interference

The one axis where the approach reliably pays. v23b forgets least (0.542),
forced-out next (0.436 with supervision), free-routed models worst
(~0.68). v18's original result, reappearing.

---

## Methodological notes worth keeping

* **Per-token online updates make this task unlearnable.** No gradient
  crosses tokens, so nothing can hold the operand until the output slots
  arrive; every model sits at chance (12.5%). A GRU control reaching 99.4%
  confirmed the encoding was fine and the learning rule was the problem.
  Episodes are now the learning unit — still strictly sequential, seen once.
* **A supervision scaffold can fail for reasons unrelated to its
  hypothesis.** The first forced-routing run plateaued at 0.430 and read as
  "composition is not representable, stop the line". It was wrong: forcing
  at *every* token demanded one matrix be the rotate operator *and* the cue
  reader *and* the operand loader. Forcing only on output positions moved
  it to 0.969.
* **Reuse counts cannot see functional reuse.** Routing tables show only
  *selection* identity. Comparing `f_i` across contexts would be vacuous
  (fixed matrices, trivially identical). The diagnostic probes the realized
  effect `dz = f_i(z,x) - z` and asks whether it points consistently across
  positions and tasks.
* **Consistency and competence are separable.** `v23-forced` had the
  highest position-consistency (0.410) and the worst accuracy (0.430). An
  operator can behave uniformly everywhere and be uniformly useless.
* **Matched-episode comparison penalizes depth for being slow to
  optimize.** `--target-acc` trains to an accuracy instead. It did not
  rescue composition — v23 hit the 300k cap at 0.931 while the control
  reached 0.951 in 125k.

---

## Where the line stands

Revised summary:

> Sparse reuse is easy. Functional reuse is hard. Composition is
> representable and valuable — but discovering the routing is the actual
> unsolved problem, and depth-organization is a strong enough attractor
> that neither removing its cues nor supervising it away escapes it.

For the Quinean framing: the system still has not produced stable
belief-like operators whose meaning persists across contexts. Forced
routing shows such operators are *possible* here; nothing yet makes them
*emerge*. The consolidation machinery only becomes interesting once they do.

### The open question

**Can the free router discover what forced routing hands it?**

Target: **713 transfer episodes at 0.969 accuracy**. Free routing sits at
1349. The curriculum closed 40% of that gap and cost accuracy.

### Next experiment

**Variable program length** — the only remaining candidate that attacks the
attractor rather than its label. If `compute_steps` varies per episode
(sampled from the true program length, which the task already provides),
"step 2" stops being a stable category for an operator to specialize to.
Everything else held constant for a clean comparison to the table above.

Not v24 yet. The question is unchanged; this is the next cheap test of it.

---

## Files

| file | contents |
|---|---|
| `qspn_v23.py` | model: operators, routing, consolidation, genesis, diagnostics |
| `tasks_compositional.py` | operator worlds, program splits, forced-routing targets |
| `benchmark_v23.py` | 5-phase benchmark, controls, metrics |
| `analysis/v23_results.md` | run 1: baseline vs control vs v18 |
| `analysis/v23b_results.md` | run 2: step cue removed, genesis fixed |
| `analysis/v23_forced_results.md` | run 3: supervised-program diagnostic |
| `analysis/v23_anneal_results.md` | run 4: annealed curriculum |

Model variants are selected with `--models`:
`v23, v23-1step, v23b, v23b-1step, v23-forced, v23-forced-out, v23-anneal, v18`.
