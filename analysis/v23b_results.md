# QSPN v23b: Removing the Positional Shortcut — Results

**Verdict: the step index was a symptom, not the cause.**

Removing it barely moved position-consistency (0.249 → 0.307) and made
everything else worse. The network reconstructed pipeline position from the
latent state and specialized by depth anyway. Composition still does not
beat the parameter-matched 1-step control, now at matched accuracy.

The plateau genesis trigger, by contrast, works exactly as intended.

---

## Changes from v23

1. **No step index in the router query.** The one-hot "which compute step am
   I on" signal is gone, so operator choice must follow from latent state.
   (The operator pool and router were *already* shared across all steps —
   there were never per-position weights. The one-hot was the only
   asymmetry.)
2. **Plateau genesis** replaces normalized surprise: fire when the absolute
   residual is high *and* has stopped improving, for k consecutive checks.

Everything else, including the benchmark, is identical.

---

## Headline table (all models trained toward 0.95 train accuracy)

| model | episodes | train | zero-shot | transfer | scratch | forgetting | pos-cons |
|---|---|---|---|---|---|---|---|
| v23 | 300k (capped) | 0.931 | 0.309 | **1349** | never | 0.684 | 0.249 |
| v23-1step | **125k** | **0.951** | 0.256 | **1320** | 7090 | 0.683 | n/a |
| v23b | 300k (capped) | 0.841 | 0.317 | 1976 | never | **0.542** | 0.307 |
| v23b-1step | 300k (capped) | 0.921 | 0.261 | 2072 | 7628 | 0.694 | n/a |

*pos-cons = position-consistency; undefined for 1-step models (only one
position, so no pairs to compare).*

---

## What the numbers say

### 1. Matched accuracy does not rescue composition

This was the confound worth removing, and removing it makes the result
stronger, not weaker:

* v23-1step reached 0.951 in **125k** episodes.
* v23 hit the 300k cap at **0.931** — never reaching the control's accuracy
  despite 2.4× the budget.
* Transfer is a statistical tie: **1349 vs 1320**.

So the matched-episode finding was not an artifact of an unlucky budget.
Three compute steps cost more and return nothing.

### 2. Removing the step index did not remove positional specialization

Dominant trajectories for v23b — with *no* step signal available:

```
A    -> [ 6, 1, 3]        A.B  -> [11, 1, 3]
B    -> [ 0, 1, 3]        B.A  -> [ 0, 1, 3]
C    -> [15, 9, 3]        C.D  -> [16, 1, 3]
D    -> [ 7, 1, 3]        A.C  -> [15, 1, 3]
```

Step 2 is operator 1 and step 3 is operator 3 for almost every task. Only
the first step carries task information. The network **reconstructed
position from the latent state** — after one operator application the state
is recognisably "mid-pipeline", which is all the router needs.

Position-consistency confirms it numerically: 0.249 → 0.307. An operator's
realized effect still barely correlates across compute positions.

The hoped-for signature never appeared:

```
wanted:            A -> [14]      A.B -> [14, 6]     B.A -> [6, 14]
got (v23b):        A -> [6,1,3]   A.B -> [11,1,3]    B.A -> [0,1,3]
```

`B` and `B.A` route *identically*. Composition is not represented.

**This is the important negative result.** Removing the shortcut was the
strongest available intervention, and depth-specialization survived it. The
positional signal was not causing the behaviour — it was the cheapest
expression of a pressure that is still there. Sequential depth with a
free router will organize by depth, because "where am I in the computation"
is always recoverable from the state itself.

### 3. Plateau genesis works

| model | alive | created | pruned |
|---|---|---|---|
| v23 (z-score) | 16 | 16 | 0 |
| v23b (plateau) | **55** | **104** | **49** |

The z-scored trigger never fired once in 300k episodes, exactly as
predicted — sustained error drags `err_mu` up until the surprise vanishes.
The absolute-residual + plateau trigger fires, grows the pool to 55 live
operators, and prunes 49 back. Effective capacity now genuinely changes
over a lifetime.

Note this did *not* improve task performance (v23b is the weakest model at
0.841). Structural growth is working; it just has nothing useful to grow
*into* while the routing organizes by depth.

### 4. One thing v23b does win: interference

v23b forgets least (0.542 vs 0.684/0.683/0.694). Consistent across the
earlier run too. More live, more specialized operators means less
overwriting — which is v18's original result reappearing, and the one axis
where sparsity reliably pays.

### 5. Transfer remains real, and remains non-compositional

Every model transfers far better than scratch (1.3–2.1k episodes vs
7k/never). The reusable substrate is robust to every intervention tried.
It is simply not made of operators — the evidence now says reusable
representations and routing biases, as you put it.

---

## Where this leaves the hypothesis

> Sparse reuse is easy. Functional reuse is hard. Composition requires
> architectural pressure that prevents positional shortcuts.

The v23b result sharpens the last clause: **removing the positional
shortcut is not sufficient pressure.** The shortcut regenerates from the
latent state. Something must make depth-specialization *impossible* or
*unprofitable*, not merely unsignalled. Candidates, in rough order of how
directly they attack the mechanism:

1. **Variable program length per input.** If the number of compute steps
   varies (halting, or sampled), "step 2" stops being a stable category and
   an operator cannot specialize to it. This is the most direct fix and
   probably the next thing to try.
2. **Explicit operator supervision as a diagnostic.** Train with the ground
   truth program given, and check whether the architecture can represent
   `A.B` as `[f_A, f_B]` *at all*. If it cannot even with the answer
   supplied, routing is not the bottleneck and the operator parameterization
   is.
3. **State-invariance pressure.** Penalize an operator whose realized effect
   `dz` differs across the positions it is invoked at — i.e. optimize
   position-consistency directly rather than measuring it.

I would run (2) before (1). It is cheap, and it distinguishes "the router
cannot find the compositional solution" from "the compositional solution is
not representable in this operator class" — which are very different
problems, and the current data cannot tell them apart.

---

## Reproducing

```
python benchmark_v23.py --target-acc 0.95 --chunk 25000 --max-chunks 12 \
    --transfer-episodes 8000 --n-scratch 4 \
    --models v23,v23-1step,v23b,v23b-1step --out analysis/v23b_benchmark.json
```

Raw numbers in `analysis/v23b_benchmark.json`, log in
`analysis/v23b_benchmark.log`. Runtime ~50 min on CPU.

### Note on the operator-identity diagnostic

The natural formulation — probe `f_i` across contexts and compare — is
vacuous here: operator weights are fixed matrices, so `f_i` is by
construction identical everywhere and would score 1.0 while measuring
nothing. What varies is the operator's *realized effect*, which depends on
the states it receives. So `operator_consistency()` records
`dz = f_i(z,x) - z` at every invocation and measures whether that effect
points consistently across compute positions and across tasks. High reuse
with low consistency is "same expert ID, different effective role" — the
failure mode routing tables cannot see, and the one actually observed.
