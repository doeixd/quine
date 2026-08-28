# QSPN v23: Compositional Sparse Experts — Results

**Verdict: the compositional hypothesis is not supported by this run.**

Multi-step operator composition did **not** beat a parameter-matched
single-step control. Prior training *does* make later tasks dramatically
cheaper — but that transfer is fully explained by the single-step control,
so it is not evidence of compositional reuse.

---

## The question

> Can sparse locally-learned experts become reusable computational
> primitives, and can composing them make later tasks cheaper?

Two claims, tested separately:

* **(a) transfer** — does prior training reduce acquisition cost?  **YES**
* **(b) composition** — is that reduction caused by *composing* operators?  **NO**

---

## Setup

Hidden primitives over length-4 symbol vectors:

```
A = rotate-left   B = xor-mask   C = reverse   D = increment
```

Episodes are `CUE(p0..pk) SEP x0..x3 SEP y0..y3`, scored only on the `y`
slots. 10 training programs (4 singles + 6 pairs); 6 held-out pairs and
4 held-out triples never seen in training.

| model | params | description |
|---|---|---|
| **v23** | 201,294 | 3 compute steps, top-2 routing, the compositional model |
| **v23-1step** | 201,038 | **the control**: 1 compute step, same machinery, pool widened to match params |
| **v18** | 11,776 | existing sparse-expert model, unchanged |

Training: 150,000 episodes, online, each seen once.

---

## Headline table

| model | params | train acc | zero-shot | transfer | scratch | forgetting |
|---|---|---|---|---|---|---|
| v23 | 201,294 | 0.794 | 0.278 | **1618** | never | 0.474 |
| v23-1step | 201,038 | **0.959** | 0.265 | **1302** | 7090 | 0.722 |
| v18 | 11,776 | 0.000 | 0.000 | never | never | 0.000 |

*transfer / scratch = mean episodes to reach 80% on a held-out program,
starting from the trained model vs. from a fresh one. Lower is better.*

---

## What the numbers say

### 1. Transfer is real and large — but not compositional

Learning a held-out program costs ~1,300–1,600 episodes from a trained
model. From scratch, the same programs mostly **never** reach criterion
within 8,000 episodes. That is a genuine, large accumulated-competence
effect, and it is the result you predicted qualitatively:

```
Task 1: expensive       ->  scratch: never reaches 80%
Task 40: cheap          ->  transfer: ~1,600 episodes
```

But the single-step control shows the *same* effect, slightly stronger
(1302 vs 1618). Whatever is being reused — a decoder, a usable latent
memory, a routing vocabulary — does not require multi-step composition.
**The composition is not what is paying off.**

### 2. The router learned a pipeline, not a program

This is the most informative result, and it is exactly the diagnostic worth
logging. Dominant operator trajectories per task in v23:

```
A     -> [14,  6, 4]        A.B   -> [10, 11, 4]
B     -> [10, 11, 4]        B.A   -> [ 5, 11, 4]
C     -> [14,  6, 4]        C.D   -> [ 9,  6,12]
D     -> [ 9, 11, 4]        A.C   -> [14,  6, 4]
```

Two things jump out:

* **`A` and `C` route identically** (`[14,6,4]`), as do `B` and `A.B`.
  Routing is not discriminating between primitives.
* **Step 3 is operator 4 almost everywhere.** Operators specialized by
  *position in the pipeline*, not by *what computation they perform*.

So `n_experts` split into "step-1 operators, step-2 operators, step-3
operators" — a fixed 3-layer network with a bit of input-dependent gating.
The reuse statistic (`reuse_ratio` 3.0, 10 distinct operators over 10
tasks) looks healthy, but it is measuring position-sharing, not
primitive-sharing. **A composition-shaped architecture does not by itself
produce composition-shaped solutions.**

### 3. Genesis never fired

`alive=16, created=16, pruned=0` for the whole run. The surprise EMA never
crossed threshold, because normalized surprise is mean-reverting by
construction: as the model improves, `err_mu` tracks the error down and
`(err - err_mu)/sigma` returns to ~0 no matter how bad absolute
performance is. The trigger needs to be based on *absolute* residual error
or on plateau detection, not on a normalized z-score.

### 4. Sparsity did help interference — modestly

v23 forgets less than the control (0.474 vs 0.722) when learning held-out
programs sequentially. This is the one axis where the sparser, more
specialized model wins. Both numbers are still bad: sequential acquisition
wrecks previously-learned programs.

### 5. v18 is a floor, not a rival

v18 scores 0.000 everywhere. It updates from a purely local one-step rule
with no gradient across tokens, so it cannot hold `x` until the output
slots arrive. This is a statement about the task's memory demand, not about
sparse experts. Its CE column in the JSON is not comparable (v18 trains on
MSE over unnormalized outputs); only accuracy is meaningful for it.

---

## The confound you should weigh before concluding

**v23 had not converged.** It reached 0.794 and criterion at 127k episodes;
the control reached 0.959 and criterion at 64k. Matched on *episodes*, the
3-step model is simply harder to optimize — 3× the sequential depth per
token, with routing decisions inside the chain.

So the honest reading is:

> At matched parameters and matched episode budget, composition costs more
> than it returns. Whether it would win at matched *accuracy* is untested.

The cheapest decisive follow-up is to train both to the same training
accuracy (or to convergence) and then compare transfer. If v23 still does
not beat the control from an equal footing, the architecture — not the
optimization — is what failed.

---

## What I would change before v24

1. **Make the router see the task, not the step.** The step-index one-hot
   in the query is an invitation to specialize by position. Remove it, and
   force weight sharing across compute steps, so the *same* operator can
   run at any position. That is a precondition for `A` to be reusable
   inside `A.B` and `B.A`.
2. **Fix the genesis trigger.** Use absolute residual error or a plateau
   detector; the normalized-surprise formulation cannot fire.
3. **Supervise the primitives directly, once**, as a diagnostic — if the
   architecture cannot represent the composition even with the program
   given, the routing hypothesis is moot.
4. **Report matched-accuracy transfer**, not matched-episode transfer.

---

## Reproducing

```
python benchmark_v23.py --train-episodes 150000 --transfer-episodes 8000 \
    --n-scratch 4 --models v23,v23-1step,v18 --out analysis/v23_benchmark.json
```

Raw numbers in `analysis/v23_benchmark.json`, log in
`analysis/v23_benchmark.log`. Runtime ~13 min on CPU.

### Calibration notes (why the model looks the way it does)

* **Episodes, not tokens, are the learning unit.** Per-token online updates
  give no gradient across tokens, so nothing can learn to hold the operand
  until the output slots arrive — v23 sat at chance (12.5%) for 6,000
  episodes. A GRU control reaches 99.4% on the same data, confirming the
  encoding is fine and the learning rule was the problem.
* **Adam, not SGD+momentum**, with the fast/slow consolidation factor
  applied to the finished update rather than the raw gradient (so it does
  not fight Adam's per-parameter scaling). Single-example SGD did not move.
* `lr=0.005` works; `lr=0.01` diverges. `n_state=48` buys nothing over 32
  and costs 30% more wall time.
