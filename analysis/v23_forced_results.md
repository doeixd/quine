# QSPN v23: Supervised-Program Diagnostic — Results

**Verdict: composition IS representable, and routing is the bottleneck.**

This reverses the reading from v23/v23b. Given correct routing on the
output positions, the 3-step model reaches **0.969** and transfers to
held-out programs in **713 episodes — roughly half the cost of the
parameter-matched 1-step control (1320)**. This is the first result in the
v23 line where composition beats the control on anything.

It also comes with a clear limit: zero-shot on unseen compositions stays
at 0.259, so the operators are not yet clean position-independent
primitives.

---

## The two forced variants

The first version of this diagnostic was confounded **by my own design**,
and the difference between the two runs is the most informative part of
this experiment.

| variant | what is forced |
|---|---|
| `v23-forced` | expert *p* at step *s* for **every token** — so an expert must be the rotate operator *and* the cue reader *and* the operand loader |
| `v23-forced-out` | expert *p* at step *s* **only on scored output positions** — the router still handles reading cues and loading `x`, so experts are asked to be primitives and nothing else |

## Headline table

| model | episodes | train | zero-shot | transfer | scratch | forgetting | pos-cons |
|---|---|---|---|---|---|---|---|
| v23-forced (all tokens) | 300k (capped) | 0.430 | 0.153 | never | never | 0.194 | 0.410 |
| **v23-forced-out** | **175k** | **0.969** | 0.259 | **713** | never | 0.436 | 0.203 |
| v23 (free routing) | 300k (capped) | 0.931 | 0.309 | 1349 | never | 0.684 | 0.249 |
| v23-1step (control) | 125k | 0.951 | 0.256 | 1320 | 7090 | 0.683 | n/a |

---

## What the numbers say

### 1. The strict forced run failed for a reason that was not composition

`v23-forced` plateaued at 0.430 and sat there from 25k to 300k episodes.
Read naively that says "the operator class cannot represent the
composition, stop the line". That reading would have been wrong.

Forcing at *every* token demands one fixed matrix simultaneously serve as
the rotate operator, the cue-token handler, and the mechanism that loads
symbol 3 into working memory. That is a far stronger constraint than
"primitives compose". Relaxing it — forcing only where the answer is
actually produced — moves the model from 0.430 to 0.969.

**The I/O plumbing was the problem, not the composition.** Worth
remembering as a general hazard: a supervision scaffold can fail for
reasons entirely unrelated to the hypothesis it was built to test.

### 2. With correct routing, composition pays — and beats the control

| | transfer episodes to 80% |
|---|---|
| v23-forced-out | **713** |
| v23-1step (control) | 1320 |
| v23 (free routing) | 1349 |

Free-routed v23 and the 1-step control were a statistical tie across two
separate experiments. Supplying correct routing roughly halves acquisition
cost on held-out programs. The 3-step model also reaches a *higher*
training accuracy than the control (0.969 vs 0.951) in fewer episodes than
free-routed v23 needed to reach 0.931.

So the compositional mechanism does have value. Nothing in v23 or v23b was
able to extract it, because the router never found the solution that
supervision hands over for free.

### 3. But the operators are still not clean primitives

Two numbers say the win is partial:

* **zero-shot 0.259.** If `f_A` and `f_D` were genuine primitives, a
  held-out `A.D` with correct routing should work with *zero* gradient
  steps. It does not. It is no better than the 1-step control's 0.256.
* **position-consistency 0.203**, the lowest of any model measured. Even
  pinned to a primitive, an operator's realized effect differs by where it
  runs.

The honest description is that the model learned **composable
position-specific transformations** rather than reusable primitives. They
compose well enough to halve transfer cost, but not well enough to
generalize to an unseen ordering without adaptation.

Note the tension with the strict run: `v23-forced` had *higher*
position-consistency (0.410) while performing far worse. Consistency and
competence are separable — an operator can behave uniformly everywhere and
be uniformly useless.

### 4. Interference

`v23-forced-out` forgets 0.436 versus ~0.68 for both free-routed models —
noticeably better, and second only to v23b's 0.542. Correct routing means
learning a held-out program disturbs fewer of the operators the training
programs depend on. Sparsity protects, but only once routing is stable.

---

## Revised state of the hypothesis

Previous conclusion (v23b): *composition costs more than it returns, and
removing the positional shortcut does not help.*

Revised: **composition returns roughly 2× on transfer, but only when
routing is supplied. The router is the failure point, not the operator
class.** The earlier negative results were measuring the router's failure
to find a solution that exists.

Restating the summary line accordingly:

> Sparse reuse is easy. Functional reuse is hard. Composition is
> representable and valuable — but discovering the routing is the actual
> unsolved problem, and depth-organization is a strong enough attractor
> that removing its cues is not sufficient to escape it.

---

## What I would do next

The target is now specific: **make the free router find what forced routing
found.** Two candidates, cheapest first.

1. **Routing curriculum / annealed scaffolding.** Train with forced routing
   on output positions, then anneal the forcing probability to zero. The
   question is whether the operators, once shaped by correct routing, keep
   their roles when the router takes over — or whether the router
   immediately collapses back to depth-organization. This directly reuses
   what is already built and is a ~30 min run.
2. **Variable program length.** If the number of compute steps varies per
   input, "step 2" stops being a stable category to specialize to. This
   attacks the attractor rather than working around it, but is a larger
   change.

I would run (1) first. It answers whether the forced solution is *stable*
under free routing, which decides whether (2) is even worth building: if
the operators hold their roles when supervision is withdrawn, the fix is a
curriculum; if they collapse, the fix has to be architectural.

I would **not** start v24 yet. The result that matters — can the router
discover this on its own — is still open, and it is one cheap experiment
away.

---

## Reproducing

```
python benchmark_v23.py --target-acc 0.95 --chunk 25000 --max-chunks 12 \
    --transfer-episodes 8000 --n-scratch 4 \
    --models v23-forced,v23-forced-out --out analysis/v23_forced.json
```

Raw numbers in `analysis/v23_forced.json` and `analysis/v23_forced_out.json`,
logs alongside. Runtime ~15 min each.
