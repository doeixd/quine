# QSPN v2 Experiment Takeaways

## Executive Summary

**CRITICAL FINDING: The Quinean mechanism (centrality-based plasticity) provides NO measurable benefit and may actually HARM generalization.**

Three targeted experiments designed to test the core hypothesis all show negative or null results:

| Test | Expected Quinean Benefit | Actual Result |
|------|-------------------------|---------------|
| Continual Learning | Less forgetting | **Both forget 100%** - No difference |
| Noisy Labels | Better robustness | **Both 100%** - No difference |
| Real Text | Better generalization | **Quinean: 17.4%, No Quinean: 21.8%** - Quinean is WORSE |

This challenges the fundamental premise that centrality-based learning rate modulation helps learning.

---

## Critical Test Results (NEW)

### Test 1: Continual Learning (Catastrophic Forgetting)
```
Phase 1: Learn [0,1,2,3,2,1] → 100% accuracy
Phase 2: Learn [4,5,6,7,6,5] → new pattern
Phase 3: Test both patterns
```

| Condition | Pattern A Retained | Forgetting |
|-----------|-------------------|------------|
| Full QSPN v2 | **0%** | 100% |
| No Quinean | **0%** | 100% |

**Conclusion**: Centrality-based plasticity does NOT protect prior learning.

### Test 2: Noisy Labels (20% Corruption)

| Condition | Clean Test Accuracy |
|-----------|-------------------|
| Full QSPN v2 | 100% |
| No Quinean | 100% |

**Conclusion**: Both handle noise. Task too easy to differentiate.

### Test 3: Real Text (20K chars, 26-char vocab)

| Condition | Train Accuracy | Test Accuracy |
|-----------|----------------|---------------|
| Full QSPN v2 | 100% | **17.4%** |
| No Quinean | 100% | **21.8%** |

**Conclusion**: Quinean mechanism HURTS test generalization by 4.4pp!

---

| Ablation Condition | simple_sequence | multi_pattern | contextual |
|-------------------|-----------------|---------------|------------|
| Full QSPN v2 | 100% | 100% | 100% |
| **No Quinean** (uniform LR) | 100% | 100% | 100% |
| No Genesis (fixed arch) | 100% | 100% | 100% |
| No Decay (no pruning) | 100% | 100% | 100% |

**Critical Finding**: Removing centrality-based learning rates has **zero effect** on accuracy. The Quinean mechanism may provide benefits not measured here (interpretability, robustness, efficiency), but it doesn't improve learning performance on these tasks.

**This is important for publication**: The philosophical motivation is interesting, but we cannot claim the Quinean mechanism improves learning without evidence. More challenging tasks are needed.

### 3. 🔍 Network Growth Scales with Task Complexity

| Task | Symbols | Initial Nodes | Final Nodes | Spawned |
|------|---------|---------------|-------------|---------|
| simple_sequence | 8 | 30 | 96 | 66 |
| large_vocab_32 | 32 | 82 | 128 | 46 |
| text/simple_english | 23 | 66 | 124 | 58 |

**Observation**: Genesis is working - networks grow substantially. But since accuracy is 100% even without genesis (fixed 30-node architecture), the growth is not strictly necessary for these tasks.

### 4. 🐛 Sample Generation Has Issues

The accuracy measurement is correct, but sample generation produces garbage:
- Training accuracy: 100%
- Generated text: "cruptvsbcn.vecwwcpdss..." (nonsense)

**Root cause**: The generation function loses state between steps. The model learns a mapping from input→output, but during generation the internal state isn't maintained properly. This is a bug in `generate_sample`, not the model.

---

## What This Means for Publication

### Strengths to Emphasize
1. **Novel architecture** with philosophical grounding (Quine's web of belief)
2. **Self-organizing structure** that grows/prunes based on error
3. **Strong performance** on sequence prediction tasks
4. **Temporal memory** via W_temporal enables sequence learning

### Claims We CANNOT Make
1. ~~"Centrality-based plasticity improves learning"~~ - ablation shows no difference
2. ~~"QSPN outperforms transformers on hard tasks"~~ - all tested tasks are "easy" (100% achievable)
3. ~~"The Quinean mechanism is essential"~~ - model works just as well without it

### What We Need to Do
1. **Find tasks where the Quinean mechanism matters** - likely need:
   - Continual learning (distribution shift)
   - Adversarial perturbation (robustness)
   - Interpretability analysis (do high-centrality nodes mean something?)

2. **Test on truly hard tasks** where 100% isn't achievable:
   - Real Penn Treebank
   - Non-repeating sequences
   - Tasks with ambiguity

3. **Fix the generation bug** to enable qualitative evaluation

---

## Technical Notes

### Why 100% Accuracy?
All our tasks are deterministic repeating patterns:
- "the cat sat on the mat." → repeats forever
- [0, 1, 2, 3, 2, 1] → repeats forever

Given enough training, any model that can learn dependencies will achieve 100% on deterministic patterns. The tasks don't have inherent ambiguity.

### Why Quinean Mechanism Doesn't Help
The Quinean mechanism (centrality-based plasticity) is designed to:
1. Protect "core" beliefs from revision
2. Allow "peripheral" beliefs to update quickly

But on repeating patterns:
- There's no conflicting information (nothing to protect)
- All nodes can learn the correct pattern without protection
- The mechanism is solving a problem that doesn't exist in these tasks

### When Quinean Mechanism WOULD Help
Theoretical scenarios where it should matter:
1. **Catastrophic forgetting**: Train on task A, then B - does QSPN preserve A better?
2. **Noisy labels**: If some training examples are wrong, centrality should filter noise
3. **Transfer learning**: Core learned on one domain should transfer to another

---

## Recommended Next Steps

### Immediate (1-2 hours)
1. Fix `generate_sample` bug
2. Run ablation on a task where 100% is NOT achievable

### Short-term (1 day)
1. Implement adaptation experiment (train on A, switch to B)
2. Test catastrophic forgetting
3. Run on real Penn Treebank data

### Medium-term (1 week)
1. Analyze what high-centrality nodes encode
2. Compare to LSTM/GRU on harder tasks
3. Write up honest paper with "null result" on Quinean mechanism

---

## Files Generated

| File | Contents |
|------|----------|
| `ablation_output.txt` | Full ablation study results |
| `harder_output.txt` | Harder tasks results |
| `text_output.txt` | Text prediction results |
| `results_v2/ablation/summary.png` | Ablation visualization |
| `results_v2/harder_tasks/summary.png` | Harder tasks visualization |
| `results_v2/text/summary.png` | Text prediction visualization |

---

## Conclusion

QSPN v2 is a competent sequence learner, but **the Quinean mechanism does not provide measurable benefits on the tested tasks**. Before publishing, we need to either:

1. Find tasks where centrality-based plasticity demonstrably helps, OR
2. Reframe the contribution as "a novel architecture with philosophical motivation" (without claiming the mechanism improves performance)

The honest takeaway is that the input/output separation and temporal memory are what make v2 work - not the Quinean mechanism.
