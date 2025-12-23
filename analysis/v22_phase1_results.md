# QSPN v22 Phase 1 Results: Temporal Query Extension

## Executive Summary

**Phase 1 FAILED to improve over v18 baseline.**

- Target: ≥24% overall, fibonacci ≥20%
- Actual: 21.6% overall (-1.0% vs v18), fibonacci 7.2% (-0.8% vs v18)
- Conclusion: Adding temporal context to query alone is insufficient

---

## Detailed Results

### Performance Table

| Task | v18 | v22 Phase 1 | Change | Notes |
|------|-----|-------------|--------|-------|
| **Sanity Checks** |
| identity_trivial | 100.0% | 100.0% | 0.0% | ✓ Perfect |
| random_impossible | 10.0% | 11.6% | +1.6% | ✓ Expected |
| simple_pattern | 99.8% | 99.8% | 0.0% | ✓ CRITICAL - maintained |
| **Systematic Generalization** |
| length_extrapolation | 6.8% | 6.4% | -0.4% | Slight drop |
| algebraic_manipulation | 21.7% | 18.6% | **-3.1%** | Significant drop |
| recursive_fibonacci | 8.0% | 7.2% | **-0.8%** | FAILED - worse than v18 |
| hierarchical_sorting | 38.4% | 37.4% | -1.0% | Slight drop |
| noisy_parity_chain | 38.0% | 38.4% | +0.4% | Marginal gain |
| **AVERAGES** |
| Systematic only | 22.6% | 21.6% | **-1.0%** | Overall decline |
| All 8 tasks | 35.3% | 35.4% | +0.1% | Neutral (sanity checks dominate) |

### Comparison to Baselines

| Model | Fibonacci | Simple Pattern | Overall (Systematic) |
|-------|-----------|----------------|---------------------|
| RNN | 49.4% | 100.0% | 29.1% |
| Transformer | 41.0% | 100.0% | 24.1% |
| v2 (temporal) | 53.6% | 12.6% | 21.3% |
| v18 (expert) | 8.0% | 99.8% | 22.6% |
| **v22 Phase 1** | **7.2%** | **99.8%** | **21.6%** |

---

## What Worked

1. **Expert selection preserved**: 99.8% on simple_pattern confirms sparse expert routing still prevents catastrophic interference
2. **No catastrophic failure**: Performance didn't collapse, suggesting the architecture is fundamentally sound
3. **Small gains on noisy_parity**: +0.4% suggests temporal context might help with some noise-tolerant tasks

---

## What Failed

### Critical Failure: Fibonacci Performance

**Expected**: 25-35% (significant improvement over v18's 8.0%)
**Actual**: 7.2% (slightly worse than v18)

This is the most damning result. The core hypothesis was that temporal context would enable sequence learning, approaching v2's 53.6%. Instead, performance declined.

### Failure Modes Analysis

1. **Temporal context destabilizes expert selection**
   - Adding `prev_latent` to query changes expert activation patterns
   - Experts that learned specific patterns on [input, latent] now see [input, latent, prev_latent]
   - This changes the "address space" experts operate on
   - Result: Previously learned specializations may be disrupted

2. **No explicit temporal learning mechanism**
   - Query context makes temporal information AVAILABLE but doesn't create learning signal
   - Experts have no explicit weights to learn "after state X, predict Y"
   - W_in and W_out updates don't capture temporal associations
   - v2's success came from explicit W_temporal weights, not just context

3. **Dimensionality mismatch**
   - Increasing d_model from 16 to 24 (+50%) changes expert capacity
   - More dimensions to learn may require more training time
   - Fixed 15 epochs may be insufficient for new architecture

---

## Why Phase 1 Hypothesis Failed

### Original Hypothesis

> "Adding prev_latent to query will allow experts to condition on temporal context, enabling them to learn sequence patterns while maintaining sparse activation."

### Why It Didn't Work

**Mechanism gap**: There's a difference between:
- **Context availability**: Experts SEE temporal information
- **Learning mechanism**: Experts LEARN temporal associations

Phase 1 provided context but no learning mechanism. Consider the forward pass:

```python
# v22 Phase 1
query = [input, latent, prev_latent]  # Temporal context AVAILABLE
idx, gates = select_experts(query, W_in, k=8)  # Different experts selected
pred = mix(W_out[idx], gates)  # Same prediction mechanism as v18

# Missing: No explicit temporal prediction
# W_out still maps [input,latent,prev_latent] → [symbols,next_latent]
# But it learned to map [input,latent] → [symbols,next_latent] in v18
```

The experts now see a different input space, but their weights were initialized randomly. They need to learn from scratch how to use the temporal context.

**Interference effect**: More seriously, the temporal context may actively interfere:
- v18 experts specialized on [input, latent] patterns
- Adding prev_latent changes which experts activate
- Experts that learned "when latent=X, predict Y" now activate in different contexts
- This breaks the careful specialization v18 achieved

---

## Implications for Phase 2

### Should We Proceed to Phase 2?

Phase 2 would add explicit W_temporal weights per-expert, creating a direct mechanism for temporal learning:

```python
# Phase 2 proposal
temporal_contrib = W_temporal[idx] @ prev_latent
pred_latent = pred_latent + temporal_contrib
```

**Arguments FOR Phase 2**:
1. Addresses the "no learning mechanism" problem directly
2. v2 proved W_temporal works (53.6% on fibonacci)
3. Phase 1 failure may be due to lack of explicit temporal weights
4. Expert modularity might prevent W_temporal interference

**Arguments AGAINST Phase 2**:
1. Phase 1's performance degradation suggests temporal info interferes with expert selection
2. If experts can't effectively use temporal context even when available, adding more weights won't help
3. Increased parameter count may cause training instability
4. v2's success may be specific to dense architecture, not transferable to sparse experts

### Recommendation

**PROCEED CAUTIOUSLY to Phase 2, with modified expectations**:

1. **Reduce temporal_weight first**: Try temporal_weight=0.25, 0.5 to see if weaker temporal context helps
2. **If still no improvement, abandon hybrid approach**: Temporal and expert mechanisms may be incompatible
3. **If slight improvement, proceed to Phase 2**: But expect gains closer to 1-3%, not 10%+

---

## Alternative Explanations

### Hypothesis 1: Insufficient Training Time

**Claim**: 15 epochs isn't enough for experts to learn new d_model=24 space

**Test**: Run v22 with 30 epochs on fibonacci task
**Expected if true**: Performance improves significantly with more training

### Hypothesis 2: Initialization Mismatch

**Claim**: W_in initialized for 24-dim space but optimal initialization may differ

**Test**: Try different initialization scales (0.05, 0.2 instead of 0.1)
**Expected if true**: Different initialization improves performance

### Hypothesis 3: Temporal Weight Too High

**Claim**: temporal_weight=1.0 gives prev_latent equal weight to current latent, too strong

**Test**: Try temporal_weight=0.25, 0.5, 0.75
**Expected if true**: Lower weights maintain v18 performance or improve slightly

---

## Next Steps

### Option A: Hyperparameter Tuning (2-3 hours)

Test if Phase 1 can be salvaged:
1. temporal_weight: [0.25, 0.5, 0.75, 1.5]
2. More epochs: [30, 50] on fibonacci only
3. Initialization scale: [0.05, 0.15, 0.2]

**Success criteria**: If ANY config achieves fibonacci ≥15%, proceed to Phase 2
**Failure criteria**: If all configs ≤10%, abandon hybrid approach

### Option B: Direct to Phase 2 (3-4 hours)

Add explicit W_temporal weights immediately, test if learning mechanism helps

### Option C: Abandon Hybrid (0 hours)

Accept that temporal memory and expert selection are incompatible mechanisms

---

## Lessons Learned

1. **Context ≠ Learning**: Making information available doesn't guarantee it will be learned
2. **Sparse routing is fragile**: Changing query space can disrupt learned specializations
3. **Hybrid architectures need careful integration**: Combining mechanisms that work independently may not work together
4. **Empirical validation is essential**: Theoretical analysis predicted success, but experiments showed failure

---

## Conclusion

**v22 Phase 1 failed to improve over v18, suggesting that adding temporal context to the query alone is insufficient for sequence learning while maintaining expert selection benefits.**

The next step should be either:
1. Hyperparameter tuning to test if Phase 1 can be salvaged
2. Proceeding to Phase 2 to add explicit temporal learning weights
3. Abandoning the hybrid approach and exploring alternative architectures

The fibonacci result (7.2% vs v2's 53.6%) indicates a fundamental gap between having temporal context and learning temporal associations. This gap may require explicit W_temporal weights (Phase 2) or may indicate architectural incompatibility between sparse experts and temporal memory.
