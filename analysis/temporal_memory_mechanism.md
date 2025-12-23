# Temporal Memory Mechanism Analysis: Why v2/v6 Excel at Fibonacci

## Executive Summary

**Key Finding**: v2/v6 achieve 53.6% on recursive_fibonacci, **outperforming even the RNN baseline** (49.4%). This is due to their unique **temporal memory** architecture (`W_temporal`) that learns sequence-based associations between previous states and current predictions.

**Mechanism**: Temporal connections enable the network to learn "after seeing symbol X at t-1, predict symbol Y at t". On fibonacci, this translates to associative memory: "after seeing n, predict fib(n)".

**Limitation**: This is NOT true recursive computation. The 53.6% OOD accuracy represents partial generalization through interpolation, not understanding of the recursive rule.

---

## Architecture Overview

### v2 NetworkState Structure

From `qspn_v2.py:29-58`, v2 introduces two critical components:

```python
class NetworkState(NamedTuple):
    # ... standard spatial weights ...
    W_td: jnp.ndarray            # Top-down (prediction) weights
    W_bu: jnp.ndarray            # Bottom-up (error propagation) weights

    # TEMPORAL MEMORY (new in v2)
    W_temporal: jnp.ndarray      # Connections from t-1 to t [max_nodes, max_nodes]
    prev_values: jnp.ndarray     # Previous timestep activations [max_nodes]
```

**Key Innovation**: Recurrent connections that connect the previous timestep to the current one.

---

## Initialization (`qspn_v2.py:143`)

```python
W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.5
```

**Parameters**:
- `init_weight_scale`: 0.2 (from Config)
- Temporal weights initialized to ~0.1 (half of spatial weights)
- Applied to all active nodes (input, output, core)

**Philosophy**: Start with weak temporal connections, let learning strengthen useful patterns.

---

## Prediction with Temporal Context

### Forward Pass (`qspn_v2.py:216-228`)

```python
def compute_predictions(state: NetworkState) -> jnp.ndarray:
    """
    prediction_i = σ(Σ_j W_td[j, i] * value_j + Σ_j W_temporal[j, i] * prev_value_j)
    """
    # Current state contribution (spatial)
    raw_current = jnp.dot(state.values, state.W_td)

    # Previous state contribution (temporal memory)
    raw_temporal = jnp.dot(state.prev_values, state.W_temporal)

    # Combine both sources
    raw = raw_current + raw_temporal
    return jax.nn.sigmoid(raw)
```

**Mechanism**:
1. **Spatial prediction**: `W_td` predicts based on current network state
2. **Temporal prediction**: `W_temporal` predicts based on previous network state
3. **Combined**: Both sources are linearly combined, then passed through sigmoid

**Intuition**: The network can now ask:
- "What do I expect given the current input?" (spatial)
- "What do I expect given what I saw before?" (temporal)

---

## Learning: Hebbian Temporal Updates

### Weight Update Rule (`qspn_v2.py:368-374`)

```python
# Temporal weight updates: connect previous activations to current errors
delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * config.temporal_lr / config.base_learning_rate

# Apply updates with weight decay
new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
```

**Parameters**:
- `temporal_lr`: 0.08 (67% of base_learning_rate 0.12)
- `weight_decay`: 0.9998 (very slow decay, preserves learned patterns)

**Update Rule**:
```
ΔW_temporal[i, j] ∝ prev_value[i] * error[j] * learning_rate
```

**Interpretation**:
- If node `i` was active at t-1, and node `j` has prediction error at t
- Strengthen connection W_temporal[i → j]
- Next time `i` is active, it will better predict `j`'s value

**This is Hebbian learning across time**: "neurons that fire together (across timesteps) wire together"

---

## Why This Works for Fibonacci

### Task Structure (`harder_tasks.py:1282-1348`)

**Training Data** (n=0 to 7):
```
Sequence: [QUERY, n, ANSWER, fib(n), QUERY, n+1, ANSWER, fib(n+1), ...]
Example:  [QUERY, 5, ANSWER, 5, QUERY, 6, ANSWER, 8, ...]

Pattern to learn: After seeing "n", predict "fib(n)"
```

**Test Data** (n=8 to 14, OOD):
```
Sequence: [QUERY, 8, ANSWER, 21, QUERY, 9, ANSWER, 34, ...]
```

### Temporal Memory Learning Process

#### Phase 1: Associative Learning (Training)

For each fibonacci query:
1. **t=0**: Network sees `QUERY` token
2. **t=1**: Network sees `n` (e.g., 5)
3. **t=2**: Network sees `ANSWER` token
4. **t=3**: Network should predict `fib(n)` (e.g., 5)

**Key temporal pattern**:
- `prev_values[t-1]` contains encoding of `n` (input nodes active for symbol 5)
- `errors[t]` contains prediction error for output (should be 5)
- `W_temporal[input_n → output]` gets strengthened

**Result**: W_temporal learns direct associative mappings:
```
W_temporal[symbol_0] → predicts fib(0)=0
W_temporal[symbol_1] → predicts fib(1)=1
W_temporal[symbol_2] → predicts fib(2)=1
W_temporal[symbol_3] → predicts fib(3)=2
...
W_temporal[symbol_7] → predicts fib(7)=13
```

#### Phase 2: OOD Generalization (Testing)

**Question**: How does it achieve 53.6% on n=8-14 (never seen)?

**Hypothesis 1: Interpolation/Extrapolation**
- Temporal weights form a learned lookup table
- For n=8 (OOD), network might:
  - Partially activate similar patterns from n=7
  - Interpolate between nearby values
  - Get partially correct predictions

**Hypothesis 2: Core Node Mediation**
- Core nodes (not just input→output) also learn temporal patterns
- Multi-step temporal propagation allows richer representations
- Some core nodes might encode "fibonacci-ness"

**Evidence**:
- 53.6% is well above random (25% for 4-way prediction)
- But well below perfect (100%)
- Suggests partial, not complete, generalization

---

## Comparison to Other Architectures

### v2/v6 vs v1 (No Temporal Memory)

| Architecture | recursive_fibonacci | Mechanism |
|--------------|---------------------|-----------|
| **v1** | 25.0% | Spatial only, no sequence memory |
| **v2/v6** | 53.6% | Temporal memory enables sequence learning |

**Difference**: 28.6 percentage points
**Conclusion**: Temporal memory is CRITICAL for sequence tasks

### v2/v6 vs RNN Baseline

| Architecture | recursive_fibonacci | Mechanism |
|--------------|---------------------|-----------|
| **v2/v6** | 53.6% | Explicit temporal weights, Hebbian learning |
| **RNN** | 49.4% | Recurrent hidden state, backprop through time |

**Shocking Finding**: v2/v6 **OUTPERFORM RNN** by 4.2 percentage points!

**Why might this be?**
1. **Explicit temporal connections**: W_temporal directly connects t-1 to t
2. **Hebbian learning**: Local, stable updates (vs gradient descent)
3. **No vanishing gradients**: Direct connections prevent gradient issues
4. **Task fit**: Associative memory is well-suited for this lookup pattern

---

## Why v6 = v2 (Identical Performance)

### Code Analysis (`qspn_v6_sparse_routing.py`)

```python
# v6 sparse routing - but dynamics are identical!
import qspn_v2 as v2

def step(state, sensory_input, homeostatic_input, config):
    # v6 just wraps v2.step()!
    return v2.step(state, sensory_input, homeostatic_input, config)
```

**Finding**: v6 uses **sparse initialization** but **v2 dynamics**

**Result**: Identical performance across ALL tasks
- Same temporal memory mechanism
- Same settling and learning rules
- Only difference: initial weight sparsity (irrelevant after training)

---

## Limitations and Failure Modes

### What Temporal Memory CANNOT Do

#### 1. True Recursive Computation
- **Cannot**: Learn fib(n) = fib(n-1) + fib(n-2) as an algorithm
- **Can only**: Memorize associations between n and fib(n)
- **Evidence**: 53.6% on OOD (interpolation), not 100% (algorithm)

#### 2. Long Sequences
- **Cannot**: Handle dependencies beyond t-1
- **Limitation**: W_temporal only looks 1 step back
- **Workaround**: Core nodes can propagate info, but limited capacity

#### 3. Compositional Generalization
- **Cannot**: Combine learned sub-patterns in novel ways
- **Evidence**: Poor on length_extrapolation (8.4%), algebraic (0%)
- **Reason**: Associative memory, not compositional structure

### Why v2/v6 Fail Other Tasks

#### sanity_simple_pattern (12.6% - FAIL)
```
Pattern: [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, ...]
```

**Problem**: **Catastrophic interference**
- W_temporal must learn 8 transitions: 0→1, 1→2, 2→3, ..., 7→0
- Dense connectivity means all nodes try to learn all transitions
- Learning 3→4 interferes with 0→1
- Result: Random-level performance

**Why fibonacci works but simple_pattern fails?**
- Fibonacci: Sparse associations (only 8 queries in random order)
- Simple_pattern: Dense sequential transitions (every step matters)
- Dense networks cannot handle sequential dependencies without interference

---

## Settling Dynamics with Temporal Context

### Modified Settling (`qspn_v2.py:294`)

```python
# Temporal pull: internal nodes influenced by previous state
temporal_pull = jnp.dot(state.prev_values, state.W_temporal) * 0.2
```

**During settling** (finding equilibrium):
- Standard settling: nodes move toward spatial predictions
- **Temporal settling**: nodes ALSO pulled toward temporal predictions
- Weight: 0.2 (20% influence)

**Effect**: Network state influenced by both:
1. Current input (spatial)
2. Previous state (temporal)

**Benefit**: Stabilizes predictions for sequential patterns

---

## Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `temporal_lr` | 0.08 | Learning rate for temporal weights |
| `base_learning_rate` | 0.12 | Spatial weight learning rate |
| `weight_decay` | 0.9998 | Very slow decay (preserve learned patterns) |
| `init_weight_scale` | 0.2 | Initial weight magnitude |
| `W_temporal init` | 0.1 | Half of spatial (start weak, learn strong) |

**Design choice**: Temporal learning slightly slower (67% of spatial) to prevent overfitting to temporal patterns.

---

## Critical Insights

### 1. Associative Memory ≠ Recursive Computation
- v2/v6 learn a **lookup table** (n → fib(n))
- NOT the recursive rule fib(n) = fib(n-1) + fib(n-2)
- 53.6% represents **interpolation**, not **algorithm learning**

### 2. Temporal Memory Beats RNN on Specific Tasks
- Fibonacci: **v2/v6 win** (53.6% vs 49.4%)
- Why: Direct temporal connections better for associative patterns
- Limitation: RNN still wins overall (29.1% vs 22.0% average)

### 3. Single-Step Temporal Horizon is Limiting
- W_temporal only connects t-1 to t
- Cannot handle longer-range dependencies
- For tasks needing t-5 or t-10 context, temporal memory fails

### 4. Dense Connectivity is the Achilles Heel
- Temporal memory works for sparse associations (fibonacci queries)
- **Fails catastrophically** for dense sequential patterns (simple_pattern)
- Reason: Interference in fully-connected architecture

---

## Recommendations for Future Work

### Hybrid Architecture: v2 Temporal + v18 Experts
Combine the strengths:
- **v2 temporal memory**: Sequence learning
- **v18 expert selection**: Prevent interference

**Proposed architecture**:
```
1. Sparse expert pool (128 experts, k=8 active)
2. Each expert has W_temporal (temporal memory)
3. Expert selection based on current + previous state
4. Predict using active experts' temporal patterns
```

**Expected benefit**:
- Expert modularity prevents interference (solve simple_pattern)
- Temporal memory enables sequence learning (maintain fibonacci performance)
- **Potential**: 53.6% fibonacci + 100% simple_pattern

### Multi-Step Temporal Memory
**Current**: W_temporal connects only t-1 to t
**Proposed**: W_temporal_k connects t-k to t for k=1,2,3,...

**Benefits**:
- Capture longer-range dependencies
- Better on tasks requiring multi-step context

**Risks**:
- More parameters, harder to train
- Potential for overfitting

---

## Conclusion

**Why v2/v6 excel at fibonacci**: The temporal memory mechanism (`W_temporal`) learns direct associative mappings between input sequences and outputs. Through Hebbian learning across time, the network builds a lookup table that maps "after seeing n, predict fib(n)". This associative memory enables 53.6% accuracy on out-of-distribution fibonacci values (n=8-14), beating even the RNN baseline (49.4%).

**Limitations**: This is NOT algorithmic learning. The network cannot derive the recursive rule or compose sub-patterns. It fails catastrophically on dense sequential tasks (simple_pattern: 12.6%) due to interference in its fully-connected architecture.

**Key takeaway**: Temporal memory is a powerful mechanism for sequence learning but requires **modular architecture** (like expert selection) to prevent catastrophic interference.
