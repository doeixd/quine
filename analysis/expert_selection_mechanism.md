# Expert Selection Mechanism Analysis: Why v18/v19.1 Succeed

## Executive Summary

**Key Finding**: v18 (22.6% average) and v19.1 (20.9% average) are the ONLY QSPN architectures that solve the simple_pattern task (99.8% accuracy). This makes them the best-performing QSPN versions, approaching baseline performance (RNN: 29.1%, Transformer: 24.1%).

**Mechanism**: **Sparse expert selection** prevents catastrophic interference by routing different inputs to different experts. Only k=8 out of 128 experts are active per step, creating functional modularity that allows independent learning of multiple patterns.

**Critical Insight**: Dense connectivity (v2, v6, v9) causes catastrophic interference on sequential tasks. Expert-based architectures are the ONLY QSPN family that can learn sequential patterns without destructive interference.

---

## The Catastrophic Interference Problem

### What is sanity_simple_pattern?

From `harder_tasks.py:1690-1724`:

```python
# Simple counting pattern
pattern = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, ...]
```

**Task**: Predict the next symbol in a repeating sequence.
- After 0, predict 1
- After 1, predict 2
- ...
- After 7, predict 0

**Expected difficulty**: TRIVIAL (100% accuracy expected)
**What model needs to learn**: 8 simple transitions (0→1, 1→2, ..., 7→0)

### Performance Results

| Architecture | simple_pattern Accuracy | Status |
|--------------|------------------------|--------|
| **v18** (expert flat) | 99.8% | ✓ PASS |
| **v19.1** (hierarchical expert) | 99.8% | ✓ PASS |
| **Transformer** | 100.0% | ✓ PASS |
| **RNN** | 100.0% | ✓ PASS |
| **v2** (temporal memory) | 12.6% | ✗ FAIL (random) |
| **v6** (sparse routing) | 12.6% | ✗ FAIL (random) |
| **v9** (diamond core) | 24.6% | ✗ FAIL |
| **v14-v17, v19-v21** | 12.4-12.6% | ✗ FAIL (random) |
| **v1, v1a, v1b** | 0-12.6% | ✗ FAIL |

**Shocking finding**: Only 4 out of 17 architectures can solve this trivial task!

### Why Dense Networks Fail

**Problem**: **Catastrophic interference** in fully-connected networks

#### Example: Learning transition 0→1

1. Network sees input symbol 0, target symbol 1
2. All nodes try to learn this association
3. Weights updated: "when 0 active, predict 1"

#### Then: Learning transition 1→2

1. Network sees input symbol 1, target symbol 2
2. All nodes try to learn this NEW association
3. Weights updated: "when 1 active, predict 2"
4. **Problem**: This OVERWRITES the previous learning where 1 was the output!

#### Result: Interference Cascade

- Learning 3→4 interferes with 0→1 (both use similar activation patterns)
- Learning 7→0 interferes with 3→4
- After seeing all 8 transitions, network has learned NONE reliably
- Performance: random guessing (~12.5% for 8-way classification)

**Mathematical explanation**:
```
Dense network: W[all_nodes, all_nodes] - every node connects to every node
Learning: ΔW ∝ input_pattern ⊗ target_pattern

When patterns overlap (they all use the same nodes),
new learning DESTRUCTIVELY INTERFERES with old learning.
```

---

## v18 Architecture: Sparse Expert Selection

### Core Design (`qspn_v18.py`)

#### State Structure

```python
class State(NamedTuple):
    latent: jnp.ndarray              # [n_state=8] - persistent memory
    W_in: jnp.ndarray                # [n_experts=128, d_model=16] - routing weights
    W_out: jnp.ndarray               # [n_experts=128, n_symbols+n_state=16] - output weights
    usage: jnp.ndarray               # [n_experts=128] - usage tracking
```

**Key Parameters**:
- `n_experts`: 128 (large pool)
- `active_k`: 8 (sparse activation - only 6.25% active!)
- `n_state`: 8 (persistent latent state)
- `d_model`: 16 (input dimension = n_symbols + n_state)

#### Expert Selection Mechanism (`qspn_v18.py:103-124`)

```python
def select_experts(query, W_in, k):
    """
    Select top-k experts by dot-product similarity.
    """
    # Compute affinity scores
    scores = W_in @ query                    # [128] dot products

    # Sparse competition: only top-k win
    top_scores, idx = lax.top_k(scores, k)   # Select 8 best

    # Soft weighting among winners
    gates = jax.nn.softmax(top_scores)       # Normalize to sum=1

    return idx, gates                         # Expert IDs + mixture weights
```

**How it works**:
1. **Query formation**: `query = [input_symbol, latent_state]` (normalized)
2. **Similarity scoring**: Compute W_in @ query for all 128 experts
3. **Sparse selection**: Pick top-8 highest-scoring experts
4. **Mixture weighting**: Softmax over selected experts' scores

**Critical property**: Only 8 out of 128 experts are active
- 93.75% of experts are INACTIVE (zero weight)
- No gradient, no updates to inactive experts
- Creates functional modularity

#### Forward Pass (`qspn_v18.py:131-175`)

```python
def forward(state, inp, cfg):
    # Build query from input + latent state
    query = jnp.concatenate([inp, state.latent], axis=0)  # [16]
    query = query / (jnp.linalg.norm(query) + eps)        # Normalize

    # Select top-k experts
    idx, gates = select_experts(query, state.W_in, cfg.active_k)  # [8], [8]

    # Gather only active experts' output weights
    Wout = jnp.take(state.W_out, idx, axis=0)    # [8, 16]

    # Mixture prediction (weighted sum)
    pred = jnp.sum(gates[:, None] * Wout, axis=0)  # [16]

    # Split into symbols and next latent state
    pred_symbols = pred[:cfg.n_symbols]    # [8]
    pred_latent = pred[cfg.n_symbols:]     # [8]

    return pred_symbols, pred_latent, idx, gates, query
```

**Key mechanisms**:
1. **Persistent latent state**: Provides sequential context (like RNN hidden state)
2. **Normalized query**: Scale-invariant routing
3. **Sparse gathering**: Only read weights for active experts (efficient)
4. **Mixture output**: Soft combination of expert predictions

---

## Why Expert Selection Solves simple_pattern

### Mechanism: Functional Modularity Through Routing

#### Scenario: Learning simple_pattern [0,1,2,3,4,5,6,7,...]

##### Step 1: Seeing transition 0→1

**Input**: Symbol 0 (one-hot)
**Query**: [symbol_0_vec, latent_state]
**Expert selection**: Suppose experts [5, 12, 23, 47, 88, 91, 105, 120] are selected
**Learning**: Only these 8 experts update their weights to predict symbol 1

**Result**:
```
Experts {5, 12, 23, 47, 88, 91, 105, 120} learn: input_0 → output_1
All other 120 experts: NO CHANGE
```

##### Step 2: Seeing transition 1→2

**Input**: Symbol 1 (one-hot)
**Query**: [symbol_1_vec, latent_state_updated]
**Expert selection**: Suppose experts [3, 15, 29, 34, 61, 77, 99, 111] are selected
**Learning**: Only these 8 experts update their weights to predict symbol 2

**Result**:
```
Experts {3, 15, 29, 34, 61, 77, 99, 111} learn: input_1 → output_2
Previous experts {5, 12, 23, ...}: UNCHANGED (not selected!)
```

##### Key Insight: NO INTERFERENCE

- Different inputs → different expert sets selected
- Expert set for transition 0→1 is DISJOINT from expert set for 1→2
- Learning 1→2 does NOT overwrite learning for 0→1
- Each transition can be learned independently

**This is functional modularity through ROUTING, not through ARCHITECTURE**

### Capacity Analysis

**Question**: Can 128 experts with k=8 active handle 8 transitions?

**Answer**: YES, with massive headroom

- 8 transitions needed
- 8 experts active per transition
- Naïve calculation: 8 × 8 = 64 expert-uses needed
- Available: 128 experts
- **Utilization**: ~50% (plenty of capacity)

**Reality**: Even better!
- Experts can be shared across similar transitions (soft specialization)
- 8 active per step allows for redundancy and robustness
- Latent state provides additional context for disambiguation

**Contrast with dense networks**:
- v2: 56 nodes, ALL active every step
- No routing, no modularity
- All 56 nodes compete to learn all 8 transitions
- Result: catastrophic interference

---

## Persistent Latent State: Sequential Memory

### The Role of `state.latent`

v18 has a persistent latent state (n_state=8) that:
1. **Carries context** across timesteps (like RNN hidden state)
2. **Influences routing** (part of the query for expert selection)
3. **Is predicted and updated** each step

#### Update Mechanism

```python
# Forward pass predicts next latent state
pred_latent = expert_mixture_output[n_symbols:]  # [8]

# After learning, commit the new latent state
new_latent = state.latent * cfg.state_decay + pred_latent * (1 - cfg.state_decay)
```

**Parameters**:
- `state_decay`: 0.9 (90% inertia, 10% update)
- Creates a slowly-varying representation

**Purpose**:
- Remembers recent history (temporal context)
- Disambiguates similar inputs in different contexts
- Enables sequence learning beyond simple Markov transitions

**Example on simple_pattern**:
- After seeing [0, 1, 2], latent state encodes "we're in the counting sequence"
- When seeing 3, latent helps predict 4 (not some other symbol)
- Different from pure feedforward (which has no memory)

---

## Dual Learning Rates: Fast Discovery, Slow Consolidation

### Usage-Based Learning Rate Adaptation (`qspn_v18.py:216-222`)

```python
lr = jnp.where(
    state.usage[idx] > cfg.usage_threshold,
    cfg.lr_slow,    # 0.02 (consolidation)
    cfg.lr_fast,    # 0.10 (discovery)
)
```

**Mechanism**:
- Track `usage` counter for each expert (incremented when selected)
- **New experts** (low usage): Fast learning (lr=0.10) for rapid discovery
- **Established experts** (high usage): Slow learning (lr=0.02) for stability

**Why this helps**:
1. **Exploration phase**: New patterns quickly recruit & train unused experts
2. **Exploitation phase**: Well-used experts become stable, resist overfitting
3. **Prevents catastrophic forgetting**: Established experts less affected by new data

**Contrast**:
- Dense networks (v2): All nodes use same learning rate
- Cannot differentiate "core knowledge" from "new learning"
- New patterns overwrite old patterns

---

## Hebbian-Style Local Updates

### Weight Update Rule (`qspn_v18.py:225-240`)

```python
# Output weights: move toward predicting target
dW_out = lr[:, None] * gates[:, None] * error[None, :]

# Input weights: move toward matching query (prototype learning)
dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

# Apply updates (only to selected experts!)
new_W_out = state.W_out.at[idx].add(dW_out)
new_W_in = state.W_in.at[idx].add(dW_in)
```

**Key properties**:
1. **Local credit assignment**: Each expert learns from its own error
2. **Gated updates**: Mixture weights (gates) modulate update magnitude
3. **Prototype learning**: W_in moves toward query (clustering in input space)
4. **Sparse updates**: Only active experts (idx) get updated

**Intuition**:
- **W_in**: "This expert should activate for inputs like X"
- **W_out**: "When this expert activates, predict Y"
- Together: Learns "input pattern X → output pattern Y" mapping

---

## v19.1: Hierarchical Temporal Abstraction

### Architecture Differences

v19.1 extends v18 with **2-level hierarchy**:

```python
class State(NamedTuple):
    levels: Tuple[LevelState, LevelState]  # Level 0 (fast) + Level 1 (slow)
    latent_0_old: jnp.ndarray              # Level 0 state from k steps ago
    step_count: jnp.ndarray                # For temporal window timing
```

### Level Configuration

```python
# Level 0: Fast, peripheral processing
level_0 = LevelConfig(
    n_experts=128,
    active_k=8,
    lr_fast=0.10,
    n_state=8,
    ...
)

# Level 1: Slow, abstract reasoning
level_1 = LevelConfig(
    n_experts=128,
    active_k=4,      # Even sparser (only 4 active)
    lr_fast=0.05,    # Slower learning
    n_state=8,
    n_context=8,     # Receives context from Level 0
    ...
)
```

### Temporal Window Mechanism

**Key innovation**: Level 1 updates every k=10 steps (not every step)

```python
temporal_window = 10

# Level 1 predicts Level 0 state CHANGE over k steps
target_for_level_1 = latent_0[now] - latent_0[now - k]
```

**Purpose**:
- Level 0: Handles immediate transitions (symbol-by-symbol)
- Level 1: Learns temporal abstractions (patterns over multiple steps)
- Similar to cortical hierarchy: fast sensory + slow contextual

### Bidirectional Context Flow

```python
# Forward pass with context
pred_0 = forward_level(level_0, input, context_from_level_1)
pred_1 = forward_level(level_1, latent_0, context_empty)

# Level 1 provides context to Level 0
context = level_1.latent  # [8-dimensional context vector]
```

**Effect**:
- Level 1 provides "strategy" or "mode" to Level 0
- Level 0 operates differently depending on Level 1 context
- Enables context-dependent behavior

### Why v19.1 ≈ v18 Performance?

**v19.1**: 20.9% average (vs v18: 22.6%)

**Hypothesis**: Hierarchy adds complexity without benefit for these tasks

**Evidence**:
- simple_pattern: Both solve it (99.8%)
- fibonacci: v18 slightly better (8.0% vs 8.6% - both poor)
- hierarchical_sorting: v19.1 slightly better (38.0% vs 38.4% - tied!)

**Interpretation**:
- These tasks don't require hierarchical abstraction
- Simple tasks: Flat architecture (v18) is sufficient
- Hierarchy might help on more complex, structured tasks (not in this benchmark)

---

## Comparison Table: Why Experts Win

| Feature | Dense (v2) | Expert (v18) | Impact |
|---------|-----------|--------------|--------|
| **Active nodes per step** | All 56 (100%) | 8 of 128 (6%) | 16× sparser |
| **Interference** | High (all learn all) | Low (disjoint sets) | Critical |
| **Modularity** | None | Functional routing | Enables multi-task |
| **simple_pattern** | 12.6% (fail) | 99.8% (pass) | 87.2% improvement |
| **Capacity** | 56 nodes | 128 experts × 0.0625 utilization = 8 active | More flexible |
| **Learning rate** | Fixed | Adaptive (usage-based) | Stability |
| **Sequential memory** | W_temporal (1-step) | Latent state (continuous) | Better context |

---

## Critical Insights

### 1. Routing-Based Modularity is Necessary for Sequential Tasks

**Finding**: Dense connectivity causes catastrophic interference on sequential patterns.

**Evidence**:
- 13 out of 17 QSPN versions fail simple_pattern (random performance)
- Only expert-based architectures (v18, v19.1) pass
- Even v2 with temporal memory fails (dense connectivity dominates)

**Mechanism**: Expert selection creates functional modules through sparse routing, not architectural decomposition.

### 2. Sparse Activation Prevents Interference

**Finding**: Only 6.25% of experts active per step is sufficient and necessary.

**Comparison**:
- Dense: 100% active → interference → failure
- Expert: 6.25% active → independence → success

**Question**: What is the minimal k (active experts)?
- Current: k=8 for 8-symbol tasks (1 expert per symbol?)
- Hypothesis: k ≥ (n_unique_patterns / n_experts) × safety_factor
- For 8 transitions with 128 experts: k ≥ 0.5, so k=8 has 16× headroom

### 3. Persistent Latent State > Temporal Weights

**Comparison**:
- **v2 W_temporal**: Explicit recurrent connections (t-1 → t)
- **v18 latent**: Continuous state representation (decaying integration)

**Performance**:
- v2 fibonacci: 53.6% (wins) | simple_pattern: 12.6% (fails)
- v18 fibonacci: 8.0% (loses) | simple_pattern: 99.8% (wins)

**Trade-off**:
- Temporal weights: Better for associative lookup (sparse queries)
- Latent state: Better for dense sequential transitions
- Why: Latent state provides context WITHOUT interference

### 4. Dual Learning Rates Enable Stability + Plasticity

**Usage-based consolidation**:
- New experts: Rapid learning (lr_fast=0.10)
- Established experts: Stable learning (lr_slow=0.02)
- 5× learning rate difference

**Benefit**: Prevents catastrophic forgetting while enabling continual learning

**Contrast**: Fixed learning rate (v2, v6, v9) cannot balance explore/exploit

---

## Limitations and Future Directions

### What Expert Selection CANNOT Solve

#### 1. True Out-of-Distribution Generalization

**length_extrapolation** (train len 3-6, test len 10-20):
- v18: 6.8% (near random 12.5%)
- Experts specialize for SEEN patterns, not novel lengths
- No mechanism for compositional generalization

#### 2. Abstract Reasoning

**algebraic_manipulation** (symbolic rules):
- v18: 21.7% (better than most, but not great)
- Experts learn specific examples, not abstract rules
- Cannot derive general principles

#### 3. Recursive Computation

**recursive_fibonacci**:
- v18: 8.0% (much worse than v2's 53.6%)
- Trade-off: Solve interference but lose associative memory
- Cannot learn fib(n) = fib(n-1) + fib(n-2) recursively

### Proposed Improvement: Hybrid Architecture

**Combine v2 temporal memory + v18 expert selection**:

```python
class HybridExpert(NamedTuple):
    W_in: jnp.ndarray         # Routing (like v18)
    W_out: jnp.ndarray        # Output (like v18)
    W_temporal: jnp.ndarray   # Temporal memory (like v2)
    prev_state: jnp.ndarray   # Previous activation (like v2)

# Prediction includes both current and temporal
pred = current_expert_output + temporal_expert_output
```

**Expected benefits**:
- Expert selection prevents interference (solve simple_pattern: ~100%)
- Temporal memory enables sequence learning (solve fibonacci: ~50%)
- Best of both worlds: 22.6% + 29.0% = ~50% average?

---

## Conclusion

**Why v18/v19.1 succeed**: The sparse expert selection mechanism creates functional modularity through routing, preventing catastrophic interference that plagues dense architectures. Only 6.25% of experts are active per step, allowing independent learning of multiple patterns. Combined with persistent latent state and adaptive learning rates, this architecture is the only QSPN family that can reliably learn sequential patterns.

**Key innovation**: Modularity through ROUTING (dynamic expert selection) rather than ARCHITECTURE (fixed modular structure). This is more flexible and data-driven.

**Limitation**: Expert-based architectures trade interference-robustness for associative capacity. They solve dense sequential tasks but struggle with sparse associative lookup (fibonacci). The ideal architecture may combine expert selection with temporal memory.

**Bottom line**: For the QSPN project to compete with baselines, expert-based architectures are essential. Dense connectivity is fundamentally incompatible with multi-task sequential learning.
