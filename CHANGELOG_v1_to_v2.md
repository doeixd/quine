# QSPN v1 → v2 Changelog

## Overview

QSPN v2 represents a major rewrite of the Quinean Self-Organizing Predictive Network with dramatic accuracy improvements from ~15-30% to ~99-100% across all tasks.

### Results Summary

| Task | v1 Accuracy | v2 Accuracy | Improvement |
|------|-------------|-------------|-------------|
| simple_sequence | 16.7% | **100%** | +83.3pp |
| multi_pattern | 25.0% | **100%** | +75.0pp |
| hierarchical | 12.5% | **100%** | +87.5pp |
| noisy_pattern | 29.5% | **99%** | +69.5pp |
| long_range | 12.5% | **100%** | +87.5pp |
| contextual | 16.7% | **100%** | +83.3pp |

---

## Major Architectural Changes

### 1. Input/Output Node Separation (CRITICAL)

**v1 Problem:** Peripheral nodes served dual purpose - they received input AND were used for prediction. The network was essentially trying to reconstruct the current input, not predict the next symbol.

**v2 Solution:** Split peripheral nodes into two distinct groups:
- **Input nodes** (positions 0 to n_symbols): Clamped to current symbol
- **Output nodes** (positions n_symbols to 2*n_symbols): Predict next symbol

```python
# v1 Node Layout:
# [0, n_peripheral) = peripheral (input AND output)
# [n_peripheral, n_peripheral + n_homeostatic) = homeostatic
# [n_peripheral + n_homeostatic, ...) = core/internal

# v2 Node Layout:
# [0, n_symbols) = INPUT nodes (receive current symbol)
# [n_symbols, 2*n_symbols) = OUTPUT nodes (predict next symbol)
# [2*n_symbols, 2*n_symbols + n_homeostatic) = homeostatic
# [2*n_symbols + n_homeostatic, ...) = core/internal
```

**Impact:** This single change was the most critical. The network can now actually learn sequence prediction.

### 2. Temporal Memory (W_temporal)

**v1 Problem:** Network had no explicit memory of previous timesteps. For sequence prediction, you need to know what came before.

**v2 Solution:** Added a third weight matrix `W_temporal` that connects activations from timestep t-1 to predictions at timestep t.

```python
# v2 NetworkState includes:
W_temporal: jnp.ndarray      # [max_nodes, max_nodes]
prev_values: jnp.ndarray     # [max_nodes] - activations from t-1

# Prediction now includes temporal component:
def compute_predictions(state):
    raw_current = jnp.dot(state.values, state.W_td)
    raw_temporal = jnp.dot(state.prev_values, state.W_temporal)
    return jax.nn.sigmoid(raw_current + raw_temporal)
```

**Impact:** Enables learning of sequential dependencies - knowing "I saw X" helps predict "next will be Y".

### 3. Fixed Genesis (Network Growth)

**v1 Problem:** Networks rarely grew. Genesis was too conservative:
- `error_threshold=0.3` (too high)
- `genesis_prob=0.1` (too low)
- Some tasks showed 0 nodes spawned

**v2 Solution:** Much more aggressive genesis parameters:
- `error_threshold=0.06` (8x more sensitive)
- `genesis_prob=0.3` (3x more likely)
- `persistence_decay=0.85` (faster error accumulation)

```python
# v1 Config
error_threshold: float = 0.3
genesis_prob: float = 0.1
persistence_decay: float = 0.95

# v2 Config  
error_threshold: float = 0.06  # MUCH lower
genesis_prob: float = 0.3      # MUCH higher
persistence_decay: float = 0.85  # Faster accumulation
```

**Impact:** Networks now reliably grow from 30 → 96 nodes, spawning 66+ new nodes per task.

---

## Function Signature Changes

### step() Function

**v1:**
```python
@partial(jit, static_argnums=(4,))
def step(state, external_input, homeostatic_state, key, config):
```

**v2:**
```python
@partial(jit, static_argnums=(4,))
def step(state, current_input, target, homeostatic_state, config, key):
```

**Changes:**
1. Renamed `external_input` → `current_input` for clarity
2. Added `target` parameter (the next symbol to predict)
3. Swapped `key` and `config` positions (config must be static for JIT)

**Gotcha:** Calls to `step()` must update argument order!

### Removed: is_peripheral

**v1:** `state.is_peripheral` (boolean mask)

**v2:** Replaced with `state.is_input` and `state.is_output` (two separate masks)

```python
# v1
state.is_peripheral  # True for positions [0, n_peripheral)

# v2
state.is_input       # True for positions [0, n_symbols)
state.is_output      # True for positions [n_symbols, 2*n_symbols)
```

---

## Hyperparameter Changes

| Parameter | v1 Default | v2 Default | Rationale |
|-----------|-----------|-----------|-----------|
| `n_peripheral` | 16 | N/A (removed) | Split into input/output |
| `n_symbols` | N/A | 8 | Vocabulary size |
| `n_initial_core` | 8 | 12 | More initial capacity |
| `settling_steps` | 10 | 15 | Better equilibrium |
| `settling_rate` | 0.2 | 0.25 | Faster settling |
| `damping` | 0.1 | 0.08 | Less dampening |
| `base_learning_rate` | 0.1 | 0.12 | Slightly faster learning |
| `centrality_scale` | 1.0 | 0.8 | Less aggressive protection |
| `weight_decay` | 0.999 | 0.9998 | Slower decay (preserve structure) |
| `temporal_lr` | N/A | 0.08 | New: temporal weight LR |
| `error_threshold` | 0.3 | 0.06 | Much more sensitive genesis |
| `persistence_decay` | 0.95 | 0.85 | Faster error accumulation |
| `genesis_prob` | 0.1 | 0.3 | Much more likely to spawn |
| `init_weight_scale` | 0.1 | 0.2 | Stronger initial connections |
| `inactivity_threshold` | 100 | 300 | More patient before pruning |
| `utility_threshold` | -0.5 | -3.0 | More forgiving |

---

## Settling Dynamics Improvements

### v1 Settling
```python
# Simple prediction pull
activation_pull = predictions * 0.3
delta_v = activation_pull + settling_rate * (errors - damping * error_i_cause)
```

### v2 Settling
```python
# Stronger prediction pull + temporal pull
activation_pull = predictions * 0.4  # Stronger
temporal_pull = jnp.dot(state.prev_values, state.W_temporal) * 0.2  # NEW
delta_v = activation_pull + temporal_pull + settling_rate * (errors - damping * error_i_cause)
```

**Impact:** Internal nodes activate more reliably and incorporate temporal context.

---

## Error Computation Changes

### v1 Error
```python
def compute_errors(state, external_input, config):
    # Peripheral nodes: error vs external input
    # Internal nodes: error vs bottom-up signal
    reality = jnp.where(state.is_peripheral, external_padded, bottom_up)
    errors = reality - predictions
```

### v2 Error
```python
def compute_errors(state, target, config):
    # Output nodes: error vs TARGET (next symbol) - this is key!
    # Internal nodes: error vs bottom-up signal
    # Input nodes: zero error (just clamped)
    reality = jnp.where(state.is_output, target_padded, bottom_up)
    errors = jnp.where(state.is_input, 0.0, reality - predictions)
```

**Key difference:** Output nodes are compared against the TARGET (next symbol), not the current input. This is what enables learning to predict.

---

## JIT Compilation Gotchas

### Issue 1: For loops in initialize_network

**v1 Problem:**
```python
# This BREAKS JIT compilation
for i in range(n_input):
    for j in range(homeo_end, core_end):
        input_to_core = input_to_core.at[i, j].set(
            random.normal(keys[3], ()).item() * 0.3  # .item() breaks JIT!
        )
```

**v2 Solution:**
```python
# Vectorized with masks - JIT compatible
input_mask = jnp.arange(max_n) < input_end
core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
input_to_core_mask = input_mask[:, None] & core_mask[None, :]
input_to_core = random.normal(keys[3], (max_n, max_n)) * 0.3 * input_to_core_mask
```

### Issue 2: Key must not be in static_argnums

**Problem:** JAX random keys are arrays and cannot be hashed for JIT static args.

**v1 Issue:**
```python
@partial(jit, static_argnums=(4,))  # 4 was 'key'
def step(state, input, homeo, key, config):  # WRONG: key at position 4
```

**v2 Solution:**
```python
@partial(jit, static_argnums=(4,))  # 4 is now 'config'
def step(state, input, target, homeo, config, key):  # Config at 4, key at 5
```

---

## Parameter Counting (For Fair Comparison)

### v1 Parameter Count
```python
def count_qspn_parameters(state):
    active_mask = state.active[:, None] & state.active[None, :]
    n_weights = int(jnp.sum(active_mask)) * 2  # W_td + W_bu
    return n_weights
```

### v2 Parameter Count
```python
def count_qspn_v2_parameters(state):
    active_mask = state.active[:, None] & state.active[None, :]
    n_connections = int(jnp.sum(active_mask))
    n_weights = n_connections * 3  # W_td + W_bu + W_temporal
    return n_weights
```

**Impact:** v2 has 50% more parameters due to W_temporal. Transformer comparison must account for this.

---

## New Tracking: genesis_count

**v2 Addition:** Track how many nodes have been spawned for debugging.

```python
# In NetworkState
genesis_count: jnp.ndarray  # Scalar, increments on each spawn

# In genesis()
new_genesis_count = lax.cond(
    should_spawn,
    lambda x: x + 1,
    lambda x: x,
    state.genesis_count
)
```

**Usage:**
```python
stats = get_network_stats(state, config)
print(f"Nodes spawned: {stats['genesis_count']}")
```

---

## Files Changed

| File | Status | Description |
|------|--------|-------------|
| `qspn.py` | Unchanged | Original v1 implementation |
| `qspn_v2.py` | **NEW** | Complete rewrite with all improvements |
| `run_experiments.py` | Unchanged | Runs v1 experiments |
| `run_experiments_v2.py` | **NEW** | Runs v2 experiments |
| `run_comparison_v2.py` | **NEW** | Fair comparison with matched params |
| `tasks.py` | Unchanged | Task definitions work with both versions |
| `transformer_baseline.py` | Unchanged | Baseline model |

---

## Migration Guide

To migrate code from v1 to v2:

1. **Import from qspn_v2:**
   ```python
   from qspn_v2 import Config, NetworkState, initialize_network, step
   ```

2. **Update Config:**
   ```python
   # Remove n_peripheral, add n_symbols
   config = Config(n_symbols=8, ...)
   ```

3. **Update step() calls:**
   ```python
   # v1
   state = step(state, input, homeo, key, config)
   
   # v2
   state = step(state, current_input, target, homeo, config, key)
   ```

4. **Update node masks:**
   ```python
   # v1
   if state.is_peripheral[i]: ...
   
   # v2
   if state.is_input[i]: ...
   if state.is_output[i]: ...
   ```

5. **Get predictions:**
   ```python
   # v2 - use dedicated function
   output_logits = get_output_predictions(state, config)
   predicted_symbol = jnp.argmax(output_logits)
   ```

---

## Lessons Learned

1. **Architecture matters more than hyperparameters.** The input/output separation was the critical fix, not parameter tuning.

2. **Growth mechanisms need to be aggressive.** Conservative genesis parameters led to networks that never grew.

3. **Temporal memory is essential for sequences.** Without explicit memory of previous states, the network cannot learn patterns.

4. **JIT compilation is strict.** No Python for-loops over arrays, no `.item()` calls, and careful placement of static args.

5. **Measure what you want to optimize.** v1 measured error but the task required accuracy. v2 tracks both.
