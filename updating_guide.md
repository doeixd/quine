# Modernizing the Quinean Self-Organizing Predictive Network

## A Technical Guide to Enhancing QSPN with Modern ML Techniques

### Document Purpose

This document provides detailed specifications for enhancing the QSPN architecture with modern machine learning techniques while preserving its core Quinean philosophical character. Each enhancement includes:

- **Why**: Philosophical and practical motivation
- **What**: Technical specification
- **How**: Implementation details with code
- **Test**: Verification strategies
- **Risk**: What could go wrong / what to watch for

The guiding principle: **Every addition must preserve the Quinean character.** The interesting thing about QSPN is its *constraints*—beliefs as dispositions, centrality as protection, holistic revision. Enhancements should amplify these properties, not obscure them.

---

## Table of Contents

1. [Attention-Modulated Connectivity](#1-attention-modulated-connectivity)
2. [Residual/Skip Connections](#2-residualskip-connections)
3. [Normalization Layers](#3-normalization-layers)
4. [Adaptive Optimizers](#4-adaptive-optimizers)
5. [Sparse and Local Connectivity](#5-sparse-and-local-connectivity)
6. [Gating Mechanisms](#6-gating-mechanisms)
7. [Mixture of Experts / Conditional Computation](#7-mixture-of-experts--conditional-computation)
8. [Precision Weighting](#8-precision-weighting)
9. [Contrastive Learning](#9-contrastive-learning)
10. [Meta-Learned Genesis](#10-meta-learned-genesis)
11. [Integration Strategy](#11-integration-strategy)
12. [Experimental Protocol](#12-experimental-protocol)

---

## 1. Attention-Modulated Connectivity

### 1.1 Why (Philosophy)

In the current QSPN, connections are fixed once established. Weight W_td[i,j] always contributes the same way regardless of context. But Quinean beliefs should be *dispositional*—they activate differently depending on circumstances.

Consider "bank": the disposition to assent depends on context (river vs. finance). A fixed weight can't capture this. We need connectivity that's *structurally* fixed (the connection exists) but *functionally* dynamic (its influence varies).

This maps to Quine's observation that the same sentence can participate in different inferential patterns depending on context. The web's structure is stable, but activation flow is context-sensitive.

### 1.2 What (Specification)

Add an attention mechanism that modulates connection strength based on current activation patterns:

```
effective_weight[i,j] = W_td[i,j] * attention_score(v_i, v_j)
```

The attention score computes compatibility between source and target nodes. High compatibility = full connection strength. Low compatibility = attenuated connection.

### 1.3 How (Implementation)

```python
@partial(jit, static_argnums=(1,))
def compute_attention_scores(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    Compute pairwise attention scores between all nodes.
    
    Uses learned query/key projections per node.
    Returns: [max_nodes, max_nodes] attention matrix
    """
    # Each node has a learned query and key vector
    # For simplicity, derive from node's connectivity pattern
    
    # Query: what am I looking for?
    queries = jnp.dot(state.W_td, state.values)  # [max_nodes]
    
    # Key: what do I offer?
    keys = jnp.dot(state.W_bu.T, state.values)  # [max_nodes]
    
    # Attention score: compatibility between query_i and key_j
    # Using additive attention for simplicity
    scores = queries[:, None] + keys[None, :]  # [max_nodes, max_nodes]
    
    # Normalize per target node (softmax over sources)
    # But preserve sparsity: only attend where connections exist
    connection_mask = jnp.abs(state.W_td) > 0.01
    scores = jnp.where(connection_mask, scores, -1e9)
    attention = jax.nn.softmax(scores, axis=0)
    
    # Zero out where no connection exists
    attention = jnp.where(connection_mask, attention, 0.0)
    
    return attention


@partial(jit, static_argnums=(1,))
def compute_predictions_with_attention(
    state: NetworkState, 
    config: Config
) -> jnp.ndarray:
    """
    Top-down prediction with attention-modulated weights.
    """
    attention = compute_attention_scores(state, config)
    
    # Modulate weights by attention
    effective_W = state.W_td * attention
    
    # Standard prediction with modulated weights
    raw = jnp.dot(state.values, effective_W)
    return jax.nn.sigmoid(raw)
```

#### Learned Query/Key Vectors (More Sophisticated)

```python
class AttentiveNetworkState(NamedTuple):
    """Extended state with attention parameters."""
    # ... original fields ...
    
    # Attention parameters [max_nodes, attention_dim]
    query_weights: jnp.ndarray
    key_weights: jnp.ndarray


def init_attention_params(key, config):
    """Initialize query/key projection matrices."""
    k1, k2 = random.split(key)
    dim = config.attention_dim  # e.g., 16
    
    query_weights = random.normal(k1, (config.max_nodes, dim)) * 0.1
    key_weights = random.normal(k2, (config.max_nodes, dim)) * 0.1
    
    return query_weights, key_weights


def compute_attention_learned(state, config):
    """Attention with learned projections."""
    # Project values to query/key space
    queries = state.values[:, None] * state.query_weights  # [max_nodes, dim]
    keys = state.values[:, None] * state.key_weights  # [max_nodes, dim]
    
    # Scaled dot-product attention
    scores = jnp.dot(queries, keys.T) / jnp.sqrt(config.attention_dim)
    
    # Mask and normalize
    connection_mask = jnp.abs(state.W_td) > 0.01
    scores = jnp.where(connection_mask, scores, -1e9)
    attention = jax.nn.softmax(scores, axis=0)
    
    return attention * connection_mask
```

### 1.4 Test (Verification)

```python
def test_attention_modulation():
    """Verify attention changes effective connectivity based on context."""
    
    # Setup: Create two contexts that should activate different pathways
    state = initialize_network(key, config)
    
    # Context A: Activate peripheral nodes 0, 1
    input_a = jnp.array([1, 1, 0, 0, 0, 0, 0, 0])
    state_a = state._replace(values=state.values.at[:8].set(input_a))
    attention_a = compute_attention_scores(state_a, config)
    
    # Context B: Activate peripheral nodes 4, 5
    input_b = jnp.array([0, 0, 0, 0, 1, 1, 0, 0])
    state_b = state._replace(values=state.values.at[:8].set(input_b))
    attention_b = compute_attention_scores(state_b, config)
    
    # Attention patterns should differ
    attention_diff = jnp.mean(jnp.abs(attention_a - attention_b))
    assert attention_diff > 0.01, "Attention should vary with context"
    
    # But underlying W_td should be identical
    assert jnp.allclose(state_a.W_td, state_b.W_td), "Structure unchanged"


def test_attention_preserves_centrality():
    """Attention shouldn't bypass the centrality mechanism."""
    
    # High-centrality nodes should still have low plasticity
    # regardless of attention patterns
    state = create_trained_network(...)
    lr = compute_learning_rates(state, config)
    
    # Verify centrality-plasticity relationship holds
    correlation = jnp.corrcoef(state.centrality, lr)[0, 1]
    assert correlation < -0.5, "High centrality should mean low plasticity"
```

### 1.5 Risk (Considerations)

- **Computational cost**: O(n²) attention computation per settling step. Mitigate with sparse attention (Section 5).
- **Obscuring structure**: If attention is too flexible, the structural connectivity becomes meaningless. Keep attention as a *modulator*, not a replacement.
- **Training instability**: Attention gradients can explode. Use temperature scaling or gradient clipping.

---

## 2. Residual/Skip Connections

### 2.1 Why (Philosophy)

Settling dynamics can get stuck in local minima or oscillate indefinitely. Residual connections—the insight behind ResNets and Transformers—ensure information can flow even when intermediate computations are unhelpful.

Philosophically, this models the Quinean idea that sensory evidence has *direct* evidential bearing on beliefs, not just mediated through intermediate inferences. The periphery should always have some direct voice, even as the core processes it.

### 2.2 What (Specification)

Add skip connections that let peripheral signals influence internal nodes directly:

```
settled_value[i] = f(neighbors) + α * peripheral_signal[i]
```

Also add residual connections in the settling dynamics:

```
new_value = old_value + Δv  →  new_value = old_value + Δv + β * (target - old_value)
```

### 2.3 How (Implementation)

```python
@partial(jit, static_argnums=(2,))
def settling_step_with_residual(
    state: NetworkState,
    external_input: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    Settling with residual connections.
    """
    errors = compute_errors(state, external_input, config)
    predictions = compute_predictions(state)
    
    # Standard error-driven update
    error_i_cause = jnp.dot(state.W_td, errors)
    delta_v = config.settling_rate * (errors - config.damping * error_i_cause)
    
    # RESIDUAL 1: Direct peripheral influence on internal nodes
    # Internal nodes receive a "whisper" from peripheral
    peripheral_signal = jnp.zeros(config.max_nodes)
    peripheral_signal = peripheral_signal.at[:config.n_peripheral].set(external_input)
    
    # Propagate peripheral signal one hop inward
    peripheral_influence = jnp.dot(peripheral_signal, state.W_td)
    skip_strength = config.skip_connection_strength  # e.g., 0.1
    
    # RESIDUAL 2: Prediction residual (helps escape local minima)
    # Pull values toward what the network predicts they "should" be
    prediction_residual = config.prediction_pull * (predictions - state.values)
    
    # Combine updates
    delta_v = delta_v + skip_strength * peripheral_influence + prediction_residual
    
    # Don't update clamped nodes
    delta_v = jnp.where(state.is_homeostatic | state.is_peripheral, 0.0, delta_v)
    
    new_values = state.values + delta_v
    new_values = jnp.clip(new_values, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=errors)
```

#### Multi-Hop Skip Connections

```python
def compute_skip_signals(state, external_input, config, n_hops=2):
    """
    Compute skip signals at multiple depths.
    
    1-hop: Direct peripheral influence
    2-hop: Peripheral → first internal layer → second internal layer
    etc.
    """
    skip_signals = jnp.zeros(config.max_nodes)
    
    # Initial peripheral signal
    current_signal = jnp.zeros(config.max_nodes)
    current_signal = current_signal.at[:config.n_peripheral].set(external_input)
    
    decay = config.skip_decay  # e.g., 0.5 - weaker at higher hops
    
    for hop in range(n_hops):
        # Propagate one step through network
        current_signal = jnp.dot(current_signal, state.W_td)
        current_signal = jax.nn.sigmoid(current_signal)
        
        # Accumulate with decay
        skip_signals = skip_signals + (decay ** hop) * current_signal
    
    return skip_signals
```

### 2.4 Test (Verification)

```python
def test_residual_prevents_dead_nodes():
    """Skip connections should keep internal nodes active."""
    
    # Train without residual
    config_no_skip = config._replace(skip_connection_strength=0.0)
    state_no_skip = train_network(config_no_skip, n_steps=1000)
    
    # Train with residual
    config_skip = config._replace(skip_connection_strength=0.1)
    state_skip = train_network(config_skip, n_steps=1000)
    
    # Count active internal nodes
    internal_mask = ~state_no_skip.is_peripheral & ~state_no_skip.is_homeostatic
    active_no_skip = jnp.sum(state_no_skip.active & internal_mask)
    active_skip = jnp.sum(state_skip.active & internal_mask)
    
    assert active_skip >= active_no_skip, "Residual should help node survival"


def test_residual_speeds_convergence():
    """Skip connections should speed settling."""
    
    def measure_settling_time(config, state, input):
        """Count steps until Δv < threshold."""
        for step in range(100):
            old_values = state.values
            state = settling_step(state, input, config)
            if jnp.max(jnp.abs(state.values - old_values)) < 0.001:
                return step
        return 100
    
    time_no_skip = measure_settling_time(config_no_skip, state, input)
    time_skip = measure_settling_time(config_skip, state, input)
    
    assert time_skip <= time_no_skip, "Residual should speed convergence"
```

### 2.5 Risk (Considerations)

- **Bypassing the web**: Too strong skip connections let peripheral signals dominate, negating the role of internal structure. Keep skip_strength low (0.05-0.15).
- **Blurring core/periphery**: If everything has direct peripheral influence, the layered structure becomes meaningless. Apply skip connections only to nodes within N hops of periphery.

---

## 3. Normalization Layers

### 3.1 Why (Philosophy)

Raw sigmoid activations can collapse (all nodes → 0) or saturate (all nodes → 1). Normalization keeps activations in a useful range where gradients flow and distinctions are preserved.

Philosophically, this models the idea that beliefs exist in *relation* to each other. A belief isn't absolutely "strong" or "weak"—it's strong relative to competing beliefs. Normalization enforces this relational structure.

### 3.2 What (Specification)

Apply layer normalization after each settling step:

```
normalized[i] = (value[i] - mean) / (std + ε) * γ + β
```

Where γ and β are learnable scale/shift parameters (or fixed to 1 and 0).

### 3.3 How (Implementation)

```python
@jit
def layer_norm(values: jnp.ndarray, active: jnp.ndarray, 
               eps: float = 1e-5) -> jnp.ndarray:
    """
    Layer normalization over active nodes only.
    """
    # Compute stats only over active nodes
    active_values = jnp.where(active, values, jnp.nan)
    mean = jnp.nanmean(active_values)
    var = jnp.nanvar(active_values)
    std = jnp.sqrt(var + eps)
    
    # Normalize
    normalized = (values - mean) / std
    
    # Only apply to active nodes, preserve inactive as 0
    normalized = jnp.where(active, normalized, 0.0)
    
    # Rescale to [0, 1] range (since our activations are bounded)
    # Use sigmoid to squash back
    normalized = jax.nn.sigmoid(normalized)
    
    return normalized


@jit
def group_norm(values: jnp.ndarray, active: jnp.ndarray,
               is_peripheral: jnp.ndarray, is_homeostatic: jnp.ndarray,
               eps: float = 1e-5) -> jnp.ndarray:
    """
    Group normalization: normalize peripheral and internal separately.
    
    This preserves the distinction between node types while normalizing
    within each group.
    """
    # Group 1: Peripheral
    peripheral_mask = active & is_peripheral
    peripheral_values = jnp.where(peripheral_mask, values, jnp.nan)
    p_mean = jnp.nanmean(peripheral_values)
    p_std = jnp.sqrt(jnp.nanvar(peripheral_values) + eps)
    
    # Group 2: Internal (non-peripheral, non-homeostatic)
    internal_mask = active & ~is_peripheral & ~is_homeostatic
    internal_values = jnp.where(internal_mask, values, jnp.nan)
    i_mean = jnp.nanmean(internal_values)
    i_std = jnp.sqrt(jnp.nanvar(internal_values) + eps)
    
    # Apply appropriate normalization
    normalized = values
    normalized = jnp.where(peripheral_mask, 
                          (values - p_mean) / p_std, normalized)
    normalized = jnp.where(internal_mask,
                          (values - i_mean) / i_std, normalized)
    
    # Homeostatic nodes unchanged (they're clamped)
    
    return jax.nn.sigmoid(normalized)
```

#### Integration into Settling

```python
@partial(jit, static_argnums=(2,))
def settling_step_with_norm(state, external_input, config):
    """Settling step with normalization."""
    # Standard settling update
    state = settling_step(state, external_input, config)
    
    # Apply normalization if enabled
    if config.use_layer_norm:
        normalized_values = group_norm(
            state.values, 
            state.active,
            state.is_peripheral,
            state.is_homeostatic
        )
        
        # Don't normalize clamped nodes
        new_values = jnp.where(
            state.is_homeostatic | state.is_peripheral,
            state.values,
            normalized_values
        )
        state = state._replace(values=new_values)
    
    return state
```

### 3.4 Test (Verification)

```python
def test_norm_prevents_collapse():
    """Normalization should prevent all-zero or all-one states."""
    
    # Run many settling steps
    state = initialize_network(key, config)
    for _ in range(100):
        state = settling_step_with_norm(state, random_input, config)
    
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_values = state.values[internal_mask]
    
    # Values should be distributed, not collapsed
    assert jnp.std(internal_values) > 0.1, "Values should be distributed"
    assert jnp.mean(internal_values) > 0.1, "Values shouldn't collapse to 0"
    assert jnp.mean(internal_values) < 0.9, "Values shouldn't saturate at 1"


def test_norm_preserves_relative_order():
    """Normalization should preserve which nodes are more active."""
    
    values = jnp.array([0.1, 0.5, 0.9, 0.3, 0.7])
    active = jnp.ones(5, dtype=bool)
    
    normalized = layer_norm(values, active)
    
    # Relative ordering preserved
    assert jnp.argmax(normalized) == jnp.argmax(values)
    assert jnp.argmin(normalized) == jnp.argmin(values)
```

### 3.5 Risk (Considerations)

- **Destroying signal**: Over-aggressive normalization can destroy meaningful activation differences. Use group norm to preserve inter-group differences.
- **Interacting with homeostatic**: Homeostatic nodes are clamped to external metrics—normalization shouldn't touch them.

---

## 4. Adaptive Optimizers

### 4.1 Why (Philosophy)

Raw Hebbian learning (Δw = η * pre * post) treats all weight updates equally. But some connections might need large updates (learning something new) while others need small, precise updates (fine-tuning something established).

This connects to Quine's idea that revision has *costs*—some beliefs are easier to revise than others, and the same evidence might warrant a large revision in one case and a small one in another. Adaptive optimizers capture this.

The key insight: **We keep the Quinean centrality-based learning rate as the *base*, then add per-weight adaptation on top.** Centrality determines the ceiling; Adam-style adaptation determines how to approach it.

### 4.2 What (Specification)

Replace raw Hebbian with Adam-style updates:

```
gradient = -error * pre_activation  # Hebbian "gradient"
m = β1 * m + (1 - β1) * gradient     # Momentum
v = β2 * v + (1 - β2) * gradient²    # Variance
Δw = centrality_lr * m / (sqrt(v) + ε)  # Adaptive step
```

This gives us:
- Per-weight momentum (persistent update direction)
- Per-weight variance tracking (noisy weights get smaller updates)
- Centrality-scaled base learning rate (Quinean mechanism preserved)

### 4.3 How (Implementation)

```python
class AdaptiveNetworkState(NamedTuple):
    """Extended state with optimizer moments."""
    # ... original fields ...
    
    # Adam moments for W_td [max_nodes, max_nodes]
    m_td: jnp.ndarray  # First moment (momentum)
    v_td: jnp.ndarray  # Second moment (variance)
    
    # Adam moments for W_bu
    m_bu: jnp.ndarray
    v_bu: jnp.ndarray


def init_optimizer_state(config):
    """Initialize optimizer moments to zero."""
    shape = (config.max_nodes, config.max_nodes)
    return {
        'm_td': jnp.zeros(shape),
        'v_td': jnp.zeros(shape),
        'm_bu': jnp.zeros(shape),
        'v_bu': jnp.zeros(shape),
    }


@partial(jit, static_argnums=(1,))
def update_weights_adam(state: AdaptiveNetworkState, config: Config) -> AdaptiveNetworkState:
    """
    Weight update with Adam optimizer, scaled by Quinean centrality.
    """
    # Hyperparameters
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    
    # Compute Hebbian "gradient"
    # gradient_td[i,j] = v_i * e_j (if i was active and j had error, strengthen)
    lr = compute_learning_rates(state, config)
    grad_td = jnp.outer(state.values, state.errors * lr)
    grad_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    
    # Update moments
    new_m_td = beta1 * state.m_td + (1 - beta1) * grad_td
    new_v_td = beta2 * state.v_td + (1 - beta2) * (grad_td ** 2)
    
    new_m_bu = beta1 * state.m_bu + (1 - beta1) * grad_bu
    new_v_bu = beta2 * state.v_bu + (1 - beta2) * (grad_bu ** 2)
    
    # Bias correction (optional, helps early training)
    t = state.timestep + 1
    m_td_hat = new_m_td / (1 - beta1 ** t)
    v_td_hat = new_v_td / (1 - beta2 ** t)
    m_bu_hat = new_m_bu / (1 - beta1 ** t)
    v_bu_hat = new_v_bu / (1 - beta2 ** t)
    
    # Adam update
    delta_W_td = m_td_hat / (jnp.sqrt(v_td_hat) + eps)
    delta_W_bu = m_bu_hat / (jnp.sqrt(v_bu_hat) + eps)
    
    # Apply with weight decay
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    
    # Mask inactive nodes
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    
    # No self-connections
    diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
    new_W_td = new_W_td * diag_mask
    new_W_bu = new_W_bu * diag_mask
    
    # Update centrality
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        W_td=new_W_td,
        W_bu=new_W_bu,
        m_td=new_m_td,
        v_td=new_v_td,
        m_bu=new_m_bu,
        v_bu=new_v_bu,
        centrality=new_centrality
    )
```

### 4.4 Test (Verification)

```python
def test_adam_respects_centrality():
    """Adam should still update peripheral faster than core."""
    
    state = create_trained_network(...)
    
    # Record weights before
    W_before = state.W_td.copy()
    
    # Apply many updates
    for _ in range(100):
        state = update_weights_adam(state, config)
    
    W_after = state.W_td
    
    # Compute per-node weight change
    weight_change = jnp.sum(jnp.abs(W_after - W_before), axis=1)
    
    # Peripheral should change more than high-centrality internal
    peripheral_change = jnp.mean(weight_change[state.is_peripheral])
    core_mask = state.centrality > jnp.median(state.centrality)
    core_change = jnp.mean(weight_change[core_mask & ~state.is_homeostatic])
    
    assert peripheral_change > core_change, "Peripheral should change more"


def test_adam_handles_noisy_gradients():
    """Adam should smooth out noisy gradient signals."""
    
    # Create artificially noisy error signal
    state = initialize_network(key, config)
    
    changes = []
    for i in range(50):
        # Flip error sign randomly (noisy)
        noisy_errors = state.errors * random.choice(keys[i], jnp.array([-1, 1]))
        state = state._replace(errors=noisy_errors)
        
        W_before = state.W_td.copy()
        state = update_weights_adam(state, config)
        changes.append(jnp.mean(jnp.abs(state.W_td - W_before)))
    
    # Changes should stabilize (momentum smooths noise)
    early_variance = jnp.var(jnp.array(changes[:10]))
    late_variance = jnp.var(jnp.array(changes[-10:]))
    
    assert late_variance < early_variance, "Adam should stabilize noisy updates"
```

### 4.5 Risk (Considerations)

- **Memory overhead**: Storing m and v doubles memory for weights. For large networks, consider sparse moment storage (only for active connections).
- **Hyperparameter sensitivity**: β1, β2 defaults work well, but might need tuning.
- **Interaction with genesis**: New nodes need fresh moments (initialized to zero). Handle in genesis function.

---

## 5. Sparse and Local Connectivity

### 5.1 Why (Philosophy)

The current implementation uses dense weight matrices—every node *could* connect to every other. This is O(n²) space and compute, but more importantly, it's philosophically wrong.

Quine's web has structure. Not every belief connects to every other. There are local clusters (beliefs about physics, beliefs about history) with sparser inter-cluster connections. This structure is what makes some beliefs "closer" to experience than others.

Enforcing sparsity:
1. Reduces compute
2. Forces meaningful structure to emerge
3. Makes centrality more meaningful (centrality among sparse connections is different from among dense)

### 5.2 What (Specification)

Enforce three types of sparsity:

1. **Hard sparsity**: Maximum K connections per node
2. **Locality**: New connections only to nodes within graph distance D
3. **Learned sparsity**: Connections below threshold get pruned

### 5.3 How (Implementation)

```python
@partial(jit, static_argnums=(1,))
def enforce_sparsity(state: NetworkState, config: Config) -> NetworkState:
    """
    Enforce connection sparsity constraints.
    """
    max_connections = config.max_connections_per_node  # e.g., 16
    
    # For each node, keep only top-K outgoing connections
    def keep_top_k(weights_row, k):
        """Keep top k by absolute value, zero the rest."""
        abs_weights = jnp.abs(weights_row)
        threshold = jnp.sort(abs_weights)[-k]
        mask = abs_weights >= threshold
        return jnp.where(mask, weights_row, 0.0)
    
    # Apply to each row (each node's outgoing connections)
    new_W_td = jax.vmap(lambda row: keep_top_k(row, max_connections))(state.W_td)
    new_W_bu = jax.vmap(lambda row: keep_top_k(row, max_connections))(state.W_bu)
    
    # Also enforce minimum weight threshold
    min_weight = config.min_connection_strength  # e.g., 0.01
    new_W_td = jnp.where(jnp.abs(new_W_td) < min_weight, 0.0, new_W_td)
    new_W_bu = jnp.where(jnp.abs(new_W_bu) < min_weight, 0.0, new_W_bu)
    
    return state._replace(W_td=new_W_td, W_bu=new_W_bu)


def compute_graph_distance(W: jnp.ndarray, max_dist: int = 5) -> jnp.ndarray:
    """
    Compute shortest path distance between all node pairs.
    
    Returns [max_nodes, max_nodes] distance matrix.
    """
    n = W.shape[0]
    
    # Adjacency: connection exists if |weight| > threshold
    adj = (jnp.abs(W) > 0.01).astype(jnp.float32)
    
    # Floyd-Warshall (simplified: just do BFS-style iteration)
    dist = jnp.where(adj > 0, 1.0, jnp.inf)
    dist = dist.at[jnp.diag_indices(n)].set(0.0)
    
    for _ in range(max_dist):
        # dist[i,j] = min(dist[i,j], dist[i,k] + dist[k,j]) for all k
        new_dist = jnp.minimum(dist, 
                               jnp.min(dist[:, :, None] + dist[None, :, :], axis=1))
        dist = new_dist
    
    return dist


@partial(jit, static_argnums=(2,))
def genesis_with_locality(
    state: NetworkState, 
    key: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    Genesis with locality constraint: new nodes only connect
    to nodes within graph distance D of the high-error region.
    """
    k1, k2, k3 = random.split(key, 3)
    
    # Find spawn location (same as before)
    available_slots = ~state.active
    new_idx = jnp.argmax(available_slots)
    has_slot = jnp.any(available_slots)
    
    high_error = state.persistent_error > config.error_threshold
    high_error = high_error & state.active
    has_high_error = jnp.any(high_error)
    
    spawn_roll = random.uniform(k1) < config.genesis_prob
    should_spawn = has_slot & has_high_error & spawn_roll
    
    # Find target (highest error node)
    masked_error = jnp.where(high_error, state.persistent_error, -jnp.inf)
    target_idx = jnp.argmax(masked_error)
    
    # LOCALITY: Compute distances from target
    distances = compute_graph_distance(state.W_td)
    target_distances = distances[target_idx]
    
    # Only connect to nodes within max_connection_distance
    max_dist = config.max_connection_distance  # e.g., 3
    local_mask = (target_distances <= max_dist) & state.active
    
    # Create connections only to local nodes
    new_incoming = random.normal(k2, (config.max_nodes,)) * config.init_weight_scale
    new_incoming = new_incoming * local_mask  # Only local connections
    
    new_outgoing = random.normal(k3, (config.max_nodes,)) * config.init_weight_scale
    new_outgoing = new_outgoing * local_mask
    new_outgoing = new_outgoing.at[target_idx].set(0.2)
    
    # Apply (same as before)
    # ... (conditional updates using lax.cond)
    
    return state  # with updates applied
```

### 5.4 Test (Verification)

```python
def test_sparsity_enforced():
    """Each node should have at most K connections."""
    
    state = create_trained_network(config)
    state = enforce_sparsity(state, config)
    
    # Count connections per node
    connections_per_node = jnp.sum(jnp.abs(state.W_td) > 0.01, axis=1)
    
    assert jnp.all(connections_per_node <= config.max_connections_per_node)


def test_locality_in_genesis():
    """New nodes should only connect locally."""
    
    # Create network with known structure
    state = initialize_network(key, config)
    
    # Force genesis
    state = state._replace(persistent_error=jnp.ones(config.max_nodes) * 0.5)
    state = genesis_with_locality(state, key, config)
    
    # Find the new node
    new_node_idx = jnp.argmax(state.active.astype(int) - initial_active.astype(int))
    
    # Check its connections are local
    distances = compute_graph_distance(initial_W_td)
    connected_to = jnp.where(jnp.abs(state.W_td[new_node_idx]) > 0.01)[0]
    
    for conn_idx in connected_to:
        # Should be within max_connection_distance of some high-error node
        assert jnp.min(distances[high_error_nodes, conn_idx]) <= config.max_connection_distance
```

### 5.5 Risk (Considerations)

- **Graph distance is expensive**: O(n³) for Floyd-Warshall. Use approximations or cache distances.
- **Too sparse = disconnected**: If sparsity is too aggressive, the graph fragments. Monitor connectivity.
- **Locality might prevent useful long-range connections**: Some beliefs *should* connect across domains. Consider allowing occasional "long-range" connections with low probability.

---

## 6. Gating Mechanisms

### 6.1 Why (Philosophy)

During settling, nodes passively receive weighted sums from neighbors. But real beliefs have "agency"—a firmly held belief can *resist* incoming evidence. This is what Quine means by core beliefs being protected: they don't just have lower learning rates, they actively ignore pressure to change.

Gating mechanisms (inspired by LSTM/GRU) give nodes control over their update:

```
update_gate = f(incoming_signals)
new_value = gate * candidate_value + (1 - gate) * old_value
```

A high-centrality node might learn to keep its gate low—"I'm not changing regardless of what the periphery says."

### 6.2 What (Specification)

Add learnable gate parameters per node that control how much the node updates during settling:

```
gate[i] = sigmoid(W_gate @ relevant_signals + b_gate)
candidate = compute_new_value(...)
new_value[i] = gate[i] * candidate + (1 - gate[i]) * old_value[i]
```

### 6.3 How (Implementation)

```python
class GatedNetworkState(NamedTuple):
    """Extended state with gating parameters."""
    # ... original fields ...
    
    # Per-node gate parameters
    gate_weights: jnp.ndarray  # [max_nodes, gate_input_dim]
    gate_bias: jnp.ndarray     # [max_nodes]


def init_gate_params(key, config):
    """Initialize gate parameters."""
    k1, k2 = random.split(key)
    
    # Gate input: [own_value, own_error, mean_neighbor_value, mean_neighbor_error]
    gate_input_dim = 4
    
    gate_weights = random.normal(k1, (config.max_nodes, gate_input_dim)) * 0.1
    
    # Initialize bias based on centrality intuition:
    # High centrality nodes should start with low gates (resist change)
    # We'll adjust this after computing initial centrality
    gate_bias = jnp.zeros(config.max_nodes)
    
    return gate_weights, gate_bias


@partial(jit, static_argnums=(2,))
def compute_gates(state: GatedNetworkState, external_input: jnp.ndarray, 
                  config: Config) -> jnp.ndarray:
    """
    Compute update gates for each node.
    
    Gate close to 1 = accept updates (plastic)
    Gate close to 0 = resist updates (rigid)
    """
    # Compute gate inputs for each node
    
    # Own value and error
    own_value = state.values
    own_error = state.errors
    
    # Mean neighbor signals
    neighbor_values = jnp.dot(state.values, state.W_td) / (jnp.sum(jnp.abs(state.W_td) > 0.01, axis=0) + 1)
    neighbor_errors = jnp.dot(state.errors, state.W_td) / (jnp.sum(jnp.abs(state.W_td) > 0.01, axis=0) + 1)
    
    # Stack inputs
    gate_inputs = jnp.stack([own_value, own_error, neighbor_values, neighbor_errors], axis=1)
    
    # Compute gate values
    gate_logits = jnp.sum(state.gate_weights * gate_inputs, axis=1) + state.gate_bias
    
    # QUINEAN MODULATION: Scale gate by inverse centrality
    # High centrality nodes have gates pushed toward 0 (resist change)
    centrality_factor = 1.0 / (1.0 + state.centrality * config.centrality_gate_scale)
    gate_logits = gate_logits * centrality_factor
    
    gates = jax.nn.sigmoid(gate_logits)
    
    # Homeostatic nodes: gate = 0 (never update)
    gates = jnp.where(state.is_homeostatic, 0.0, gates)
    
    # Peripheral nodes: gate = 1 (always accept external input)
    gates = jnp.where(state.is_peripheral, 1.0, gates)
    
    return gates


@partial(jit, static_argnums=(2,))
def settling_step_with_gates(state: GatedNetworkState, external_input: jnp.ndarray,
                             config: Config) -> GatedNetworkState:
    """Settling with gated updates."""
    
    # Compute candidate new values (as before)
    errors = compute_errors(state, external_input, config)
    predictions = compute_predictions(state)
    error_i_cause = jnp.dot(state.W_td, errors)
    
    candidate_delta = config.settling_rate * (errors - config.damping * error_i_cause)
    candidate_values = state.values + candidate_delta
    candidate_values = jnp.clip(candidate_values, 0.0, 1.0)
    
    # Compute gates
    state = state._replace(errors=errors)
    gates = compute_gates(state, external_input, config)
    
    # Gated update
    new_values = gates * candidate_values + (1 - gates) * state.values
    
    # Clamp peripheral to input
    new_values = new_values.at[:config.n_peripheral].set(external_input)
    
    return state._replace(values=new_values, errors=errors)
```

#### Learning the Gate Parameters

```python
@partial(jit, static_argnums=(1,))
def update_gate_params(state: GatedNetworkState, config: Config) -> GatedNetworkState:
    """
    Update gate parameters to minimize prediction error.
    
    Intuition: If a node is gating too much (low gate) but has high error,
    it should open up. If it's gating too little and causing downstream error,
    it should close down.
    """
    lr_gate = config.gate_learning_rate  # e.g., 0.01
    
    # Gradient approximation:
    # If error is high and gate is low -> increase gate (open up)
    # If error is low and gate is high -> decrease gate (can afford to be rigid)
    
    gates = compute_gates(state, external_input, config)
    
    # Simple heuristic update
    gate_gradient = state.errors * (1 - gates) - 0.1 * gates  # Encourage low gates unless needed
    
    new_gate_bias = state.gate_bias + lr_gate * gate_gradient
    
    return state._replace(gate_bias=new_gate_bias)
```

### 6.4 Test (Verification)

```python
def test_gates_track_centrality():
    """High-centrality nodes should have lower gates."""
    
    state = create_trained_network(config)
    gates = compute_gates(state, random_input, config)
    
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    
    # Correlation between centrality and gates should be negative
    correlation = jnp.corrcoef(
        state.centrality[internal_mask], 
        gates[internal_mask]
    )[0, 1]
    
    assert correlation < -0.3, "High centrality should mean low gates"


def test_gates_open_under_pressure():
    """Persistent error should force gates to open."""
    
    # Create state with artificially high error at a high-centrality node
    state = create_trained_network(config)
    high_cent_node = jnp.argmax(state.centrality * ~state.is_homeostatic)
    
    # Record initial gate
    initial_gate = compute_gates(state, input, config)[high_cent_node]
    
    # Apply persistent error
    state = state._replace(
        errors=state.errors.at[high_cent_node].set(0.9),
        persistent_error=state.persistent_error.at[high_cent_node].set(0.9)
    )
    
    # Update gates
    for _ in range(50):
        state = update_gate_params(state, config)
    
    final_gate = compute_gates(state, input, config)[high_cent_node]
    
    assert final_gate > initial_gate, "Persistent error should open gate"
```

### 6.5 Risk (Considerations)

- **Gates can lock in bad states**: If gates close before a good solution is found, the network might never learn. Ensure gates can open under persistent error.
- **Instability**: Gate learning can oscillate. Use small learning rate and momentum.
- **Interaction with centrality**: We already have centrality-based plasticity. Gates add another layer. Make sure they compose well, not redundantly.

---

## 7. Mixture of Experts / Conditional Computation

### 7.1 Why (Philosophy)

Not all beliefs are relevant to all situations. When reasoning about physics, beliefs about history are mostly dormant. This is *efficiency*—but also structure. The web has clusters, and different clusters activate for different inputs.

Mixture of Experts (MoE) formalizes this: a router decides which "expert" subnetworks to activate. For QSPN, this means activating only the relevant portion of the web for each input.

This connects to Quine's idea that most of the web is dormant at any time—only the locally relevant portion faces the tribunal of experience.

### 7.2 What (Specification)

Add a routing mechanism that activates only a subset of internal nodes:

```
router_scores = softmax(W_router @ peripheral_values)
active_subset = top_k(router_scores, k)
# Only settle/update the active_subset
```

### 7.3 How (Implementation)

```python
class MoENetworkState(NamedTuple):
    """Extended state with routing."""
    # ... original fields ...
    
    # Router parameters
    router_weights: jnp.ndarray  # [n_peripheral, max_nodes] or similar
    
    # Per-step active subset (changes each step)
    step_active: jnp.ndarray  # [max_nodes] boolean - which nodes are active THIS step


def init_router(key, config):
    """Initialize router that maps peripheral input to node activations."""
    # Simple: linear projection from peripheral to all internal nodes
    return random.normal(key, (config.n_peripheral, config.max_nodes)) * 0.1


@partial(jit, static_argnums=(2,))
def compute_routing(state: MoENetworkState, external_input: jnp.ndarray,
                    config: Config) -> jnp.ndarray:
    """
    Compute which nodes should be active for this input.
    
    Returns boolean mask of shape [max_nodes].
    """
    # Router scores
    scores = jnp.dot(external_input, state.router_weights)
    
    # Peripheral and homeostatic always active
    scores = scores.at[:config.n_peripheral].set(jnp.inf)
    scores = scores.at[config.n_peripheral:config.n_peripheral + config.n_homeostatic].set(jnp.inf)
    
    # Only consider structurally active nodes
    scores = jnp.where(state.active, scores, -jnp.inf)
    
    # Top-k selection
    k = config.active_subset_size  # e.g., 32
    threshold = jnp.sort(scores)[-k]
    step_active = scores >= threshold
    
    return step_active


@partial(jit, static_argnums=(2,))
def settling_step_moe(state: MoENetworkState, external_input: jnp.ndarray,
                      config: Config) -> MoENetworkState:
    """Settling with conditional computation - only active subset updates."""
    
    # Determine active subset for this step
    step_active = compute_routing(state, external_input, config)
    state = state._replace(step_active=step_active)
    
    # Standard settling, but masked to step_active
    errors = compute_errors(state, external_input, config)
    errors = errors * step_active  # Only active nodes have error
    
    predictions = compute_predictions(state)
    error_i_cause = jnp.dot(state.W_td, errors)
    
    delta_v = config.settling_rate * (errors - config.damping * error_i_cause)
    delta_v = delta_v * step_active  # Only active nodes update
    
    # Standard clamping
    delta_v = jnp.where(state.is_homeostatic | state.is_peripheral, 0.0, delta_v)
    
    new_values = state.values + delta_v
    new_values = jnp.clip(new_values, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=errors)


@partial(jit, static_argnums=(1,))
def update_router(state: MoENetworkState, config: Config) -> MoENetworkState:
    """
    Update router to activate nodes that help reduce error.
    
    If a node was active and reduced error -> increase its routing score
    If a node was active but didn't help -> decrease its routing score
    """
    lr_router = config.router_learning_rate  # e.g., 0.01
    
    # Credit assignment: did this node help?
    # Simple heuristic: utility = activation * error_reduction
    utility = state.values * (0.5 - jnp.abs(state.errors))
    
    # Gradient for router: increase routing to useful nodes
    # router_weights[i, j] gets gradient: input[i] * utility[j]
    router_gradient = jnp.outer(external_input, utility * state.step_active)
    
    new_router = state.router_weights + lr_router * router_gradient
    
    return state._replace(router_weights=new_router)
```

### 7.4 Test (Verification)

```python
def test_moe_different_inputs_activate_different_nodes():
    """Different inputs should activate different subsets."""
    
    state = create_trained_network_moe(config)
    
    # Two different inputs
    input_a = jax.nn.one_hot(0, config.n_peripheral)
    input_b = jax.nn.one_hot(4, config.n_peripheral)
    
    active_a = compute_routing(state, input_a, config)
    active_b = compute_routing(state, input_b, config)
    
    # Should have some difference
    overlap = jnp.sum(active_a & active_b) / config.active_subset_size
    assert overlap < 0.9, "Different inputs should activate different subsets"


def test_moe_reduces_computation():
    """MoE should use less computation than full settling."""
    import time
    
    state_full = create_trained_network(config_full)
    state_moe = create_trained_network_moe(config_moe)
    
    # Time full settling
    start = time.time()
    for _ in range(100):
        state_full = settling_step(state_full, input, config_full)
    time_full = time.time() - start
    
    # Time MoE settling
    start = time.time()
    for _ in range(100):
        state_moe = settling_step_moe(state_moe, input, config_moe)
    time_moe = time.time() - start
    
    assert time_moe < time_full * 0.7, "MoE should be faster"
```

### 7.5 Risk (Considerations)

- **Router collapse**: Router might learn to always activate the same nodes. Add entropy regularization to encourage diversity.
- **Missing important nodes**: If the router doesn't activate a relevant node, the network can't use it. Ensure some exploration (e.g., random activation with small probability).
- **Routing overhead**: Computing routing adds cost. Only worth it if subset is significantly smaller than full network.

---

## 8. Precision Weighting

### 8.1 Why (Philosophy)

This is directly from predictive coding theory (Friston's Free Energy). Different error signals have different *reliability*. A noisy sensor produces unreliable errors—the network shouldn't overreact. A precise sensor produces reliable errors—the network should pay attention.

Precision (π) modulates how much weight error signals carry:

```
weighted_error = precision * error
```

High precision = "trust this error, update accordingly"
Low precision = "this error is noise, ignore it"

Crucially, precision can be *learned*—the network figures out which of its error signals are reliable.

### 8.2 What (Specification)

Add learnable precision parameter per node:

```
precision[i] = softplus(precision_param[i])  # Always positive
weighted_error[i] = precision[i] * error[i]
```

Precision affects both:
1. How much this node's error influences its own update
2. How much this node's error propagates to parents

### 8.3 How (Implementation)

```python
class PrecisionNetworkState(NamedTuple):
    """Extended state with precision parameters."""
    # ... original fields ...
    
    # Per-node precision (log-space for stability)
    log_precision: jnp.ndarray  # [max_nodes]


def init_precision(config):
    """Initialize precision to neutral (log_precision = 0 -> precision = 1)."""
    return jnp.zeros(config.max_nodes)


@jit
def get_precision(state: PrecisionNetworkState) -> jnp.ndarray:
    """Convert log_precision to precision (always positive)."""
    return jax.nn.softplus(state.log_precision)


@partial(jit, static_argnums=(2,))
def compute_errors_with_precision(
    state: PrecisionNetworkState,
    external_input: jnp.ndarray,
    config: Config
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute errors weighted by precision.
    
    Returns: (raw_errors, precision_weighted_errors)
    """
    # Standard error computation
    predictions = compute_predictions(state)
    bottom_up = compute_bottom_up_signal(state)
    
    external_padded = jnp.zeros(config.max_nodes)
    external_padded = external_padded.at[:config.n_peripheral].set(external_input)
    reality = jnp.where(state.is_peripheral, external_padded, bottom_up)
    
    raw_errors = (reality - predictions) * state.active
    
    # Apply precision weighting
    precision = get_precision(state)
    weighted_errors = precision * raw_errors
    
    return raw_errors, weighted_errors


@partial(jit, static_argnums=(2,))
def settling_step_with_precision(
    state: PrecisionNetworkState,
    external_input: jnp.ndarray,
    config: Config
) -> PrecisionNetworkState:
    """Settling with precision-weighted errors."""
    
    raw_errors, weighted_errors = compute_errors_with_precision(state, external_input, config)
    
    # Use weighted errors for update
    error_i_cause = jnp.dot(state.W_td, weighted_errors)
    delta_v = config.settling_rate * (weighted_errors - config.damping * error_i_cause)
    
    delta_v = jnp.where(state.is_homeostatic | state.is_peripheral, 0.0, delta_v)
    
    new_values = state.values + delta_v
    new_values = jnp.clip(new_values, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=raw_errors)


@partial(jit, static_argnums=(1,))
def update_precision(state: PrecisionNetworkState, config: Config) -> PrecisionNetworkState:
    """
    Update precision parameters.
    
    Precision should be HIGH when:
    - Errors are consistent (not noisy)
    - Acting on errors reduces future error
    
    Precision should be LOW when:
    - Errors fluctuate wildly
    - Acting on errors doesn't help
    
    Free Energy formulation: precision minimizes expected surprise.
    """
    lr_precision = config.precision_learning_rate  # e.g., 0.01
    
    precision = get_precision(state)
    
    # Gradient: d/d(log_π) of precision-weighted squared error
    # = π * e² - 1  (simplified from Free Energy)
    # We want high precision when e² is low (reliable), low precision when e² is high (noisy)
    
    precision_gradient = precision * (state.errors ** 2) - 1.0
    
    # Clip gradient to prevent explosion
    precision_gradient = jnp.clip(precision_gradient, -1.0, 1.0)
    
    new_log_precision = state.log_precision - lr_precision * precision_gradient
    
    # Clamp to reasonable range
    new_log_precision = jnp.clip(new_log_precision, -3.0, 3.0)  # precision in [0.05, 20]
    
    return state._replace(log_precision=new_log_precision)
```

### 8.4 Test (Verification)

```python
def test_precision_decreases_for_noisy_signals():
    """Nodes with noisy error signals should develop low precision."""
    
    state = initialize_precision_network(key, config)
    
    # Simulate: one node gets consistent error, another gets noisy error
    consistent_node = 20
    noisy_node = 25
    
    for i in range(200):
        # Consistent node always has error = 0.3
        state = state._replace(
            errors=state.errors.at[consistent_node].set(0.3)
        )
        
        # Noisy node has error that flips sign randomly
        noisy_error = 0.3 * random.choice(keys[i], jnp.array([-1.0, 1.0]))
        state = state._replace(
            errors=state.errors.at[noisy_node].set(noisy_error)
        )
        
        state = update_precision(state, config)
    
    precision = get_precision(state)
    
    assert precision[consistent_node] > precision[noisy_node], \
        "Consistent errors should have higher precision"


def test_precision_affects_updates():
    """High-precision errors should cause larger updates."""
    
    state = initialize_precision_network(key, config)
    
    # Set one node to high precision, another to low
    state = state._replace(
        log_precision=state.log_precision.at[20].set(2.0).at[25].set(-2.0)
    )
    
    # Same error magnitude
    state = state._replace(
        errors=state.errors.at[20].set(0.3).at[25].set(0.3)
    )
    
    old_values = state.values.copy()
    state = settling_step_with_precision(state, external_input, config)
    
    change_high_prec = jnp.abs(state.values[20] - old_values[20])
    change_low_prec = jnp.abs(state.values[25] - old_values[25])
    
    assert change_high_prec > change_low_prec * 3, \
        "High precision should cause larger updates"
```

### 8.5 Risk (Considerations)

- **Precision collapse**: All precisions could go to zero, making the network unresponsive. Add lower bound.
- **Precision explosion**: All precisions could go very high, making the network overreact to noise. Add upper bound.
- **Interaction with centrality**: Centrality affects learning rate, precision affects error weighting. Ensure they don't conflict.

---

## 9. Contrastive Learning

### 9.1 Why (Philosophy)

Standard predictive error says "minimize surprise at actual input." But this could be achieved trivially by making all predictions "I don't know" (maximum entropy). The network needs pressure to make *specific* predictions.

Contrastive learning provides this: "minimize surprise at real data, maximize surprise at fake data." The network must distinguish reality from counterfactuals.

Philosophically, this connects to Quine's idea that beliefs must be *tested*—not just against what happens, but against what doesn't happen. A belief that predicts everything predicts nothing.

### 9.2 What (Specification)

Generate negative samples (corrupted inputs) and add a contrastive loss:

```
loss = error(real_input) - β * error(corrupted_input)
```

The network should minimize error on real data while maximizing error on fake data.

### 9.3 How (Implementation)

```python
@partial(jit, static_argnums=(3,))
def generate_negative_samples(
    key: jnp.ndarray,
    positive_input: jnp.ndarray,
    n_negatives: int,
    config: Config
) -> jnp.ndarray:
    """
    Generate corrupted versions of the input.
    
    Strategies:
    1. Random shuffle
    2. Random noise
    3. Replace with random one-hot
    4. Temporal shift (if sequential)
    """
    keys = random.split(key, n_negatives)
    negatives = []
    
    for i, k in enumerate(keys):
        k1, k2 = random.split(k)
        
        strategy = i % 3
        
        if strategy == 0:
            # Random shuffle
            neg = random.permutation(k1, positive_input)
        elif strategy == 1:
            # Add noise
            noise = random.normal(k1, positive_input.shape) * 0.3
            neg = jnp.clip(positive_input + noise, 0.0, 1.0)
        else:
            # Random one-hot
            idx = random.randint(k1, (), 0, config.n_peripheral)
            neg = jax.nn.one_hot(idx, config.n_peripheral)
        
        negatives.append(neg)
    
    return jnp.stack(negatives)


@partial(jit, static_argnums=(3,))
def contrastive_loss(
    state: NetworkState,
    positive_input: jnp.ndarray,
    negative_inputs: jnp.ndarray,
    config: Config
) -> jnp.ndarray:
    """
    Compute contrastive loss.
    
    Low energy (error) on positive, high energy on negatives.
    """
    # Settle on positive
    state_pos = settle(state, positive_input, config)
    energy_pos = jnp.sum(state_pos.errors ** 2)
    
    # Settle on each negative
    def settle_negative(state, neg_input):
        state_neg = settle(state, neg_input, config)
        return jnp.sum(state_neg.errors ** 2)
    
    energies_neg = jax.vmap(lambda neg: settle_negative(state, neg))(negative_inputs)
    mean_energy_neg = jnp.mean(energies_neg)
    
    # Contrastive loss: want energy_pos << energy_neg
    # Use margin-based loss
    margin = config.contrastive_margin  # e.g., 0.1
    loss = jnp.maximum(0, energy_pos - mean_energy_neg + margin)
    
    return loss


@partial(jit, static_argnums=(3,))
def update_weights_contrastive(
    state: NetworkState,
    positive_input: jnp.ndarray,
    negative_inputs: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    Update weights using contrastive signal.
    
    Hebbian on positive, anti-Hebbian on negative.
    """
    # Settle on positive, get errors
    state_pos = settle(state, positive_input, config)
    
    # Standard Hebbian update from positive
    lr = compute_learning_rates(state_pos, config)
    delta_pos = jnp.outer(state_pos.values, state_pos.errors * lr)
    
    # Anti-Hebbian from negatives
    def get_negative_delta(neg_input):
        state_neg = settle(state, neg_input, config)
        lr_neg = compute_learning_rates(state_neg, config)
        return jnp.outer(state_neg.values, state_neg.errors * lr_neg)
    
    deltas_neg = jax.vmap(get_negative_delta)(negative_inputs)
    mean_delta_neg = jnp.mean(deltas_neg, axis=0)
    
    # Combined update: push toward positive, away from negative
    contrastive_weight = config.contrastive_strength  # e.g., 0.5
    delta_W = delta_pos - contrastive_weight * mean_delta_neg
    
    # Apply update
    new_W_td = state.W_td * config.weight_decay + delta_W
    
    # ... (masking, centrality update, etc.)
    
    return state._replace(W_td=new_W_td)
```

### 9.4 Test (Verification)

```python
def test_contrastive_separates_classes():
    """Network should have lower energy on real than corrupted data."""
    
    state = train_with_contrastive(config, n_steps=1000)
    
    # Real patterns
    real_energy = []
    for pattern in real_patterns:
        state_settled = settle(state, pattern, config)
        real_energy.append(jnp.sum(state_settled.errors ** 2))
    
    # Fake patterns
    fake_energy = []
    for _ in range(len(real_patterns)):
        fake = random.permutation(key, real_patterns[0])
        state_settled = settle(state, fake, config)
        fake_energy.append(jnp.sum(state_settled.errors ** 2))
    
    assert jnp.mean(jnp.array(real_energy)) < jnp.mean(jnp.array(fake_energy)), \
        "Real data should have lower energy"


def test_contrastive_prevents_trivial_solutions():
    """Predictions shouldn't collapse to uniform."""
    
    state = train_with_contrastive(config, n_steps=1000)
    
    predictions = compute_predictions(state)
    internal_mask = ~state.is_peripheral & ~state.is_homeostatic
    internal_preds = predictions[internal_mask]
    
    # Should have variance (not all 0.5)
    assert jnp.std(internal_preds) > 0.1, "Predictions shouldn't be uniform"
```

### 9.5 Risk (Considerations)

- **Expensive**: Computing energy on multiple negative samples is slow. Use few negatives (2-4) or amortize.
- **Hard negatives**: Random negatives might be too easy. Consider "hard negative mining" for more challenging examples.
- **Mode collapse**: Network might find shortcuts (e.g., memorize specific patterns). Ensure negative generation is diverse.

---

## 10. Meta-Learned Genesis

### 10.1 Why (Philosophy)

Currently, genesis uses fixed heuristics: "spawn node when error persists, connect to neighbors." But the *disposition to form new beliefs* is itself a belief—it should be learnable.

This is the deepest Quinean point: even our meta-cognitive processes are part of the web, subject to revision based on experience. A network that learns *how* to grow is more adaptive than one with hardcoded growth rules.

### 10.2 What (Specification)

Replace the genesis heuristics with a small learned network (the "meta-controller") that takes in state information and outputs:
1. Whether to spawn a new node
2. Where to spawn (which region)
3. Initial connectivity pattern

Train the meta-controller via reinforcement learning: reward = error reduction after N steps.

### 10.3 How (Implementation)

```python
class MetaController(NamedTuple):
    """Small network that decides genesis actions."""
    # Input: summary stats of current network state
    # Output: spawn decision + connectivity pattern
    
    decision_weights: jnp.ndarray   # [input_dim, hidden_dim]
    decision_bias: jnp.ndarray      # [hidden_dim]
    spawn_weights: jnp.ndarray      # [hidden_dim, 1] - probability of spawning
    location_weights: jnp.ndarray   # [hidden_dim, max_nodes] - where to connect
    strength_weights: jnp.ndarray   # [hidden_dim, max_nodes] - initial weight magnitudes


def init_meta_controller(key, config) -> MetaController:
    """Initialize meta-controller parameters."""
    keys = random.split(key, 5)
    
    input_dim = 32  # Summary stats about network state
    hidden_dim = 16
    
    return MetaController(
        decision_weights=random.normal(keys[0], (input_dim, hidden_dim)) * 0.1,
        decision_bias=jnp.zeros(hidden_dim),
        spawn_weights=random.normal(keys[1], (hidden_dim, 1)) * 0.1,
        location_weights=random.normal(keys[2], (hidden_dim, config.max_nodes)) * 0.1,
        strength_weights=random.normal(keys[3], (hidden_dim, config.max_nodes)) * 0.1,
    )


@jit
def compute_state_summary(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    Compute summary statistics of network state for meta-controller input.
    """
    stats = []
    
    # Error statistics
    active_errors = jnp.where(state.active, state.errors, jnp.nan)
    stats.extend([
        jnp.nanmean(active_errors),
        jnp.nanstd(active_errors),
        jnp.nanmax(jnp.abs(active_errors)),
    ])
    
    # Persistent error statistics
    stats.extend([
        jnp.nanmean(state.persistent_error),
        jnp.nanmax(state.persistent_error),
        jnp.sum(state.persistent_error > config.error_threshold),  # Count high-error nodes
    ])
    
    # Structural statistics
    stats.extend([
        jnp.sum(state.active) / config.max_nodes,  # Fill ratio
        jnp.nanmean(state.centrality),
        jnp.nanstd(state.centrality),
    ])
    
    # Connectivity statistics
    n_connections = jnp.sum(jnp.abs(state.W_td) > 0.01)
    max_connections = jnp.sum(state.active) ** 2
    stats.append(n_connections / (max_connections + 1))  # Density
    
    # Per-region error (peripheral, low-cent, high-cent)
    # ... add more region-specific stats
    
    # Pad to fixed size
    summary = jnp.array(stats)
    summary = jnp.pad(summary, (0, 32 - len(stats)))
    
    return summary


@jit
def meta_controller_forward(
    meta: MetaController,
    state_summary: jnp.ndarray,
    key: jnp.ndarray
) -> tuple[bool, jnp.ndarray, jnp.ndarray]:
    """
    Run meta-controller to get genesis decision.
    
    Returns:
        should_spawn: boolean
        connection_probs: [max_nodes] probability of connecting to each node
        connection_strengths: [max_nodes] initial weight magnitudes
    """
    # Hidden layer
    hidden = jax.nn.relu(jnp.dot(state_summary, meta.decision_weights) + meta.decision_bias)
    
    # Spawn decision (sigmoid -> Bernoulli sample)
    spawn_logit = jnp.dot(hidden, meta.spawn_weights).squeeze()
    spawn_prob = jax.nn.sigmoid(spawn_logit)
    should_spawn = random.bernoulli(key, spawn_prob)
    
    # Connection probabilities
    connection_logits = jnp.dot(hidden, meta.location_weights)
    connection_probs = jax.nn.sigmoid(connection_logits)
    
    # Connection strengths
    connection_strengths = jax.nn.softplus(jnp.dot(hidden, meta.strength_weights))
    
    return should_spawn, connection_probs, connection_strengths


@partial(jit, static_argnums=(3,))
def genesis_meta(
    state: NetworkState,
    meta: MetaController,
    key: jnp.ndarray,
    config: Config
) -> tuple[NetworkState, jnp.ndarray]:
    """
    Genesis using meta-controller.
    
    Returns: (new_state, log_prob) where log_prob is for REINFORCE.
    """
    k1, k2, k3 = random.split(key, 3)
    
    # Compute state summary
    state_summary = compute_state_summary(state, config)
    
    # Get meta-controller decision
    should_spawn, conn_probs, conn_strengths = meta_controller_forward(meta, state_summary, k1)
    
    # Find available slot
    available = ~state.active
    new_idx = jnp.argmax(available)
    has_slot = jnp.any(available)
    
    # Actually spawn?
    do_spawn = should_spawn & has_slot
    
    # Sample connections (Bernoulli for each potential connection)
    connection_mask = random.bernoulli(k2, conn_probs) & state.active
    
    # Create weights
    new_outgoing = connection_mask * conn_strengths * random.normal(k3, (config.max_nodes,))
    new_incoming = connection_mask * conn_strengths * 0.5 * random.normal(k3, (config.max_nodes,))
    
    # Apply conditionally
    new_active = lax.cond(do_spawn, 
                          lambda a: a.at[new_idx].set(True),
                          lambda a: a,
                          state.active)
    new_W_td = lax.cond(do_spawn,
                        lambda W: W.at[new_idx, :].set(new_outgoing),
                        lambda W: W,
                        state.W_td)
    # ... (similarly for W_bu, metadata)
    
    # Log probability for REINFORCE
    spawn_prob = jax.nn.sigmoid(jnp.dot(
        jax.nn.relu(jnp.dot(state_summary, meta.decision_weights) + meta.decision_bias),
        meta.spawn_weights
    ).squeeze())
    log_prob = jnp.where(should_spawn, jnp.log(spawn_prob + 1e-8), jnp.log(1 - spawn_prob + 1e-8))
    
    return state._replace(active=new_active, W_td=new_W_td), log_prob


def update_meta_controller(
    meta: MetaController,
    log_probs: list,
    rewards: list,
    config: Config
) -> MetaController:
    """
    REINFORCE update for meta-controller.
    
    reward = error_before - error_after (positive if genesis helped)
    """
    lr_meta = config.meta_learning_rate  # e.g., 0.001
    
    # Baseline (variance reduction)
    baseline = jnp.mean(jnp.array(rewards))
    
    # Policy gradient
    advantage = jnp.array(rewards) - baseline
    weighted_log_probs = jnp.array(log_probs) * advantage
    
    # Gradient step (simplified - in practice use JAX grad)
    # This is a placeholder; real implementation needs proper autodiff
    
    return meta  # Updated meta-controller
```

### 10.4 Test (Verification)

```python
def test_meta_learns_to_spawn_on_high_error():
    """Meta-controller should learn to spawn when error is high."""
    
    # Train meta-controller
    meta = train_meta_controller(config, n_episodes=100)
    
    # Test: high-error state should trigger spawn
    state_high_error = create_state_with_persistent_error(0.5)
    summary_high = compute_state_summary(state_high_error, config)
    
    spawn_probs_high = []
    for _ in range(100):
        should_spawn, _, _ = meta_controller_forward(meta, summary_high, key)
        spawn_probs_high.append(float(should_spawn))
    
    # Test: low-error state should not trigger spawn
    state_low_error = create_state_with_persistent_error(0.05)
    summary_low = compute_state_summary(state_low_error, config)
    
    spawn_probs_low = []
    for _ in range(100):
        should_spawn, _, _ = meta_controller_forward(meta, summary_low, key)
        spawn_probs_low.append(float(should_spawn))
    
    assert jnp.mean(jnp.array(spawn_probs_high)) > jnp.mean(jnp.array(spawn_probs_low)), \
        "Should spawn more often when error is high"


def test_meta_improves_over_heuristic():
    """Meta-learned genesis should outperform fixed heuristics."""
    
    # Train with heuristic genesis
    state_heuristic, error_heuristic = train_qspn(config, genesis_fn=genesis_heuristic)
    
    # Train with meta genesis
    meta = train_meta_controller(config, n_episodes=50)
    state_meta, error_meta = train_qspn(config, genesis_fn=lambda s, k: genesis_meta(s, meta, k, config))
    
    # Meta should achieve lower error (given enough training)
    assert error_meta[-1] <= error_heuristic[-1] * 1.1, \
        "Meta should be competitive with heuristic"
```

### 10.5 Risk (Considerations)

- **High variance**: REINFORCE has notoriously high variance. Use baselines, entropy regularization, or actor-critic.
- **Expensive**: Training meta-controller requires many episodes. Consider pre-training on synthetic states.
- **Complexity**: This adds significant implementation complexity. Only worth it if simpler heuristics are clearly insufficient.
- **Stability**: Meta-controller could learn pathological strategies (always spawn, never spawn). Add regularization.

---

## 11. Integration Strategy

### 11.1 Incremental Approach

Don't implement everything at once. Suggested order:

**Phase 1: Stability and Efficiency (Low Risk)**
1. Normalization (Section 3)
2. Residual connections (Section 2)
3. Sparse connectivity (Section 5)

**Phase 2: Enhanced Learning (Medium Risk)**
4. Adaptive optimizer (Section 4)
5. Precision weighting (Section 8)

**Phase 3: Dynamic Computation (Higher Complexity)**
6. Gating mechanisms (Section 6)
7. Attention modulation (Section 1)

**Phase 4: Advanced (Highest Complexity)**
8. Mixture of experts (Section 7)
9. Contrastive learning (Section 9)
10. Meta-learned genesis (Section 10)

### 11.2 Configuration Structure

```python
class ModernQSPNConfig(NamedTuple):
    """Configuration with all enhancement flags."""
    
    # Original parameters
    max_nodes: int = 128
    n_peripheral: int = 16
    n_homeostatic: int = 2
    # ... etc
    
    # Phase 1: Stability
    use_layer_norm: bool = True
    use_residual: bool = True
    skip_connection_strength: float = 0.1
    use_sparse: bool = True
    max_connections_per_node: int = 16
    
    # Phase 2: Learning
    use_adam: bool = True
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    use_precision: bool = True
    precision_learning_rate: float = 0.01
    
    # Phase 3: Dynamic
    use_gating: bool = False
    gate_learning_rate: float = 0.01
    use_attention: bool = False
    attention_dim: int = 16
    
    # Phase 4: Advanced
    use_moe: bool = False
    active_subset_size: int = 32
    use_contrastive: bool = False
    contrastive_strength: float = 0.5
    use_meta_genesis: bool = False
    meta_learning_rate: float = 0.001
```

### 11.3 Ablation Framework

```python
def run_ablation_study(base_config, task, n_runs=5):
    """
    Test contribution of each enhancement.
    """
    results = {}
    
    # Baseline (all off)
    config_baseline = base_config._replace(
        use_layer_norm=False,
        use_residual=False,
        use_adam=False,
        # ... all False
    )
    results['baseline'] = train_and_evaluate(config_baseline, task, n_runs)
    
    # Each enhancement individually
    enhancements = [
        ('layer_norm', {'use_layer_norm': True}),
        ('residual', {'use_residual': True}),
        ('adam', {'use_adam': True}),
        # ...
    ]
    
    for name, changes in enhancements:
        config = config_baseline._replace(**changes)
        results[name] = train_and_evaluate(config, task, n_runs)
    
    # All enhancements
    results['all'] = train_and_evaluate(base_config, task, n_runs)
    
    return results
```

---

## 12. Experimental Protocol

### 12.1 Baseline Experiments

Before adding enhancements, establish baselines:

```python
BASELINE_EXPERIMENTS = [
    # Verify Quinean mechanism works
    {
        'name': 'centrality_plasticity',
        'test': 'Peripheral nodes have higher learning rate than core',
        'metric': 'lr_peripheral / lr_core > 5',
    },
    {
        'name': 'core_stability',
        'test': 'High-centrality nodes change less during training',
        'metric': 'weight_change_core < weight_change_peripheral * 0.5',
    },
    {
        'name': 'genesis_on_error',
        'test': 'Persistent error triggers node spawning',
        'metric': 'spawn_rate(high_error) > spawn_rate(low_error) * 2',
    },
    {
        'name': 'decay_of_useless',
        'test': 'Nodes with negative utility get pruned',
        'metric': 'n_pruned_negative_utility > 0',
    },
]
```

### 12.2 Enhancement Experiments

For each enhancement:

```python
ENHANCEMENT_EXPERIMENT_TEMPLATE = {
    'enhancement': 'attention_modulation',
    'hypotheses': [
        'Different contexts activate different effective weights',
        'Attention doesn\'t destroy centrality-plasticity relationship',
        'Final error is lower than without attention',
    ],
    'metrics': [
        'attention_context_variance',
        'centrality_lr_correlation',
        'final_mse',
    ],
    'comparisons': [
        'vs_baseline',
        'vs_transformer',
    ],
}
```

### 12.3 Reporting Template

For each experiment, report:

```markdown
## Experiment: [Name]

### Configuration
- Base config: [...]
- Enhancements enabled: [...]
- Task: [...]

### Results

| Metric | Baseline | Enhanced | Change |
|--------|----------|----------|--------|
| Final MSE | X.XXX | X.XXX | -XX% |
| Convergence Steps | XXX | XXX | -XX% |
| Final Node Count | XX | XX | +X |
| Training Time | X.Xs | X.Xs | +XX% |

### Qualitative Observations
- [...]

### Conclusion
- [Enhancement] [did/did not] improve [metric]
- Trade-off: [...]
- Recommendation: [use/don't use] for [context]
```

---

## Appendix: File Structure

```
qspn/
├── core/
│   ├── state.py           # NetworkState, Config
│   ├── dynamics.py        # Settling, prediction, error
│   ├── learning.py        # Weight updates, centrality
│   └── genesis.py         # Growth and decay
│
├── enhancements/
│   ├── attention.py       # Section 1
│   ├── residual.py        # Section 2
│   ├── normalization.py   # Section 3
│   ├── optimizer.py       # Section 4
│   ├── sparsity.py        # Section 5
│   ├── gating.py          # Section 6
│   ├── moe.py             # Section 7
│   ├── precision.py       # Section 8
│   ├── contrastive.py     # Section 9
│   └── meta_genesis.py    # Section 10
│
├── tasks/
│   ├── sequences.py       # Sequence prediction tasks
│   └── evaluation.py      # Metrics, comparison
│
├── experiments/
│   ├── ablation.py        # Ablation studies
│   ├── comparison.py      # QSPN vs Transformer
│   └── visualization.py   # Plotting utilities
│
├── tests/
│   ├── test_core.py
│   └── test_enhancements.py
│
└── run_experiments.py     # Main entry point
```

---

## Final Notes

### Preserving the Quinean Character

Every enhancement should be evaluated against:

1. **Does it preserve centrality-based plasticity?** Core beliefs must still resist revision.
2. **Does it preserve structural learning?** The network must still grow and prune.
3. **Does it preserve holistic dynamics?** Error must still propagate through the web.

If an enhancement breaks any of these, it's not an improvement—it's a different architecture.

### When in Doubt

The simplest version that works is the best. Add complexity only when:
1. There's a clear performance problem
2. The enhancement addresses that specific problem
3. The enhancement doesn't break existing properties

### Success Metric

The ultimate success isn't "QSPN beats Transformers." It's:

> Can we observe the predicted Quinean dynamics—core protection, peripheral plasticity, emergent logical structure—in a computationally realized system?

If yes, that's philosophically significant regardless of benchmark performance.