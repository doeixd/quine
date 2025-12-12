"""
QSPN v3: Learned Centrality-Based Plasticity
=============================================

Key innovation: Instead of a fixed formula lr = base_lr / (1 + centrality * scale),
we learn the optimal relationship between centrality and plasticity.

Approaches implemented:
1. Learnable per-node plasticity scaling
2. Learnable global centrality exponent
3. Meta-gradient optimization of plasticity parameters
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax, grad, value_and_grad
from typing import NamedTuple
from functools import partial
import optax


# ============================================================================
# DATA STRUCTURES
# ============================================================================

class NetworkState(NamedTuple):
    """Complete state of QSPN v3."""
    
    # Core state (same as v2)
    values: jnp.ndarray
    errors: jnp.ndarray
    active: jnp.ndarray
    centrality: jnp.ndarray
    W_td: jnp.ndarray
    W_bu: jnp.ndarray
    W_temporal: jnp.ndarray
    prev_values: jnp.ndarray
    
    # Node type masks
    is_input: jnp.ndarray
    is_output: jnp.ndarray
    is_homeostatic: jnp.ndarray
    
    # Tracking
    last_activation: jnp.ndarray
    cumulative_utility: jnp.ndarray
    persistent_error: jnp.ndarray
    timestep: jnp.ndarray
    genesis_count: jnp.ndarray
    
    # NEW: Learnable plasticity parameters
    plasticity_scale: jnp.ndarray     # Per-node scaling [max_nodes]
    plasticity_bias: jnp.ndarray      # Per-node bias [max_nodes]


class PlasticityParams(NamedTuple):
    """Global learnable parameters for the centrality→plasticity mapping."""
    centrality_exponent: jnp.ndarray   # How centrality affects LR (learned)
    centrality_scale: jnp.ndarray      # Scaling factor (learned)
    base_multiplier: jnp.ndarray       # Global LR multiplier (learned)
    temporal_weight: jnp.ndarray       # How much temporal context matters (learned)


class Config(NamedTuple):
    """Configuration for QSPN v3."""
    
    # Architecture
    max_nodes: int = 128
    n_symbols: int = 8
    n_homeostatic: int = 2
    n_initial_core: int = 12
    
    # Settling
    settling_steps: int = 15
    settling_rate: float = 0.25
    damping: float = 0.08
    
    # Base learning (before plasticity modulation)
    base_learning_rate: float = 0.15
    weight_decay: float = 0.9998
    
    # Growth/Decay
    error_threshold: float = 0.06
    persistence_decay: float = 0.85
    genesis_prob: float = 0.25
    init_weight_scale: float = 0.2
    inactivity_threshold: int = 300
    utility_threshold: float = -3.0
    
    # Meta-learning for plasticity
    plasticity_lr: float = 0.01        # Learning rate for plasticity params
    plasticity_momentum: float = 0.9   # Momentum for meta-updates


# ============================================================================
# INITIALIZATION
# ============================================================================

def initialize_plasticity_params(key: jnp.ndarray) -> PlasticityParams:
    """Initialize learnable plasticity parameters."""
    keys = random.split(key, 4)
    
    return PlasticityParams(
        centrality_exponent=jnp.array(1.0),   # Start with linear inverse
        centrality_scale=jnp.array(0.5),      # Start moderate
        base_multiplier=jnp.array(1.0),       # Start at 1x
        temporal_weight=jnp.array(0.5),       # Balance current/temporal
    )


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """Initialize QSPN v3 with learnable plasticity."""
    keys = random.split(key, 6)
    
    max_n = config.max_nodes
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    
    input_end = n_sym
    output_end = 2 * n_sym
    homeo_end = output_end + n_h
    core_end = homeo_end + n_c
    
    # Standard initialization
    values = jnp.zeros(max_n)
    errors = jnp.zeros(max_n)
    prev_values = jnp.zeros(max_n)
    active = jnp.arange(max_n) < core_end
    
    is_input = jnp.arange(max_n) < input_end
    is_output = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    is_homeostatic = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    
    # Weights
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale
    W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.5
    
    # Strong input→core→output connections
    input_mask = jnp.arange(max_n) < input_end
    core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    output_mask = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    
    input_to_core = random.normal(keys[3], (max_n, max_n)) * 0.3 * (input_mask[:, None] & core_mask[None, :])
    core_to_output = random.normal(keys[4], (max_n, max_n)) * 0.3 * (core_mask[:, None] & output_mask[None, :])
    W_td = W_td + input_to_core + core_to_output
    
    # Mask and clean
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    W_temporal = jnp.where(active_mask, W_temporal, 0.0)
    
    diag_mask = ~jnp.eye(max_n, dtype=bool)
    W_td = W_td * diag_mask
    W_bu = W_bu * diag_mask
    
    # Centrality
    internal_mask = active & ~is_input & ~is_output & ~is_homeostatic
    internal_weights = W_td * internal_mask[:, None]
    centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
    # Tracking
    last_activation = jnp.zeros(max_n, dtype=jnp.int32)
    cumulative_utility = jnp.zeros(max_n)
    persistent_error = jnp.zeros(max_n)
    
    # NEW: Per-node learnable plasticity
    # Initialize to neutral (0 means no modification to computed LR)
    plasticity_scale = jnp.ones(max_n)   # Multiply LR by this
    plasticity_bias = jnp.zeros(max_n)   # Add this to LR
    
    return NetworkState(
        values=values,
        errors=errors,
        active=active,
        centrality=centrality,
        W_td=W_td,
        W_bu=W_bu,
        W_temporal=W_temporal,
        prev_values=prev_values,
        is_input=is_input,
        is_output=is_output,
        is_homeostatic=is_homeostatic,
        last_activation=last_activation,
        cumulative_utility=cumulative_utility,
        persistent_error=persistent_error,
        timestep=jnp.array(0, dtype=jnp.int32),
        genesis_count=jnp.array(0, dtype=jnp.int32),
        plasticity_scale=plasticity_scale,
        plasticity_bias=plasticity_bias,
    )


# ============================================================================
# LEARNED PLASTICITY
# ============================================================================

@jit
def compute_learned_learning_rates(
    state: NetworkState, 
    plasticity_params: PlasticityParams,
    base_lr: float
) -> jnp.ndarray:
    """
    Compute learning rates using LEARNED centrality→plasticity mapping.
    
    Instead of: lr = base_lr / (1 + centrality * fixed_scale)
    
    We use: lr = base_multiplier * base_lr * 
                 per_node_scale * 
                 (1 / (1 + centrality ^ exponent * global_scale))
                 + per_node_bias
    
    This allows meta-learning to discover the optimal relationship.
    """
    # Extract learned parameters
    exponent = jnp.clip(plasticity_params.centrality_exponent, 0.1, 3.0)
    scale = jnp.clip(plasticity_params.centrality_scale, 0.01, 5.0)
    multiplier = jnp.clip(plasticity_params.base_multiplier, 0.1, 5.0)
    
    # Compute centrality-based modulation
    # Higher centrality → lower learning rate (but learned exponent/scale)
    centrality_factor = 1.0 / (1.0 + (state.centrality ** exponent) * scale)
    
    # Per-node learned adjustment
    node_scale = jnp.clip(state.plasticity_scale, 0.1, 3.0)
    node_bias = jnp.clip(state.plasticity_bias, -0.05, 0.05)
    
    # Compute final learning rate
    lr = multiplier * base_lr * node_scale * centrality_factor + node_bias
    
    # Ensure non-negative
    lr = jnp.maximum(lr, 0.001)
    
    # Output nodes: always high plasticity (they face experience directly)
    lr = jnp.where(state.is_output, base_lr * multiplier, lr)
    
    # Input nodes: no learning
    lr = jnp.where(state.is_input, 0.0, lr)
    
    # Homeostatic nodes: never learn
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    
    # Only active nodes
    lr = lr * state.active
    
    return lr


# ============================================================================
# CORE DYNAMICS (mostly same as v2)
# ============================================================================

@jit
def compute_predictions(state: NetworkState, plasticity_params: PlasticityParams) -> jnp.ndarray:
    """Predictions with learned temporal weighting."""
    temporal_weight = jnp.clip(plasticity_params.temporal_weight, 0.0, 1.0)
    
    raw_current = jnp.dot(state.values, state.W_td)
    raw_temporal = jnp.dot(state.prev_values, state.W_temporal)
    
    # Learned balance between current and temporal
    raw = raw_current * (1 - temporal_weight * 0.5) + raw_temporal * (temporal_weight * 0.5 + 0.5)
    return jax.nn.sigmoid(raw)


@jit 
def compute_bottom_up_signal(state: NetworkState) -> jnp.ndarray:
    raw = jnp.dot(state.values, state.W_bu)
    return jax.nn.sigmoid(raw)


@partial(jit, static_argnums=(2,))
def compute_errors(state: NetworkState, target: jnp.ndarray, config: Config) -> jnp.ndarray:
    predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))  # Without temporal for error
    bottom_up = compute_bottom_up_signal(state)
    
    reality = bottom_up
    target_padded = jnp.zeros(config.max_nodes)
    target_padded = target_padded.at[config.n_symbols:2*config.n_symbols].set(target)
    reality = jnp.where(state.is_output, target_padded, reality)
    
    errors = (reality - predictions) * state.active
    errors = jnp.where(state.is_input, 0.0, errors)
    
    return errors


@partial(jit, static_argnums=(2,))
def settling_step(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    errors = compute_errors(state, target, config)
    predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
    
    activation_pull = predictions * 0.4
    temporal_pull = jnp.dot(state.prev_values, state.W_temporal) * 0.2
    error_i_cause = jnp.dot(state.W_td, errors)
    
    delta_v = activation_pull + temporal_pull + config.settling_rate * (errors - config.damping * error_i_cause)
    
    is_internal = ~state.is_input & ~state.is_output & ~state.is_homeostatic
    delta_v = jnp.where(is_internal, delta_v, 0.0)
    
    new_values = jnp.clip(state.values + delta_v, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=errors)


@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    def body_fn(i, state):
        return settling_step(state, target, config)
    return lax.fori_loop(0, config.settling_steps, body_fn, state)


# ============================================================================
# WEIGHT UPDATES WITH LEARNED PLASTICITY
# ============================================================================

@partial(jit, static_argnums=(2,))
def update_weights_learned(
    state: NetworkState, 
    plasticity_params: PlasticityParams,
    config: Config
) -> NetworkState:
    """Update weights using LEARNED plasticity."""
    lr = compute_learned_learning_rates(state, plasticity_params, config.base_learning_rate)
    
    # Weight updates
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * 0.5
    
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
    
    # Mask
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    new_W_temporal = jnp.where(active_mask, new_W_temporal, 0.0)
    
    diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
    new_W_td = new_W_td * diag_mask
    new_W_bu = new_W_bu * diag_mask
    
    # Update centrality
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        W_td=new_W_td, W_bu=new_W_bu, W_temporal=new_W_temporal,
        centrality=new_centrality
    )


# ============================================================================
# META-LEARNING: OPTIMIZE PLASTICITY PARAMS
# ============================================================================

def compute_meta_loss(
    plasticity_params: PlasticityParams,
    state: NetworkState,
    inputs_batch: jnp.ndarray,
    targets_batch: jnp.ndarray,
    config: Config
) -> float:
    """
    Meta-loss: How well does the network learn given these plasticity params?
    
    We do a few "inner loop" steps and measure the resulting error.
    """
    n_inner_steps = 5
    
    total_error = 0.0
    current_state = state
    
    for i in range(n_inner_steps):
        current_input = inputs_batch[i % len(inputs_batch)]
        target = targets_batch[i % len(targets_batch)]
        
        # Clamp inputs
        n_sym = config.n_symbols
        new_values = current_state.values.at[:n_sym].set(current_input)
        homeo_start = 2 * n_sym
        new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
        current_state = current_state._replace(values=new_values, prev_values=current_state.values)
        
        # Settle
        current_state = settle(current_state, target, config)
        
        # Compute error
        output_errors = current_state.errors[config.n_symbols:2*config.n_symbols]
        total_error += jnp.mean(output_errors ** 2)
        
        # Update weights with learned plasticity
        current_state = update_weights_learned(current_state, plasticity_params, config)
    
    return total_error / n_inner_steps


@partial(jit, static_argnums=(4,))
def meta_update_plasticity(
    plasticity_params: PlasticityParams,
    state: NetworkState,
    inputs_batch: jnp.ndarray,
    targets_batch: jnp.ndarray,
    config: Config,
    meta_lr: float = 0.01
) -> PlasticityParams:
    """Update plasticity params using gradient descent on meta-loss."""
    
    # Compute gradients of meta-loss w.r.t. plasticity params
    loss, grads = value_and_grad(compute_meta_loss)(
        plasticity_params, state, inputs_batch, targets_batch, config
    )
    
    # Update params
    new_params = PlasticityParams(
        centrality_exponent=plasticity_params.centrality_exponent - meta_lr * grads.centrality_exponent,
        centrality_scale=plasticity_params.centrality_scale - meta_lr * grads.centrality_scale,
        base_multiplier=plasticity_params.base_multiplier - meta_lr * grads.base_multiplier,
        temporal_weight=plasticity_params.temporal_weight - meta_lr * grads.temporal_weight,
    )
    
    return new_params, loss


# ============================================================================
# PER-NODE PLASTICITY ADAPTATION
# ============================================================================

@partial(jit, static_argnums=(2,))
def adapt_node_plasticity(
    state: NetworkState,
    error_history: jnp.ndarray,  # Recent errors for this node
    config: Config
) -> NetworkState:
    """
    Adapt per-node plasticity based on learning performance.
    
    Nodes that are learning well: keep plasticity
    Nodes with persistent high error: increase plasticity
    Nodes with low error: can decrease plasticity (protect)
    """
    # Simple heuristic: if persistent_error is high, increase plasticity
    # If low, decrease it (become more central-like)
    
    error_signal = state.persistent_error
    
    # Adjust plasticity scale based on error
    # High error → increase scale (learn faster)
    # Low error → decrease scale (protect learning)
    adjustment = (error_signal - 0.1) * 0.1  # Small adjustments
    
    new_scale = state.plasticity_scale + adjustment
    new_scale = jnp.clip(new_scale, 0.2, 3.0)
    
    # Only adjust for active internal nodes
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    new_scale = jnp.where(internal_mask, new_scale, state.plasticity_scale)
    
    return state._replace(plasticity_scale=new_scale)


# ============================================================================
# MAIN STEP FUNCTION
# ============================================================================

@partial(jit, static_argnums=(5,))
def step_v3(
    state: NetworkState,
    plasticity_params: PlasticityParams,
    current_input: jnp.ndarray,
    target: jnp.ndarray,
    homeostatic_state: jnp.ndarray,
    config: Config,
    key: jnp.ndarray
) -> NetworkState:
    """One step of QSPN v3 with learned plasticity."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    # Save previous values
    new_prev_values = state.values
    
    # Clamp inputs
    new_values = state.values.at[:n_sym].set(current_input)
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    # Settle
    state = settle(state, target, config)
    
    # Update weights with LEARNED plasticity
    state = update_weights_learned(state, plasticity_params, config)
    
    # Update tracking
    new_persistent = (
        config.persistence_decay * state.persistent_error + 
        (1 - config.persistence_decay) * (state.errors ** 2)
    )
    is_active_now = state.values > 0.05
    new_last_activation = jnp.where(is_active_now, state.timestep, state.last_activation)
    utility_delta = state.values * (0.5 - jnp.abs(state.errors)) * state.active
    new_utility = state.cumulative_utility + utility_delta
    
    state = state._replace(
        persistent_error=new_persistent,
        last_activation=new_last_activation,
        cumulative_utility=new_utility,
        timestep=state.timestep + 1
    )
    
    # Adapt per-node plasticity
    state = adapt_node_plasticity(state, new_persistent, config)
    
    return state


@partial(jit, static_argnums=(1,))
def get_output_predictions(state: NetworkState, config: Config) -> jnp.ndarray:
    predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td) + 
                                  jnp.dot(state.prev_values, state.W_temporal) * 0.5)
    return predictions[config.n_symbols:2*config.n_symbols]


# ============================================================================
# DEMO
# ============================================================================

def demo_learned_plasticity():
    """Demo showing learned plasticity optimization."""
    import matplotlib.pyplot as plt
    
    print("=" * 60)
    print("QSPN v3: LEARNED CENTRALITY-BASED PLASTICITY")
    print("=" * 60)
    
    config = Config(
        max_nodes=64,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
    )
    
    key = random.PRNGKey(42)
    
    # Initialize
    key, init_key, plasticity_key = random.split(key, 3)
    state = initialize_network(init_key, config)
    plasticity_params = initialize_plasticity_params(plasticity_key)
    
    print(f"\nInitial plasticity params:")
    print(f"  centrality_exponent: {float(plasticity_params.centrality_exponent):.3f}")
    print(f"  centrality_scale: {float(plasticity_params.centrality_scale):.3f}")
    print(f"  base_multiplier: {float(plasticity_params.base_multiplier):.3f}")
    print(f"  temporal_weight: {float(plasticity_params.temporal_weight):.3f}")
    
    # Pattern
    pattern = jnp.array([0, 1, 2, 3, 2, 1])
    n_symbols = config.n_symbols
    
    # Training with meta-learning
    n_epochs = 20
    steps_per_epoch = 100
    meta_update_interval = 20
    
    history = {
        'accuracy': [],
        'error': [],
        'exponent': [],
        'scale': [],
        'multiplier': [],
    }
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        correct = 0
        total = 0
        
        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)
            
            pos = step_i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            current_input = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            homeostatic_state = jnp.array([0.5, 0.5])
            
            state = step_v3(state, plasticity_params, current_input, target, 
                           homeostatic_state, config, step_key)
            
            output_error = jnp.mean(state.errors[config.n_symbols:2*config.n_symbols] ** 2)
            epoch_error += output_error
            
            output_preds = get_output_predictions(state, config)
            if jnp.argmax(output_preds) == pattern[next_pos]:
                correct += 1
            total += 1
            
            # Meta-update plasticity params periodically
            if (epoch * steps_per_epoch + step_i) % meta_update_interval == 0 and step_i >= 5:
                # Create small batch for meta-update
                batch_inputs = jnp.stack([jax.nn.one_hot(pattern[j % len(pattern)], n_symbols) 
                                          for j in range(5)])
                batch_targets = jnp.stack([jax.nn.one_hot(pattern[(j+1) % len(pattern)], n_symbols) 
                                           for j in range(5)])
                
                plasticity_params, meta_loss = meta_update_plasticity(
                    plasticity_params, state, batch_inputs, batch_targets, config
                )
        
        history['accuracy'].append(correct / total)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['exponent'].append(float(plasticity_params.centrality_exponent))
        history['scale'].append(float(plasticity_params.centrality_scale))
        history['multiplier'].append(float(plasticity_params.base_multiplier))
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{n_epochs}: Accuracy={history['accuracy'][-1]:.1%}, "
                  f"Error={history['error'][-1]:.4f}")
    
    print(f"\nFinal plasticity params:")
    print(f"  centrality_exponent: {float(plasticity_params.centrality_exponent):.3f}")
    print(f"  centrality_scale: {float(plasticity_params.centrality_scale):.3f}")
    print(f"  base_multiplier: {float(plasticity_params.base_multiplier):.3f}")
    print(f"  temporal_weight: {float(plasticity_params.temporal_weight):.3f}")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(history['accuracy'])
    axes[0, 0].set_title('Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylim([0, 1.1])
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(history['error'])
    axes[0, 1].set_title('Error')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(history['exponent'], label='exponent')
    axes[1, 0].plot(history['scale'], label='scale')
    axes[1, 0].set_title('Learned Centrality Parameters')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(history['multiplier'])
    axes[1, 1].set_title('Base LR Multiplier')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('qspn_v3_learned_plasticity.png', dpi=150)
    print("\nSaved to qspn_v3_learned_plasticity.png")
    
    return state, plasticity_params, history


if __name__ == "__main__":
    state, params, history = demo_learned_plasticity()
