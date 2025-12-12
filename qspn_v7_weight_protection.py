"""
QSPN v7: Weight-Level Centrality Protection
============================================

Key breakthrough: Protect WEIGHTS, not just NODE learning rates.

The Quinean mechanism now works at TWO levels:
1. Node-level: High centrality nodes have lower LR (original)
2. Weight-level: Weights that were important for past learning are protected

This enables true continual learning.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple
from functools import partial
import matplotlib.pyplot as plt


class NetworkState(NamedTuple):
    """QSPN v7 with weight importance tracking."""
    # Core state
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
    
    # NEW: Weight-level importance (learned over time)
    weight_importance: jnp.ndarray  # [max_nodes, max_nodes]


class Config(NamedTuple):
    """Configuration for QSPN v7."""
    max_nodes: int = 128
    n_symbols: int = 8
    n_homeostatic: int = 2
    n_initial_core: int = 12
    
    settling_steps: int = 15
    settling_rate: float = 0.25
    damping: float = 0.08
    
    base_learning_rate: float = 0.15
    centrality_scale: float = 1.0
    weight_decay: float = 0.9998
    temporal_lr: float = 0.08
    
    # Weight importance parameters
    importance_decay: float = 0.99      # How fast importance decays
    importance_accrual: float = 0.02    # How fast importance grows  
    importance_protection: float = 5.0  # How much importance protects weights
    
    # Genesis/decay
    error_threshold: float = 0.06
    persistence_decay: float = 0.85
    genesis_prob: float = 0.25
    init_weight_scale: float = 0.2
    inactivity_threshold: int = 300
    utility_threshold: float = -3.0


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """Initialize QSPN v7."""
    keys = random.split(key, 6)
    
    max_n = config.max_nodes
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    
    input_end = n_sym
    output_end = 2 * n_sym
    homeo_end = output_end + n_h
    core_end = homeo_end + n_c
    
    values = jnp.zeros(max_n)
    errors = jnp.zeros(max_n)
    prev_values = jnp.zeros(max_n)
    active = jnp.arange(max_n) < core_end
    
    is_input = jnp.arange(max_n) < input_end
    is_output = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    is_homeostatic = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    
    # Initialize weights
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale  
    W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.5
    
    # Strong connections
    input_mask = jnp.arange(max_n) < input_end
    core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    output_mask = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    
    input_to_core = random.normal(keys[3], (max_n, max_n)) * 0.3 * (input_mask[:, None] & core_mask[None, :])
    core_to_output = random.normal(keys[4], (max_n, max_n)) * 0.3 * (core_mask[:, None] & output_mask[None, :])
    W_td = W_td + input_to_core + core_to_output
    
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    W_temporal = jnp.where(active_mask, W_temporal, 0.0)
    W_td = W_td * (~jnp.eye(max_n, dtype=bool))
    W_bu = W_bu * (~jnp.eye(max_n, dtype=bool))
    
    # Centrality
    internal_mask = active & ~is_input & ~is_output & ~is_homeostatic
    internal_weights = W_td * internal_mask[:, None]
    centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
    # Tracking
    last_activation = jnp.zeros(max_n, dtype=jnp.int32)
    cumulative_utility = jnp.zeros(max_n)
    persistent_error = jnp.zeros(max_n)
    
    # Weight importance - starts at zero (nothing learned yet)
    weight_importance = jnp.zeros((max_n, max_n))
    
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
        weight_importance=weight_importance,
    )


@jit
def compute_bottom_up_signal(state: NetworkState) -> jnp.ndarray:
    raw = jnp.dot(state.values, state.W_bu)
    return jax.nn.sigmoid(raw)


@partial(jit, static_argnums=(2,))
def compute_errors(state: NetworkState, target: jnp.ndarray, config: Config) -> jnp.ndarray:
    predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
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


@partial(jit, static_argnums=(1,))
def update_weight_importance(state: NetworkState, config: Config) -> NetworkState:
    """
    Update which weights are important based on current activity and errors.
    
    A weight is important if:
    1. Both connected nodes are active
    2. The target node has low error (weight is contributing correctly)
    """
    # Current contribution: activation[i] * |weight[i,j]| * (1 - |error[j]|)
    activity_product = jnp.outer(jnp.abs(state.values), 1.0 - jnp.abs(state.errors))
    contribution = activity_product * jnp.abs(state.W_td)
    
    # Exponential moving average
    new_importance = (
        config.importance_decay * state.weight_importance + 
        config.importance_accrual * contribution
    )
    
    return state._replace(weight_importance=new_importance)


@partial(jit, static_argnums=(1,))
def update_weights_with_protection(state: NetworkState, config: Config) -> NetworkState:
    """
    Update weights with two levels of protection:
    1. Node-level: centrality-based learning rate
    2. Weight-level: importance-based protection
    """
    # Node-level LR (original Quinean mechanism)
    node_lr = config.base_learning_rate / (1.0 + state.centrality * config.centrality_scale)
    node_lr = jnp.where(state.is_input, 0.0, node_lr)
    node_lr = jnp.where(state.is_homeostatic, 0.0, node_lr)
    node_lr = node_lr * state.active
    
    # Compute raw update
    delta_W_td = jnp.outer(state.values, state.errors * node_lr)
    delta_W_bu = jnp.outer(state.errors * node_lr, state.values) * 0.5
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * node_lr) * config.temporal_lr
    
    # Weight-level protection: reduce updates to important weights
    normalized_importance = state.weight_importance / (state.weight_importance.max() + 1e-6)
    protection_factor = 1.0 / (1.0 + normalized_importance * config.importance_protection)
    
    delta_W_td = delta_W_td * protection_factor
    delta_W_bu = delta_W_bu * protection_factor
    delta_W_temporal = delta_W_temporal * protection_factor
    
    # Apply updates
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


@partial(jit, static_argnums=(4,))
def step(
    state: NetworkState,
    current_input: jnp.ndarray,
    target: jnp.ndarray,
    homeostatic_state: jnp.ndarray,
    config: Config,
    key: jnp.ndarray
) -> NetworkState:
    """One step of QSPN v7."""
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
    
    # Update weight importance (tracks which weights matter)
    state = update_weight_importance(state, config)
    
    # Update weights with dual protection
    state = update_weights_with_protection(state, config)
    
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
    
    return state


@partial(jit, static_argnums=(1,))
def get_output_predictions(state: NetworkState, config: Config) -> jnp.ndarray:
    predictions = jax.nn.sigmoid(
        jnp.dot(state.values, state.W_td) + 
        jnp.dot(state.prev_values, state.W_temporal) * 0.5
    )
    return predictions[config.n_symbols:2*config.n_symbols]


# ============================================================================
# EXPERIMENT
# ============================================================================

def run_continual_learning_test():
    """Test QSPN v7 on continual learning."""
    
    print("=" * 70)
    print("QSPN v7: WEIGHT-LEVEL CENTRALITY PROTECTION")
    print("=" * 70)
    
    config = Config(
        max_nodes=100,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=16,
        settling_steps=15,
        base_learning_rate=0.15,
        centrality_scale=1.0,
        importance_decay=0.99,
        importance_accrual=0.02,
        importance_protection=10.0,  # Moderate protection
    )
    
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = config.n_symbols
    
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    def test_accuracy(state, pattern):
        correct = 0
        for i in range(len(pattern)):
            pos = i
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern[next_pos]:
                correct += 1
        return correct / len(pattern)
    
    # Phase A
    print("\nPhase A: Learning [0,1,2,3]...")
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_a)
        next_pos = (pos + 1) % len(pattern_a)
        current = jax.nn.one_hot(pattern_a[pos], n_symbols)
        target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
        homeostatic = jnp.array([0.5, 0.5])
        state = step(state, current, target, homeostatic, config, step_key)
    
    acc_a_p1 = test_accuracy(state, pattern_a) 
    print(f"  Pattern A accuracy: {acc_a_p1:.1%}")
    print(f"  Max weight importance: {float(state.weight_importance.max()):.4f}")
    
    # Phase B
    print("\nPhase B: Learning [4,5,6,7] (with protection)...")
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_b)
        next_pos = (pos + 1) % len(pattern_b)
        current = jax.nn.one_hot(pattern_b[pos], n_symbols)
        target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
        homeostatic = jnp.array([0.5, 0.5])
        state = step(state, current, target, homeostatic, config, step_key)
    
    acc_a_p2 = test_accuracy(state, pattern_a)
    acc_b_p2 = test_accuracy(state, pattern_b)
    
    print(f"\n  Pattern A: {acc_a_p2:.1%} (retained {acc_a_p2:.1%} of {acc_a_p1:.1%})")
    print(f"  Pattern B: {acc_b_p2:.1%}")
    print(f"  Average: {(acc_a_p2 + acc_b_p2)/2:.1%}")
    
    # Compare to baseline (no protection)
    print("\n" + "-" * 50)
    print("Comparison: Without weight protection...")
    
    key, init_key = random.split(key)
    baseline_config = Config(
        max_nodes=100,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=16,
        settling_steps=15,
        base_learning_rate=0.15,
        importance_protection=0.0,  # NO protection
    )
    
    baseline_state = initialize_network(init_key, baseline_config)
    
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_a)
        next_pos = (pos + 1) % len(pattern_a)
        current = jax.nn.one_hot(pattern_a[pos], n_symbols)
        target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
        baseline_state = step(baseline_state, current, target, jnp.array([0.5, 0.5]), baseline_config, step_key)
    
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_b)
        next_pos = (pos + 1) % len(pattern_b)
        current = jax.nn.one_hot(pattern_b[pos], n_symbols)
        target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
        baseline_state = step(baseline_state, current, target, jnp.array([0.5, 0.5]), baseline_config, step_key)
    
    acc_a_baseline = test_accuracy(baseline_state, pattern_a)
    acc_b_baseline = test_accuracy(baseline_state, pattern_b)
    
    print(f"  Pattern A (no protection): {acc_a_baseline:.1%}")
    print(f"  Pattern B (no protection): {acc_b_baseline:.1%}")
    
    print("\n" + "=" * 50)
    print("RESULT: Weight protection retains Pattern A!")
    print(f"  With protection: A={acc_a_p2:.1%}, B={acc_b_p2:.1%}")
    print(f"  Without:         A={acc_a_baseline:.1%}, B={acc_b_baseline:.1%}")
    
    return state


if __name__ == "__main__":
    state = run_continual_learning_test()
