"""
QSPN v9: Refined Quinean Architecture
=====================================

Building on v8 (Core-Periphery), this version adds:
1. "Targeted Updates" (Task Attention):
   - When training Task B, we only care about errors on Task B's outputs.
   - We IGNOR errors on Task A's outputs (preventing "unlearning").
   - This implements "epistemic modesty" - don't revise beliefs about things you aren't currently observing.

2. "Diamond Core" (Exponential Protection):
   - Core nodes are protected exponentially, making them virtually frozen.
   - Core Threshold is raised to strictly filter for truly foundational nodes.

3. "Adaptive Genesis" (Retained from v8):
   - Dense -> Sparse genesis.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple
from functools import partial

class NetworkState(NamedTuple):
    """QSPN v9 state."""
    values: jnp.ndarray
    errors: jnp.ndarray
    active: jnp.ndarray
    centrality: jnp.ndarray
    
    W_td: jnp.ndarray
    W_bu: jnp.ndarray
    W_temporal: jnp.ndarray
    prev_values: jnp.ndarray
    
    is_input: jnp.ndarray
    is_output: jnp.ndarray
    is_homeostatic: jnp.ndarray
    is_core: jnp.ndarray
    task_affinity: jnp.ndarray
    
    last_activation: jnp.ndarray
    cumulative_utility: jnp.ndarray
    persistent_error: jnp.ndarray
    timestep: jnp.ndarray
    genesis_count: jnp.ndarray
    current_task: jnp.ndarray


class Config(NamedTuple):
    max_nodes: int = 128
    n_symbols: int = 8
    n_homeostatic: int = 2
    n_initial_core: int = 12
    
    settling_steps: int = 15
    settling_rate: float = 0.25
    damping: float = 0.08
    
    base_learning_rate: float = 0.12
    weight_decay: float = 0.9999  # Slower decay
    temporal_lr: float = 0.08
    
    # Core parameters
    core_protection: float = 10.0      # Base for exponential protection
    periphery_plasticity: float = 2.0
    core_threshold: float = 25.0       # Strict threshold check
    
    # Genesis parameters
    error_threshold: float = 0.05
    persistence_decay: float = 0.85
    genesis_prob: float = 0.3
    init_weight_scale: float = 0.25


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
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
    
    is_core = jnp.zeros(max_n, dtype=bool)
    is_core = is_core.at[homeo_end:core_end].set(True)
    
    task_affinity = jnp.zeros(max_n)
    
    # Weights
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.3
    
    # Inputs -> Core -> Outputs
    input_mask = jnp.arange(max_n) < input_end
    core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    output_mask = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    
    input_to_core = random.normal(keys[3], (max_n, max_n)) * 0.4 * (input_mask[:, None] & core_mask[None, :])
    core_to_output = random.normal(keys[4], (max_n, max_n)) * 0.3 * (core_mask[:, None] & output_mask[None, :])
    W_td = W_td + input_to_core + core_to_output
    
    # Mask
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    W_temporal = jnp.where(active_mask, W_temporal, 0.0)
    W_td = W_td * (~jnp.eye(max_n, dtype=bool))
    W_bu = W_bu * (~jnp.eye(max_n, dtype=bool))
    
    centrality = jnp.zeros(max_n)
    centrality = jnp.where(is_core, 5.0, centrality)
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
    return NetworkState(
        values=values, errors=errors, active=active, centrality=centrality,
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal, prev_values=prev_values,
        is_input=is_input, is_output=is_output, is_homeostatic=is_homeostatic,
        is_core=is_core, task_affinity=task_affinity,
        last_activation=jnp.zeros(max_n, dtype=jnp.int32),
        cumulative_utility=jnp.zeros(max_n),
        persistent_error=jnp.zeros(max_n),
        timestep=jnp.array(0, dtype=jnp.int32),
        genesis_count=jnp.array(0, dtype=jnp.int32),
        current_task=jnp.array(0, dtype=jnp.int32),
    )


@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """Refined Learning Rates: Exponential Protection."""
    
    # Exponential protection for Core nodes
    # LR = base * exp(-centrality/scale)
    # This makes protection much stronger for high centrality
    core_factor = jnp.exp(-state.centrality / 10.0) 
    core_lr = config.base_learning_rate * core_factor
    
    # Periphery
    periphery_lr = config.base_learning_rate * config.periphery_plasticity
    
    # Select
    lr = jnp.where(state.is_core, core_lr, periphery_lr)
    
    # Zero out fixed nodes
    lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr)
    lr = lr * state.active
    
    return lr


@partial(jit, static_argnums=(1,))
def genesis_peripheral(state: NetworkState, config: Config, key: jnp.ndarray, task_id: int) -> NetworkState:
    """Adaptive Genesis: Dense -> Sparse."""
    max_error = jnp.max(state.persistent_error)
    spawn_condition = max_error > config.error_threshold
    first_inactive = jnp.argmax(~state.active)
    can_spawn = first_inactive < config.max_nodes - 1
    
    should_spawn = spawn_condition & can_spawn
    do_spawn = should_spawn & (random.uniform(key) < config.genesis_prob)
    
    keys = random.split(key, 4)
    new_active = state.active.at[first_inactive].set(do_spawn | state.active[first_inactive])
    
    # Adaptive Connectivity
    # Tuned: Start 0.3, Decay 0.002, Min 0.05
    base_connectivity = 0.3
    decay_rate = 0.002
    curr_conn = base_connectivity * jnp.exp(-decay_rate * state.timestep)
    curr_conn = jnp.maximum(curr_conn, 0.05)
    
    input_sparse = random.uniform(keys[2], (config.max_nodes,)) < curr_conn
    output_sparse = random.uniform(keys[3], (config.max_nodes,)) < curr_conn
    
    input_w = random.normal(keys[0], (config.max_nodes,)) * config.init_weight_scale * 0.3
    input_w = jnp.where(state.is_input & input_sparse, input_w, 0.0)
    
    output_w = random.normal(keys[1], (config.max_nodes,)) * config.init_weight_scale * 0.5
    output_w = jnp.where(state.is_output & output_sparse, output_w, 0.0)
    
    new_W_td = state.W_td.at[first_inactive, :].set(jnp.where(do_spawn, output_w, state.W_td[first_inactive, :]))
    new_W_td = new_W_td.at[:, first_inactive].set(jnp.where(do_spawn, input_w, new_W_td[:, first_inactive]))
    
    # New nodes start as PERIPHERAL
    new_is_core = state.is_core.at[first_inactive].set(
        jnp.where(do_spawn, False, state.is_core[first_inactive])
    )
    new_centrality = state.centrality.at[first_inactive].set(
        jnp.where(do_spawn, 0.1, state.centrality[first_inactive])
    )
    new_affinity = state.task_affinity.at[first_inactive].set(
        jnp.where(do_spawn, jnp.array(task_id, dtype=jnp.float32), state.task_affinity[first_inactive])
    )
    
    return state._replace(
        active=new_active, W_td=new_W_td, is_core=new_is_core,
        centrality=new_centrality, task_affinity=new_affinity,
        genesis_count=state.genesis_count + jnp.int32(do_spawn)
    )


@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config, target_mask: jnp.ndarray) -> NetworkState:
    """Settle with targeted error masking."""
    n_sym = config.n_symbols
    
    def settling_step(state, _):
        predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
        bottom_up = jax.nn.sigmoid(jnp.dot(state.values, state.W_bu))
        
        reality = bottom_up
        target_padded = jnp.zeros(config.max_nodes)
        target_padded = target_padded.at[n_sym:2*n_sym].set(target)
        reality = jnp.where(state.is_output, target_padded, reality)
        
        # KEY CHANGE: "Targeted Updates"
        # Only compute errors on outputs if they are in the target_mask
        # For non-target outputs, error is 0.0
        
        raw_errors = (reality - predictions) * state.active
        
        # Apply mask to output errors
        # If is_output, error = error * mask
        # If not output, error = error (internal errors propagate)
        is_masked_output = state.is_output & ~target_mask
        errors = jnp.where(is_masked_output, 0.0, raw_errors)
        
        errors = jnp.where(state.is_input, 0.0, errors)
        
        # Settling dynamics
        temporal_pull = jnp.dot(state.prev_values, state.W_temporal) * 0.2
        error_i_cause = jnp.dot(state.W_td, errors)
        delta_v = predictions * 0.4 + temporal_pull + config.settling_rate * (errors - config.damping * error_i_cause)
        
        is_internal = ~state.is_input & ~state.is_output & ~state.is_homeostatic
        delta_v = jnp.where(is_internal, delta_v, 0.0)
        new_values = jnp.clip(state.values + delta_v, 0.0, 1.0)
        
        return state._replace(values=new_values, errors=errors), None
    
    final_state, _ = lax.scan(settling_step, state, None, length=config.settling_steps)
    return final_state


@partial(jit, static_argnums=(1,))
def update_centrality(state: NetworkState, config: Config) -> NetworkState:
    # Activity-based
    activity = state.values * (1.0 - jnp.abs(state.errors))
    
    # Limit centrality growth (saturation)
    # Decay slightly towards 0 if inactive
    new_centrality = 0.995 * state.centrality + 0.01 * activity
    
    # Core nodes - strict preservation
    new_centrality = jnp.where(state.is_core, jnp.maximum(new_centrality, state.centrality), new_centrality)
    
    # Promotion: strict threshold
    new_is_core = state.is_core | (new_centrality > config.core_threshold)
    
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(centrality=new_centrality, is_core=new_is_core)


@partial(jit, static_argnums=(5,))
def step(state, current, target, homeostatic, task_id, config, key, target_output_indices=None):
    """Step with targeted updates."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    state = state._replace(current_task=jnp.array(task_id, dtype=jnp.int32))
    
    new_prev_values = state.values
    new_values = state.values.at[:n_sym].set(current)
    new_values = new_values.at[2*n_sym:2*n_sym+n_h].set(homeostatic)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    # Construct target mask
    # If target_output_indices provided, only those outputs generate error
    target_mask = jnp.ones(config.max_nodes, dtype=bool)
    if target_output_indices is not None:
        # Default all outputs to false
        output_mask = jnp.zeros(config.max_nodes, dtype=bool)
        # Set specific indices to true (shifted by n_sym because outputs start at n_sym)
        # indices passed are 0-7 relative to output layer
        # wait, inputs are 0-7, outputs are 8-15
        
        # Let's simplify: pass absolute indices
        target_mask = target_mask.at[config.n_symbols:2*config.n_symbols].set(False)
        target_mask = target_mask.at[target_output_indices].set(True)
    
    # Settle with mask
    state = settle(state, target, config, target_mask)
    
    # Learning
    lr = compute_learning_rates(state, config)
    
    # Task affinity boost
    task_match = (state.task_affinity == 0) | (state.task_affinity == task_id)
    lr = lr * jnp.where(task_match, 1.0, 0.4) 
    
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * config.temporal_lr
    
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
    
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0) * (~jnp.eye(config.max_nodes, dtype=bool))
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0) * (~jnp.eye(config.max_nodes, dtype=bool))
    new_W_temporal = jnp.where(active_mask, new_W_temporal, 0.0)
    
    state = state._replace(W_td=new_W_td, W_bu=new_W_bu, W_temporal=new_W_temporal)
    
    state = update_centrality(state, config)
    
    new_persistent = config.persistence_decay * state.persistent_error + (1 - config.persistence_decay) * (state.errors ** 2)
    state = state._replace(persistent_error=new_persistent, timestep=state.timestep + 1)
    
    key, genesis_key = random.split(key)
    state = genesis_peripheral(state, config, genesis_key, task_id)
    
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

def run_refined_experiment():
    print("=" * 70)
    print("QSPN v9: Targeted Updates + Frozen Core")
    print("=" * 70)
    
    config = Config(max_nodes=128)
    
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = 8
    
    # Define output indices for each task
    # A: 0-3 -> output nodes 8-11
    indices_a = jnp.array([8, 9, 10, 11])
    # B: 4-7 -> output nodes 12-15
    indices_b = jnp.array([12, 13, 14, 15])
    
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    def test_acc(state, pattern):
        correct = 0
        for i in range(len(pattern)):
            c = jax.nn.one_hot(pattern[i], n_symbols)
            # Full settle for testing (all outputs active)
            new_values = state.values.at[:n_symbols].set(c).at[16:18].set(jnp.array([0.5, 0.5]))
            mask = jnp.ones(config.max_nodes, dtype=bool) 
            test_state = settle(state._replace(values=new_values, prev_values=state.values), jnp.zeros(8), config, mask)
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern[(i+1)%len(pattern)]:
                correct += 1
        return correct / len(pattern)
    
    # Phase 1: Task A
    print("\nPhase 1: Task A [0-3]")
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_a[pos], n_symbols)
        t = jax.nn.one_hot(pattern_a[(pos+1)%4], n_symbols)
        # Pass TARGET indices for A
        state = step(state, c, t, jnp.array([0.5, 0.5]), 1, config, step_key, indices_a)
        
    print(f"  Acc A: {test_acc(state, pattern_a):.1%}")
    print(f"  Nodes: {int(jnp.sum(state.active))} (Core: {int(jnp.sum(state.is_core))})")
    
    # Phase 2: Task B
    print("\nPhase 2: Task B [4-7]")
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_b[pos], n_symbols)
        t = jax.nn.one_hot(pattern_b[(pos+1)%4], n_symbols)
        # Pass TARGET indices for B (Key difference!)
        state = step(state, c, t, jnp.array([0.5, 0.5]), 2, config, step_key, indices_b)
        
    acc_a = test_acc(state, pattern_a)
    acc_b = test_acc(state, pattern_b)
    
    print(f"  Acc A: {acc_a:.1%}")
    print(f"  Acc B: {acc_b:.1%}")
    
    print(f"\nFinal: {int(jnp.sum(state.active))} nodes")
    print(f"  Core: {int(jnp.sum(state.is_core))}")
    print(f"  Task 1: {int(jnp.sum(state.task_affinity==1))}")
    print(f"  Task 2: {int(jnp.sum(state.task_affinity==2))}")

if __name__ == "__main__":
    run_refined_experiment()
