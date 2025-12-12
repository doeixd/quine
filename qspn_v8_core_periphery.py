"""
QSPN v8: Shared Core + Modular Periphery
=========================================

The key insight: Not fully modular, not fully shared.

Architecture:
- CORE nodes: Shared across tasks, high centrality, protected
- PERIPHERAL nodes: Task-specific, spawned by genesis, low centrality

The network should NATURALLY develop this structure:
1. Initial training creates shared core representations
2. New conflicting tasks trigger genesis of peripheral modules
3. Centrality determines what's core (protected) vs peripheral (plastic)

This implements the Quinean vision:
- Logic/math = core (never revised)
- Specific facts = peripheral (easily revised)
- The boundary is learned, not fixed
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple
from functools import partial
import matplotlib.pyplot as plt


class NetworkState(NamedTuple):
    """QSPN v8 with core-periphery structure."""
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
    is_core: jnp.ndarray           # NEW: Whether node is "core" (shared)
    task_affinity: jnp.ndarray     # NEW: Which task(s) this node is for
    
    last_activation: jnp.ndarray
    cumulative_utility: jnp.ndarray
    persistent_error: jnp.ndarray
    timestep: jnp.ndarray
    genesis_count: jnp.ndarray
    current_task: jnp.ndarray      # NEW: Which task we're currently on


class Config(NamedTuple):
    """Configuration with core-periphery parameters."""
    max_nodes: int = 128
    n_symbols: int = 8
    n_homeostatic: int = 2
    n_initial_core: int = 16
    
    settling_steps: int = 15
    settling_rate: float = 0.25
    damping: float = 0.08
    
    base_learning_rate: float = 0.15
    weight_decay: float = 0.9998
    temporal_lr: float = 0.08
    
    # Core-Periphery parameters
    core_protection: float = 5.0       # How much centrality protects core
    periphery_plasticity: float = 2.0  # How much faster periphery learns
    core_threshold: float = 0.5        # Centrality above this = core
    
    # Genesis - now creates PERIPHERAL nodes
    error_threshold: float = 0.08
    persistence_decay: float = 0.85
    genesis_prob: float = 0.3
    init_weight_scale: float = 0.25


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """Initialize with initial core nodes."""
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
    
    # Initial internal nodes are CORE (shared)
    is_core = jnp.zeros(max_n, dtype=bool)
    is_core = is_core.at[homeo_end:core_end].set(True)  # Initial internals are core
    
    # Task affinity: 0 = all tasks (core), 1 = task 1, 2 = task 2, etc.
    task_affinity = jnp.zeros(max_n)  # All start as shared (0)
    
    # Initialize weights
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.3
    
    # Strong input->core connections (shared)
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
    
    # Initial centrality - core nodes start with higher centrality
    centrality = jnp.zeros(max_n)
    centrality = jnp.where(is_core, 5.0, centrality)  # Core starts with high centrality
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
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
        is_core=is_core,
        task_affinity=task_affinity,
        last_activation=jnp.zeros(max_n, dtype=jnp.int32),
        cumulative_utility=jnp.zeros(max_n),
        persistent_error=jnp.zeros(max_n),
        timestep=jnp.array(0, dtype=jnp.int32),
        genesis_count=jnp.array(0, dtype=jnp.int32),
        current_task=jnp.array(0, dtype=jnp.int32),
    )


@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    Compute learning rates with core-periphery distinction.
    
    - Core nodes (high centrality): LOW learning rate (protected)
    - Peripheral nodes (low centrality): HIGH learning rate (plastic)
    """
    # Normalize centrality to [0, 1]
    max_cent = jnp.maximum(state.centrality.max(), 1.0)
    norm_centrality = state.centrality / max_cent
    
    # Determine core vs periphery based on centrality threshold
    is_high_centrality = norm_centrality > config.core_threshold
    
    # Core: protected (low LR)
    core_lr = config.base_learning_rate / (1.0 + state.centrality * config.core_protection)
    
    # Periphery: plastic (high LR)
    periphery_lr = config.base_learning_rate * config.periphery_plasticity
    
    # Interpolate based on centrality
    lr = jnp.where(is_high_centrality, core_lr, periphery_lr)
    
    # Zero for input/homeostatic
    lr = jnp.where(state.is_input, 0.0, lr)
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    lr = lr * state.active
    
    return lr


@partial(jit, static_argnums=(1,))
def genesis_peripheral(state: NetworkState, config: Config, key: jnp.ndarray, task_id: int) -> NetworkState:
    """
    Spawn new PERIPHERAL nodes for the current task.
    
    Unlike core nodes, peripheral nodes:
    - Have low initial centrality
    - Are marked with the specific task ID
    - Connect preferentially to the current task's outputs
    """
    # Check if genesis should trigger
    max_error = jnp.max(state.persistent_error)
    spawn_condition = max_error > config.error_threshold
    
    # Find first inactive node
    first_inactive = jnp.argmax(~state.active)
    can_spawn = first_inactive < config.max_nodes - 1
    
    should_spawn = spawn_condition & can_spawn
    do_spawn = should_spawn & (random.uniform(key) < config.genesis_prob)
    
    # Create new peripheral node
    keys = random.split(key, 4)
    
    new_active = state.active.at[first_inactive].set(do_spawn | state.active[first_inactive])
    
    # ADAPTIVE GENESIS:
    # Early in training -> Dense connections (search for general features)
    # Late in training  -> Sparse connections (specialized patches)
    # Decay connectivity based on total steps
    base_connectivity = 0.3  # Start sparser
    decay_rate = 0.002       # Decay faster
    current_connectivity = base_connectivity * jnp.exp(-decay_rate * state.timestep)
    current_connectivity = jnp.maximum(current_connectivity, 0.05) # Allow very sparse
    
    # Connect to inputs (weak, general)
    # Sparsity mask based on time
    input_sparsity = random.uniform(keys[2], (config.max_nodes,)) < current_connectivity
    input_weights = random.normal(keys[0], (config.max_nodes,)) * config.init_weight_scale * 0.3
    input_weights = jnp.where(state.is_input & input_sparsity, input_weights, 0.0)
    
    # Connect to outputs (stronger, task-specific)
    # Also becomes sparse over time
    output_sparsity = random.uniform(keys[3], (config.max_nodes,)) < current_connectivity
    output_weights = random.normal(keys[1], (config.max_nodes,)) * config.init_weight_scale * 0.5
    output_weights = jnp.where(state.is_output & output_sparsity, output_weights, 0.0)
    
    # Update weights for new node
    new_W_td = state.W_td.at[first_inactive, :].set(
        jnp.where(do_spawn, output_weights, state.W_td[first_inactive, :])
    )
    new_W_td = new_W_td.at[:, first_inactive].set(
        jnp.where(do_spawn, input_weights, new_W_td[:, first_inactive])
    )
    
    # New node is PERIPHERAL (not core), with low centrality
    new_is_core = state.is_core.at[first_inactive].set(
        jnp.where(do_spawn, False, state.is_core[first_inactive])
    )
    new_centrality = state.centrality.at[first_inactive].set(
        jnp.where(do_spawn, 0.1, state.centrality[first_inactive])  # Start with very low centrality
    )
    
    # Mark task affinity
    new_task_affinity = state.task_affinity.at[first_inactive].set(
        jnp.where(do_spawn, jnp.array(task_id, dtype=jnp.float32), state.task_affinity[first_inactive])
    )
    
    new_genesis_count = state.genesis_count + jnp.int32(do_spawn)
    
    return state._replace(
        active=new_active,
        W_td=new_W_td,
        is_core=new_is_core,
        centrality=new_centrality,
        task_affinity=new_task_affinity,
        genesis_count=new_genesis_count,
    )


@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    """Settle to equilibrium."""
    n_sym = config.n_symbols
    
    def settling_step(state, _):
        predictions = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
        bottom_up = jax.nn.sigmoid(jnp.dot(state.values, state.W_bu))
        
        reality = bottom_up
        target_padded = jnp.zeros(config.max_nodes)
        target_padded = target_padded.at[n_sym:2*n_sym].set(target)
        reality = jnp.where(state.is_output, target_padded, reality)
        
        errors = (reality - predictions) * state.active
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
    """
    Update centrality based on usage patterns.
    
    Nodes that are used frequently and successfully → higher centrality → become core
    Nodes that are rarely used or have high error → lower centrality → stay peripheral
    """
    # Activity-based centrality increase
    activity_contribution = state.values * (1.0 - jnp.abs(state.errors))
    
    # Connectivity-based centrality
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    connectivity = jnp.sum(jnp.abs(state.W_td) > 0.02, axis=0) + jnp.sum(jnp.abs(state.W_td) > 0.02, axis=1)
    
    # Update centrality with EMA
    new_centrality = 0.99 * state.centrality + 0.01 * (activity_contribution + connectivity * 0.1)
    
    # Core nodes don't lose centrality easily
    new_centrality = jnp.where(state.is_core, jnp.maximum(new_centrality, state.centrality * 0.99), new_centrality)
    
    # Peripheral nodes that become very central → graduate to core
    # Raise threshold to prevent "Core Inflation" (everything becoming core)
    new_is_core = state.is_core | (new_centrality > 25.0)  
    
    # Preserve homeostatic infinite centrality
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(centrality=new_centrality, is_core=new_is_core)


@partial(jit, static_argnums=(5,))
def step(
    state: NetworkState,
    current_input: jnp.ndarray,
    target: jnp.ndarray,
    homeostatic_state: jnp.ndarray,
    task_id: int,
    config: Config,
    key: jnp.ndarray
) -> NetworkState:
    """One step of QSPN v8."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    # Update task context
    state = state._replace(current_task=jnp.array(task_id, dtype=jnp.int32))
    
    # Save previous values
    new_prev_values = state.values
    
    # Clamp inputs
    new_values = state.values.at[:n_sym].set(current_input)
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    # Settle
    state = settle(state, target, config)
    
    # Compute learning rates (core vs periphery)
    lr = compute_learning_rates(state, config)
    
    # Preferential learning for task-specific nodes
    task_match = (state.task_affinity == 0) | (state.task_affinity == task_id)
    lr = lr * jnp.where(task_match, 1.0, 0.3)  # Non-matching tasks learn slower
    
    # Weight updates
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * config.temporal_lr
    
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
    
    # Mask
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    new_W_temporal = jnp.where(active_mask, new_W_temporal, 0.0)
    new_W_td = new_W_td * (~jnp.eye(config.max_nodes, dtype=bool))
    new_W_bu = new_W_bu * (~jnp.eye(config.max_nodes, dtype=bool))
    
    state = state._replace(W_td=new_W_td, W_bu=new_W_bu, W_temporal=new_W_temporal)
    
    # Update centrality (determines who becomes core)
    state = update_centrality(state, config)
    
    # Update tracking
    new_persistent = config.persistence_decay * state.persistent_error + (1 - config.persistence_decay) * (state.errors ** 2)
    state = state._replace(
        persistent_error=new_persistent,
        timestep=state.timestep + 1
    )
    
    # Genesis of peripheral nodes if needed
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

def run_core_periphery_experiment():
    """Test the shared core + modular periphery architecture."""
    
    print("=" * 70)
    print("QSPN v8: SHARED CORE + MODULAR PERIPHERY")
    print("=" * 70)
    print("\nThe vision: Core nodes (shared) enable generalization")
    print("            Peripheral nodes (spawned) enable specialization")
    
    config = Config(
        max_nodes=128,  # More capacity
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.12,
        core_protection=50.0,       # Extreme protection
        periphery_plasticity=2.0,
        core_threshold=0.6,         # High threshold (harder to become core)
        error_threshold=0.06,
        genesis_prob=0.3,
    )
    
    pattern_a = jnp.array([0, 1, 2, 3])  # Task 1
    pattern_b = jnp.array([4, 5, 6, 7])  # Task 2
    n_symbols = config.n_symbols
    
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    def test_accuracy(state, pattern, task_id):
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
    
    initial_core = int(jnp.sum(state.is_core))
    print(f"\nInitial: {int(jnp.sum(state.active))} nodes, {initial_core} core")
    
    # Phase 1: Task A
    print("\n" + "-" * 50)
    print("Phase 1: Learning Task A [0,1,2,3]")
    print("-" * 50)
    
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_a)
        next_pos = (pos + 1) % len(pattern_a)
        current = jax.nn.one_hot(pattern_a[pos], n_symbols)
        target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
        homeostatic = jnp.array([0.5, 0.5])
        
        state = step(state, current, target, homeostatic, 1, config, step_key)  # Task 1
    
    acc_a_p1 = test_accuracy(state, pattern_a, 1)
    n_core_p1 = int(jnp.sum(state.is_core))
    n_task1 = int(jnp.sum(state.task_affinity == 1))
    
    print(f"  Accuracy A: {acc_a_p1:.0%}")
    print(f"  Nodes: {int(jnp.sum(state.active))} total, {n_core_p1} core, {n_task1} task-1 specific")
    
    # Phase 2: Task B
    print("\n" + "-" * 50)
    print("Phase 2: Learning Task B [4,5,6,7]")
    print("-" * 50)
    
    for i in range(300):
        key, step_key = random.split(key)
        pos = i % len(pattern_b)
        next_pos = (pos + 1) % len(pattern_b)
        current = jax.nn.one_hot(pattern_b[pos], n_symbols)
        target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
        homeostatic = jnp.array([0.5, 0.5])
        
        state = step(state, current, target, homeostatic, 2, config, step_key)  # Task 2
    
    acc_a_p2 = test_accuracy(state, pattern_a, 1)
    acc_b_p2 = test_accuracy(state, pattern_b, 2)
    n_core_p2 = int(jnp.sum(state.is_core))
    n_task1_p2 = int(jnp.sum(state.task_affinity == 1))
    n_task2_p2 = int(jnp.sum(state.task_affinity == 2))
    n_shared = int(jnp.sum(state.task_affinity == 0))
    
    print(f"  Accuracy A: {acc_a_p2:.0%} (was {acc_a_p1:.0%})")
    print(f"  Accuracy B: {acc_b_p2:.0%}")
    print(f"  Nodes: {int(jnp.sum(state.active))} total")
    print(f"    Core (shared):       {n_core_p2}")
    print(f"    Peripheral task 1:   {n_task1_p2}")
    print(f"    Peripheral task 2:   {n_task2_p2}")
    print(f"    Shared (task 0):     {n_shared}")
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    forgetting = acc_a_p1 - acc_a_p2
    avg_acc = (acc_a_p2 + acc_b_p2) / 2
    
    print(f"\n  Forgetting: {forgetting:.0%}")
    print(f"  Average accuracy: {avg_acc:.0%}")
    
    if forgetting < 0.25:
        print("\n  SUCCESS: Core-periphery structure helps preserve Task A!")
    else:
        print("\n  Core-periphery needs more tuning.")
    
    # Show centrality distribution
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_centrality = state.centrality[internal_mask]
    
    print(f"\n  Centrality distribution of internal nodes:")
    print(f"    Min: {float(jnp.min(internal_centrality)):.2f}")
    print(f"    Median: {float(jnp.median(internal_centrality)):.2f}")
    print(f"    Max: {float(jnp.max(internal_centrality)):.2f}")
    
    return state


if __name__ == "__main__":
    state = run_core_periphery_experiment()
