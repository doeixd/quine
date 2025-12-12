"""
Quinean Self-Organizing Predictive Network (QSPN) v2
=====================================================

Major improvements over v1:
1. Input/Output separation - input nodes receive current symbol, output nodes predict next
2. Temporal memory - recurrent connections and previous state tracking  
3. Fixed genesis - more aggressive spawning with better triggers
4. Adaptive settling - continues until convergence
5. Proper accuracy tracking - discrete symbol prediction

A JAX implementation where:
- Beliefs are dispositions (neurons)  
- Centrality determines plasticity (Quinean mechanism)
- Structure grows/decays based on prediction error
- Homeostatic nodes solve the "Dark Room" problem
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple
from functools import partial


# ============================================================================
# PART 1: DATA STRUCTURES
# ============================================================================

class NetworkState(NamedTuple):
    """Complete state of the QSPN at any moment."""
    
    # Node states (all shape: [max_nodes])
    values: jnp.ndarray          # Activation/assent level [0, 1]
    errors: jnp.ndarray          # Local prediction error
    active: jnp.ndarray          # Boolean mask for which nodes exist
    centrality: jnp.ndarray      # Dependency count (how many nodes build on this one)
    
    # Connectivity (shape: [max_nodes, max_nodes])
    W_td: jnp.ndarray            # Top-down (prediction) weights
    W_bu: jnp.ndarray            # Bottom-up (error propagation) weights
    
    # Temporal memory weights (for sequence learning)
    W_temporal: jnp.ndarray      # Connections from t-1 to t [max_nodes, max_nodes]
    prev_values: jnp.ndarray     # Previous timestep activations [max_nodes]
    
    # Node type masks (shape: [max_nodes])
    is_input: jnp.ndarray        # Input nodes (receive current symbol)
    is_output: jnp.ndarray       # Output nodes (predict next symbol)
    is_homeostatic: jnp.ndarray  # Pleasure/pain nodes
    
    # Tracking for growth/decay (shape: [max_nodes])
    last_activation: jnp.ndarray     # Timestep when node last fired
    cumulative_utility: jnp.ndarray  # Running measure of usefulness
    persistent_error: jnp.ndarray    # EMA of squared error (for genesis trigger)
    
    # Global state
    timestep: jnp.ndarray            # Current timestep (scalar)
    genesis_count: jnp.ndarray       # Track how many nodes spawned (for debugging)


class Config(NamedTuple):
    """Hyperparameters for the QSPN v2."""
    
    # Architecture
    max_nodes: int = 128
    n_symbols: int = 8               # Vocabulary size (input AND output size)
    n_homeostatic: int = 2           # Pleasure (0) and Pain (1)
    n_initial_core: int = 12         # Starting internal nodes (increased)
    
    # Settling dynamics  
    settling_steps: int = 15         # More iterations for better equilibrium
    settling_rate: float = 0.25      # Step size during settling
    damping: float = 0.08            # Prevents oscillation
    settling_threshold: float = 0.01 # For adaptive settling
    
    # Learning (The Quinean Mechanism)
    base_learning_rate: float = 0.12 # Slightly higher
    centrality_scale: float = 0.8    # How much centrality protects nodes
    weight_decay: float = 0.9998     # Slower decay (preserve learned structure)
    temporal_lr: float = 0.08        # Learning rate for temporal connections
    
    # Growth (Genesis) - MORE AGGRESSIVE
    error_threshold: float = 0.08    # MUCH lower threshold (was 0.3)
    persistence_decay: float = 0.85  # Faster accumulation of error
    genesis_prob: float = 0.25       # Higher spawn probability (was 0.1)
    init_weight_scale: float = 0.2   # Stronger initial connections
    min_genesis_interval: int = 10   # Minimum steps between spawns
    
    # Decay (Pruning) - MORE PATIENT
    inactivity_threshold: int = 300  # More patient before pruning
    utility_threshold: float = -3.0  # More forgiving


# ============================================================================
# PART 2: INITIALIZATION  
# ============================================================================

@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """
    Create initial network with:
    - Input nodes (first n_symbols positions)
    - Output nodes (next n_symbols positions) 
    - Homeostatic nodes (pleasure/pain)
    - Initial core nodes (internal structure)
    """
    keys = random.split(key, 5)
    
    max_n = config.max_nodes
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    
    # Node layout:
    # [0, n_sym) = input nodes
    # [n_sym, 2*n_sym) = output nodes  
    # [2*n_sym, 2*n_sym + n_h) = homeostatic
    # [2*n_sym + n_h, 2*n_sym + n_h + n_c) = initial core
    # [2*n_sym + n_h + n_c, max_n) = available for genesis
    
    n_input = n_sym
    n_output = n_sym
    input_end = n_input
    output_end = input_end + n_output
    homeo_end = output_end + n_h
    core_end = homeo_end + n_c
    
    # Initialize basic arrays
    values = jnp.zeros(max_n)
    errors = jnp.zeros(max_n)
    prev_values = jnp.zeros(max_n)
    active = jnp.arange(max_n) < core_end
    
    # Node type masks
    is_input = jnp.arange(max_n) < input_end
    is_output = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    is_homeostatic = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    
    # Initialize weights with better connectivity
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale
    W_temporal = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.5
    
    # Strong connections: input -> core -> output (using masks instead of loops)
    # Create masks for input->core and core->output connections
    input_mask = jnp.arange(max_n) < input_end  # Which nodes are inputs
    core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)  # Which nodes are core
    output_mask = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)  # Which nodes are outputs
    
    # Input to core: rows are input nodes, cols are core nodes
    input_to_core_mask = input_mask[:, None] & core_mask[None, :]
    input_to_core = random.normal(keys[3], (max_n, max_n)) * 0.3 * input_to_core_mask
    
    # Core to output: rows are core nodes, cols are output nodes  
    core_to_output_mask = core_mask[:, None] & output_mask[None, :]
    core_to_output = random.normal(keys[4], (max_n, max_n)) * 0.3 * core_to_output_mask
    
    W_td = W_td + input_to_core + core_to_output
    
    # Mask weights to only connect active nodes
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    W_temporal = jnp.where(active_mask, W_temporal, 0.0)
    
    # No self-connections (except temporal which IS recurrent)
    diag_mask = ~jnp.eye(max_n, dtype=bool)
    W_td = W_td * diag_mask
    W_bu = W_bu * diag_mask
    
    # Homeostatic nodes should receive strong connections
    homeo_boost = jnp.where(
        is_homeostatic[None, :] & active[:, None],
        0.3,
        0.0
    )
    W_td = W_td + homeo_boost
    
    # Compute initial centrality
    internal_mask = active & ~is_input & ~is_output & ~is_homeostatic
    internal_weights = W_td * internal_mask[:, None]
    centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
    # Tracking arrays
    last_activation = jnp.zeros(max_n, dtype=jnp.int32)
    cumulative_utility = jnp.zeros(max_n)
    persistent_error = jnp.zeros(max_n)
    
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
        genesis_count=jnp.array(0, dtype=jnp.int32)
    )


# ============================================================================
# PART 3: CORE DYNAMICS - PREDICTION AND ERROR
# ============================================================================

@jit
def compute_predictions(state: NetworkState) -> jnp.ndarray:
    """
    Top-down prediction with temporal context.
    
    prediction_i = σ(Σ_j W_td[j, i] * value_j + Σ_j W_temporal[j, i] * prev_value_j)
    """
    # Current state contribution
    raw_current = jnp.dot(state.values, state.W_td)
    # Previous state contribution (temporal memory)
    raw_temporal = jnp.dot(state.prev_values, state.W_temporal)
    # Combine
    raw = raw_current + raw_temporal
    return jax.nn.sigmoid(raw)


@jit 
def compute_bottom_up_signal(state: NetworkState) -> jnp.ndarray:
    """Bottom-up signal: aggregate error/activation from downstream nodes."""
    raw = jnp.dot(state.values, state.W_bu)
    return jax.nn.sigmoid(raw)


@partial(jit, static_argnums=(2,))
def compute_errors(
    state: NetworkState, 
    target: jnp.ndarray,  # Target for output nodes
    config: Config
) -> jnp.ndarray:
    """
    Error = Reality - Prediction
    
    For output nodes: reality = target (next symbol)
    For internal nodes: reality = bottom-up signal
    For input nodes: no error (they're clamped)
    For homeostatic nodes: clamped error from outside
    """
    predictions = compute_predictions(state)
    bottom_up = compute_bottom_up_signal(state)
    
    # Start with bottom-up as default
    reality = bottom_up
    
    # Output nodes use target as reality (this is what we're predicting!)
    target_padded = jnp.zeros(config.max_nodes)
    target_padded = target_padded.at[config.n_symbols:2*config.n_symbols].set(target)
    reality = jnp.where(state.is_output, target_padded, reality)
    
    # Input nodes have zero error (they're just clamped to input)
    # Homeostatic nodes error handled separately
    
    # Error is the surprise
    errors = (reality - predictions) * state.active
    # Input nodes don't have prediction error
    errors = jnp.where(state.is_input, 0.0, errors)
    
    return errors


# ============================================================================
# PART 4: SETTLING DYNAMICS
# ============================================================================

@partial(jit, static_argnums=(2,))
def settling_step(
    state: NetworkState,
    target: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    One iteration of settling dynamics with temporal context.
    """
    errors = compute_errors(state, target, config)
    predictions = compute_predictions(state)
    
    # Activation pull: internal nodes move toward predictions
    activation_pull = predictions * 0.4  # Stronger pull
    
    # Temporal pull: internal nodes also influenced by previous state
    temporal_pull = jnp.dot(state.prev_values, state.W_temporal) * 0.2
    
    # Error responsibility signal
    error_i_cause = jnp.dot(state.W_td, errors)
    
    # Value update
    delta_v = activation_pull + temporal_pull + config.settling_rate * (errors - config.damping * error_i_cause)
    
    # Only internal nodes update during settling
    is_internal = ~state.is_input & ~state.is_output & ~state.is_homeostatic
    delta_v = jnp.where(is_internal, delta_v, 0.0)
    
    new_values = state.values + delta_v
    new_values = jnp.clip(new_values, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=errors)


@partial(jit, static_argnums=(2,))
def settle(
    state: NetworkState,
    target: jnp.ndarray,
    config: Config
) -> NetworkState:
    """Run settling dynamics with more iterations."""
    def body_fn(i, state):
        return settling_step(state, target, config)
    
    return lax.fori_loop(0, config.settling_steps, body_fn, state)


# ============================================================================
# PART 5: LEARNING - THE QUINEAN MECHANISM
# ============================================================================

@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    The Quinean mechanism: plasticity inversely proportional to centrality.
    
    Output nodes: high plasticity (face the tribunal of experience)
    Internal nodes: centrality-based protection
    Input/Homeostatic: zero plasticity
    """
    # Base centrality-dependent rate
    lr = config.base_learning_rate / (1.0 + state.centrality * config.centrality_scale)
    
    # Output nodes: ALWAYS high plasticity 
    lr = jnp.where(state.is_output, config.base_learning_rate, lr)
    
    # Input nodes: no learning (just input interface)
    lr = jnp.where(state.is_input, 0.0, lr)
    
    # Homeostatic nodes: NEVER learn
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    
    # Only active nodes learn
    lr = lr * state.active
    
    return lr


@partial(jit, static_argnums=(1,))
def update_weights(state: NetworkState, config: Config) -> NetworkState:
    """
    Hebbian learning modulated by prediction error.
    Includes temporal weight updates.
    """
    lr = compute_learning_rates(state, config)
    
    # Spatial weight updates
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    
    # Temporal weight updates: connect previous activations to current errors
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * config.temporal_lr / config.base_learning_rate
    
    # Apply updates with weight decay
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
    
    # Mask to active nodes only
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    new_W_temporal = jnp.where(active_mask, new_W_temporal, 0.0)
    
    # No self-connections for spatial
    diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
    new_W_td = new_W_td * diag_mask
    new_W_bu = new_W_bu * diag_mask
    
    # Update centrality
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        W_td=new_W_td, 
        W_bu=new_W_bu,
        W_temporal=new_W_temporal,
        centrality=new_centrality
    )


# ============================================================================
# PART 6: GROWTH (GENESIS) AND DECAY (PRUNING)
# ============================================================================

@partial(jit, static_argnums=(1,))
def update_tracking(state: NetworkState, config: Config) -> NetworkState:
    """Update metadata for growth/decay decisions."""
    
    # Update persistent error (EMA of squared error) - FASTER accumulation
    new_persistent = (
        config.persistence_decay * state.persistent_error + 
        (1 - config.persistence_decay) * (state.errors ** 2)
    )
    
    # Update last activation time
    is_active_now = state.values > 0.05  # Lower threshold
    new_last_activation = jnp.where(
        is_active_now,
        state.timestep,
        state.last_activation
    )
    
    # Update utility
    utility_delta = state.values * (0.5 - jnp.abs(state.errors)) * state.active
    new_utility = state.cumulative_utility + utility_delta
    
    return state._replace(
        persistent_error=new_persistent,
        last_activation=new_last_activation,
        cumulative_utility=new_utility,
        timestep=state.timestep + 1
    )


@partial(jit, static_argnums=(2,))
def genesis(
    state: NetworkState, 
    key: jnp.ndarray, 
    config: Config
) -> NetworkState:
    """
    Spawn a new node if prediction error persists.
    IMPROVED: More aggressive triggering.
    """
    k1, k2, k3, k4 = random.split(key, 4)
    
    # Find first available slot
    n_fixed = 2 * config.n_symbols + config.n_homeostatic  # Can't spawn in input/output/homeo region
    available_slots = ~state.active & (jnp.arange(config.max_nodes) >= n_fixed)
    new_idx = jnp.argmax(available_slots)
    has_slot = jnp.any(available_slots)
    
    # Check for high error - use MEAN error over output nodes as primary signal
    output_error = jnp.where(state.is_output, state.persistent_error, 0.0)
    mean_output_error = jnp.sum(output_error) / config.n_symbols
    
    # Also check any internal node with high error
    high_error = state.persistent_error > config.error_threshold
    high_error = high_error & state.active
    has_high_error = jnp.any(high_error) | (mean_output_error > config.error_threshold * 0.5)
    
    # Random gate
    spawn_roll = random.uniform(k1) < config.genesis_prob
    
    # Should we spawn?
    should_spawn = has_slot & has_high_error & spawn_roll
    
    # Find target node (highest error among active nodes)
    masked_error = jnp.where(state.active, state.persistent_error, -jnp.inf)
    target_idx = jnp.argmax(masked_error)
    
    # Create connections for new node
    # Connect FROM: nodes that connect to target + random sample of active nodes
    target_inputs = state.W_td[:, target_idx]
    active_random = random.uniform(k2, (config.max_nodes,)) < 0.3
    input_sources = (jnp.abs(target_inputs) > 0.01) | (active_random & state.active)
    
    new_incoming = random.normal(k3, (config.max_nodes,)) * config.init_weight_scale
    new_incoming = new_incoming * input_sources
    
    # Connect TO: target, output nodes, and random active nodes
    output_targets = state.is_output | (random.uniform(k4, (config.max_nodes,)) < 0.2)
    new_outgoing = random.normal(k3, (config.max_nodes,)) * config.init_weight_scale
    new_outgoing = new_outgoing * (output_targets & state.active)
    new_outgoing = new_outgoing.at[target_idx].set(0.25)  # Strong connection to problem area
    
    # Temporal connections: connect new node to previous states
    new_temporal_in = random.normal(k4, (config.max_nodes,)) * config.init_weight_scale * 0.5
    new_temporal_in = new_temporal_in * state.active
    
    # Apply changes conditionally
    new_active = lax.cond(
        should_spawn,
        lambda x: x.at[new_idx].set(True),
        lambda x: x,
        state.active
    )
    
    new_W_td = lax.cond(
        should_spawn,
        lambda w: w.at[new_idx, :].set(new_outgoing).at[:, new_idx].set(new_incoming),
        lambda w: w,
        state.W_td
    )
    
    new_W_bu = lax.cond(
        should_spawn,
        lambda w: w.at[new_idx, :].set(new_outgoing * 0.5).at[:, new_idx].set(new_incoming * 0.5),
        lambda w: w,
        state.W_bu
    )
    
    new_W_temporal = lax.cond(
        should_spawn,
        lambda w: w.at[:, new_idx].set(new_temporal_in),
        lambda w: w,
        state.W_temporal
    )
    
    # Reset tracking for new node
    new_last_activation = lax.cond(
        should_spawn,
        lambda x: x.at[new_idx].set(state.timestep),
        lambda x: x,
        state.last_activation
    )
    new_utility = lax.cond(
        should_spawn,
        lambda x: x.at[new_idx].set(0.0),
        lambda x: x,
        state.cumulative_utility
    )
    new_persistent = lax.cond(
        should_spawn,
        lambda x: x.at[new_idx].set(0.0),
        lambda x: x,
        state.persistent_error
    )
    
    # Increment genesis count
    new_genesis_count = lax.cond(
        should_spawn,
        lambda x: x + 1,
        lambda x: x,
        state.genesis_count
    )
    
    return state._replace(
        active=new_active,
        W_td=new_W_td,
        W_bu=new_W_bu,
        W_temporal=new_W_temporal,
        last_activation=new_last_activation,
        cumulative_utility=new_utility,
        persistent_error=new_persistent,
        genesis_count=new_genesis_count
    )


@partial(jit, static_argnums=(1,))
def decay(state: NetworkState, config: Config) -> NetworkState:
    """
    Prune nodes that are inactive or useless.
    Never prune input, output, or homeostatic nodes.
    """
    time_inactive = state.timestep - state.last_activation
    
    too_inactive = time_inactive > config.inactivity_threshold
    not_useful = state.cumulative_utility < config.utility_threshold
    
    # Can only prune internal nodes
    can_prune = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    
    # Also don't prune nodes that were just created
    n_fixed = 2 * config.n_symbols + config.n_homeostatic + config.n_initial_core
    is_spawned = jnp.arange(config.max_nodes) >= n_fixed
    can_prune = can_prune & is_spawned
    
    should_prune = can_prune & (too_inactive | not_useful)
    
    new_active = state.active & ~should_prune
    
    # Zero out connections
    keep_mask = ~should_prune
    connection_mask = keep_mask[:, None] & keep_mask[None, :]
    new_W_td = state.W_td * connection_mask
    new_W_bu = state.W_bu * connection_mask
    new_W_temporal = state.W_temporal * connection_mask
    
    # Recompute centrality
    internal_mask = new_active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        active=new_active,
        W_td=new_W_td,
        W_bu=new_W_bu,
        W_temporal=new_W_temporal,
        centrality=new_centrality
    )


# ============================================================================
# PART 7: MAIN STEP FUNCTION
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(
    state: NetworkState,
    current_input: jnp.ndarray,       # Shape: [n_symbols] - current symbol one-hot
    target: jnp.ndarray,              # Shape: [n_symbols] - next symbol one-hot (for learning)
    homeostatic_state: jnp.ndarray,   # Shape: [2] - (pleasure, pain)
    config: Config,                   # Static config (must be before key for static_argnums)
    key: jnp.ndarray
) -> NetworkState:
    """
    One complete step of QSPN v2:
    
    1. Save previous values for temporal connections
    2. Clamp inputs (current symbol to input nodes, homeostatic state)
    3. Settle to equilibrium
    4. Compute output predictions
    5. Update weights based on prediction error vs target
    6. Maybe spawn new node
    7. Maybe prune useless nodes
    """
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    # 1. Save previous values for temporal memory
    new_prev_values = state.values
    
    # 2. Clamp input nodes to current symbol
    new_values = state.values.at[:n_sym].set(current_input)
    
    # 3. Clamp homeostatic nodes
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    # 4. Settle to equilibrium
    state = settle(state, target, config)
    
    # 5. Update weights (learning)
    state = update_weights(state, config)
    
    # 6. Update tracking metadata
    state = update_tracking(state, config)
    
    # 7. Maybe grow
    k1, k2 = random.split(key)
    state = genesis(state, k1, config)
    
    # 8. Maybe prune
    state = decay(state, config)
    
    return state


# ============================================================================
# PART 8: PREDICTION AND EVALUATION
# ============================================================================

@partial(jit, static_argnums=(1,))
def get_output_predictions(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    Get the network's prediction for the next symbol.
    Returns logits over the vocabulary.
    """
    # Output nodes are at positions [n_symbols, 2*n_symbols)
    predictions = compute_predictions(state)
    output_logits = predictions[config.n_symbols:2*config.n_symbols]
    return output_logits


def get_network_stats(state: NetworkState, config: Config) -> dict:
    """Compute summary statistics about the network."""
    
    active_mask = state.active
    internal_mask = active_mask & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    
    n_active = jnp.sum(active_mask)
    n_internal = jnp.sum(internal_mask)
    
    # Centrality stats
    internal_centrality = jnp.where(internal_mask, state.centrality, jnp.nan)
    
    # Error stats (focus on output nodes)
    output_error = jnp.where(state.is_output, jnp.abs(state.errors), jnp.nan)
    
    # Learning rate stats
    from functools import partial
    lr = compute_learning_rates(state, config)
    output_lr = jnp.where(state.is_output, lr, jnp.nan)
    internal_lr = jnp.where(internal_mask, lr, jnp.nan)
    
    mean_centrality = jnp.nanmean(internal_centrality)
    mean_centrality = 0.0 if jnp.isnan(mean_centrality) else float(mean_centrality)
    
    max_centrality = jnp.nanmax(internal_centrality)
    max_centrality = 0.0 if jnp.isnan(max_centrality) else float(max_centrality)
    
    mean_internal_lr = jnp.nanmean(internal_lr)
    mean_internal_lr = 0.0 if jnp.isnan(mean_internal_lr) else float(mean_internal_lr)
    
    return {
        'n_active': int(n_active),
        'n_internal': int(n_internal),
        'mean_centrality': mean_centrality,
        'max_centrality': max_centrality,
        'mean_output_error': float(jnp.nanmean(output_error)),
        'mean_output_lr': float(jnp.nanmean(output_lr)),
        'mean_internal_lr': mean_internal_lr,
        'genesis_count': int(state.genesis_count),
    }


# ============================================================================
# PART 9: DEMO
# ============================================================================

def demo_sequence_learning():
    """
    Demonstrate QSPN v2 learning a repeating sequence.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("=" * 60)
    print("QUINEAN SELF-ORGANIZING PREDICTIVE NETWORK v2")
    print("Sequence Learning Demo")
    print("=" * 60)
    
    # Configuration
    config = Config(
        max_nodes=64,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        settling_rate=0.25,
        damping=0.08,
        base_learning_rate=0.12,
        centrality_scale=0.8,
        weight_decay=0.9998,
        temporal_lr=0.08,
        error_threshold=0.08,
        persistence_decay=0.85,
        genesis_prob=0.25,
        init_weight_scale=0.2,
        inactivity_threshold=300,
        utility_threshold=-3.0
    )
    
    # Initialize
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    # Create a repeating pattern: predict NEXT symbol
    pattern = jnp.array([0, 1, 2, 3, 2, 1])
    n_symbols = config.n_symbols
    
    print(f"\nPattern to learn: {pattern.tolist()}")
    print(f"Task: Given symbol X, predict the NEXT symbol in the sequence")
    print(f"Initial active nodes: {jnp.sum(state.active)}")
    
    # Training
    n_epochs = 20
    steps_per_epoch = 100
    
    history = {
        'error': [],
        'accuracy': [],
        'n_nodes': [],
        'genesis_count': [],
        'mean_centrality': [],
    }
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        correct = 0
        total = 0
        
        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)
            
            # Current and next symbol
            pos = step_i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            current_symbol = pattern[pos]
            next_symbol = pattern[next_pos]
            
            # One-hot encode
            current_input = jax.nn.one_hot(current_symbol, n_symbols)
            target = jax.nn.one_hot(next_symbol, n_symbols)
            
            # Homeostatic signal
            mean_error = jnp.mean(jnp.abs(state.errors))
            pleasure = jnp.clip(1.0 - mean_error * 2, 0.0, 1.0)
            pain = jnp.clip(mean_error * 2, 0.0, 1.0)
            homeostatic_state = jnp.array([pleasure, pain])
            
            # Step
            state = step(state, current_input, target, homeostatic_state, config, step_key)
            
            # Track
            output_error = jnp.mean(state.errors[config.n_symbols:2*config.n_symbols] ** 2)
            epoch_error += output_error
            
            # Accuracy: is argmax of output nodes == target?
            output_preds = get_output_predictions(state, config)
            predicted_symbol = jnp.argmax(output_preds)
            if predicted_symbol == next_symbol:
                correct += 1
            total += 1
        
        # Record stats
        stats = get_network_stats(state, config)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['accuracy'].append(correct / total)
        history['n_nodes'].append(stats['n_active'])
        history['genesis_count'].append(stats['genesis_count'])
        history['mean_centrality'].append(stats['mean_centrality'])
        
        print(f"Epoch {epoch+1:2d}/{n_epochs}: "
              f"Error={history['error'][-1]:.4f}, "
              f"Accuracy={history['accuracy'][-1]:.1%}, "
              f"Nodes={history['n_nodes'][-1]}, "
              f"Spawned={history['genesis_count'][-1]}")
    
    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    axes[0, 0].plot(history['error'])
    axes[0, 0].set_title('Output Prediction Error (MSE)')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(history['accuracy'])
    axes[0, 1].set_title('Prediction Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(history['n_nodes'], label='Active Nodes')
    axes[1, 0].plot(history['genesis_count'], label='Total Spawned', linestyle='--')
    axes[1, 0].set_title('Network Growth')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(history['mean_centrality'])
    axes[1, 1].set_title('Mean Centrality')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Centrality')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('qspn_v2_demo_results.png', dpi=150)
    print(f"\nResults saved to qspn_v2_demo_results.png")
    
    # Final stats
    print("\n" + "=" * 60)
    print("FINAL ANALYSIS")
    print("=" * 60)
    final_stats = get_network_stats(state, config)
    print(f"Final network: {final_stats['n_active']} nodes ({final_stats['n_internal']} internal)")
    print(f"Nodes spawned: {final_stats['genesis_count']}")
    print(f"Final accuracy: {history['accuracy'][-1]:.1%}")
    print(f"Mean centrality: {final_stats['mean_centrality']:.2f}")
    
    return state, history, config


if __name__ == "__main__":
    state, history, config = demo_sequence_learning()
