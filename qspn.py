"""
Quinean Self-Organizing Predictive Network (QSPN)
==================================================

A JAX implementation of a self-modifying predictive network where:
- Beliefs are dispositions (neurons)  
- Centrality determines plasticity (Quinean mechanism)
- Structure grows/decays based on prediction error
- Homeostatic nodes solve the "Dark Room" problem

Key Architectural Principles:
1. Nodes are "dispositions to assent" - activated = assenting to a belief
2. Edges are bidirectional: W_td (prediction), W_bu (error propagation)
3. Learning rate inversely proportional to centrality
4. Genesis when error persists; Decay when nodes are useless
5. Homeostatic nodes create drive toward engagement (not just error minimization)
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
    # W_td[i, j] = weight from node i to node j (top-down prediction)
    # W_bu[i, j] = weight from node i to node j (bottom-up error)
    W_td: jnp.ndarray            # Top-down (prediction) weights
    W_bu: jnp.ndarray            # Bottom-up (error propagation) weights
    
    # Node type masks (shape: [max_nodes])
    is_peripheral: jnp.ndarray   # Can receive external input
    is_homeostatic: jnp.ndarray  # Pleasure/pain nodes (infinite centrality, never revised)
    
    # Tracking for growth/decay (shape: [max_nodes])
    last_activation: jnp.ndarray     # Timestep when node last fired
    cumulative_utility: jnp.ndarray  # Running measure of usefulness
    persistent_error: jnp.ndarray    # EMA of squared error (for genesis trigger)
    
    # Global state
    timestep: jnp.ndarray            # Current timestep (scalar)


class Config(NamedTuple):
    """Hyperparameters for the QSPN."""
    
    # Architecture
    max_nodes: int = 128
    n_peripheral: int = 16           # Input/output interface nodes
    n_homeostatic: int = 2           # Pleasure (0) and Pain (1)
    n_initial_core: int = 8          # Starting internal nodes
    
    # Settling dynamics
    settling_steps: int = 10         # Iterations to reach equilibrium
    settling_rate: float = 0.2       # Step size during settling
    damping: float = 0.1             # Prevents oscillation
    
    # Learning (The Quinean Mechanism)
    base_learning_rate: float = 0.1
    centrality_scale: float = 1.0    # How much centrality protects nodes
    weight_decay: float = 0.999      # Slow decay of all weights
    
    # Growth (Genesis)
    error_threshold: float = 0.3     # Persistent error above this triggers spawn
    persistence_decay: float = 0.95  # EMA decay for error tracking
    genesis_prob: float = 0.1        # Probability of spawning when triggered
    init_weight_scale: float = 0.1   # Initial weights for new nodes
    
    # Decay (Pruning)
    inactivity_threshold: int = 100  # Prune if inactive this many steps
    utility_threshold: float = -0.5  # Prune if utility below this


# ============================================================================
# PART 2: INITIALIZATION
# ============================================================================

@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """
    Create initial network with:
    - Peripheral nodes (sensory/motor interface)
    - Homeostatic nodes (pleasure/pain - the "Dark Room" solution)
    - Small random core (initial internal structure)
    """
    keys = random.split(key, 4)
    
    max_n = config.max_nodes
    n_p = config.n_peripheral
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    n_initial = n_p + n_h + n_c
    
    # Node indices:
    # [0, n_p) = peripheral
    # [n_p, n_p + n_h) = homeostatic  
    # [n_p + n_h, n_initial) = initial core
    # [n_initial, max_n) = available for genesis
    
    # Initialize basic arrays
    values = jnp.zeros(max_n)
    errors = jnp.zeros(max_n)
    active = jnp.arange(max_n) < n_initial
    
    # Node type masks
    is_peripheral = jnp.arange(max_n) < n_p
    is_homeostatic = (jnp.arange(max_n) >= n_p) & (jnp.arange(max_n) < n_p + n_h)
    
    # Initialize weights: small random for initial nodes
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale
    
    # Mask weights to only connect active nodes
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    
    # No self-connections
    diag_mask = ~jnp.eye(max_n, dtype=bool)
    W_td = W_td * diag_mask
    W_bu = W_bu * diag_mask
    
    # Homeostatic nodes should receive strong connections from core
    # (so the network "cares" about homeostatic state)
    homeo_boost = jnp.where(
        is_homeostatic[None, :] & active[:, None],
        0.3,
        0.0
    )
    W_td = W_td + homeo_boost
    
    # Compute initial centrality: count how many INTERNAL nodes depend on this node
    # Only count connections FROM internal nodes (peripheral nodes don't contribute to centrality)
    initial_internal_mask = active & ~is_peripheral & ~is_homeostatic
    internal_weights = W_td * initial_internal_mask[:, None]
    centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    # Homeostatic nodes have "infinite" centrality - never revised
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
        is_peripheral=is_peripheral,
        is_homeostatic=is_homeostatic,
        last_activation=last_activation,
        cumulative_utility=cumulative_utility,
        persistent_error=persistent_error,
        timestep=jnp.array(0, dtype=jnp.int32)
    )


# ============================================================================
# PART 3: CORE DYNAMICS - PREDICTION AND ERROR
# ============================================================================

@jit
def compute_predictions(state: NetworkState) -> jnp.ndarray:
    """
    Top-down prediction: what does the network expect each node's state to be?
    
    prediction_i = σ(Σ_j W_td[j, i] * value_j)
    
    "Based on currently active beliefs, what should I believe about node i?"
    """
    # Sum of weighted inputs from all nodes that project to each node
    raw = jnp.dot(state.values, state.W_td)
    return jax.nn.sigmoid(raw)


@jit 
def compute_bottom_up_signal(state: NetworkState) -> jnp.ndarray:
    """
    Bottom-up signal: aggregate error/activation from downstream nodes.
    
    For internal nodes, "reality" is what downstream nodes are reporting.
    """
    raw = jnp.dot(state.values, state.W_bu)
    return jax.nn.sigmoid(raw)


@partial(jit, static_argnums=(2,))
def compute_errors(
    state: NetworkState, 
    external_input: jnp.ndarray,
    config: Config
) -> jnp.ndarray:
    """
    Error = Reality - Prediction (Recalcitrant Experience)
    
    For peripheral nodes: reality = external sensory input
    For internal nodes: reality = bottom-up signal from children
    For homeostatic nodes: reality = clamped health metric
    """
    predictions = compute_predictions(state)
    bottom_up = compute_bottom_up_signal(state)
    
    # Construct "reality" signal based on node type
    # Start with bottom-up as default
    reality = bottom_up
    
    # Peripheral nodes use external input
    external_padded = jnp.zeros(config.max_nodes)
    external_padded = external_padded.at[:config.n_peripheral].set(external_input)
    reality = jnp.where(state.is_peripheral, external_padded, reality)
    
    # Homeostatic nodes: their "reality" is externally clamped
    # (handled separately in the step function)
    
    # Error is the surprise
    errors = (reality - predictions) * state.active
    
    return errors


# ============================================================================
# PART 4: SETTLING DYNAMICS
# ============================================================================

@partial(jit, static_argnums=(2,))
def settling_step(
    state: NetworkState,
    external_input: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    One iteration of settling dynamics.

    Internal nodes activate based on:
    1. Prediction pull: what the network expects them to be
    2. Error correction: reducing prediction errors

    This ensures internal nodes actually activate, not just respond to error.
    """
    errors = compute_errors(state, external_input, config)
    predictions = compute_predictions(state)

    # Activation pull: internal nodes should move toward what network predicts
    # This gives them intrinsic activation, not just error-driven
    activation_pull = predictions * 0.3

    # How much error am I causing in nodes I project to?
    # This is the "responsibility" signal
    error_i_cause = jnp.dot(state.W_td, errors)

    # Value update: pull toward predictions AND reduce errors
    delta_v = activation_pull + config.settling_rate * (errors - config.damping * error_i_cause)

    # Homeostatic and peripheral nodes don't update during settling
    # (they're clamped to external signals)
    delta_v = jnp.where(state.is_homeostatic | state.is_peripheral, 0.0, delta_v)

    new_values = state.values + delta_v
    new_values = jnp.clip(new_values, 0.0, 1.0)

    return state._replace(values=new_values, errors=errors)


@partial(jit, static_argnums=(2,))
def settle(
    state: NetworkState,
    external_input: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    Run settling dynamics until equilibrium.
    
    Uses lax.fori_loop for efficient JIT compilation.
    """
    def body_fn(i, state):
        return settling_step(state, external_input, config)
    
    return lax.fori_loop(0, config.settling_steps, body_fn, state)


# ============================================================================
# PART 5: LEARNING - THE QUINEAN MECHANISM
# ============================================================================

@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    The Quinean mechanism: plasticity inversely proportional to centrality.

    CRITICAL: Peripheral nodes are ALWAYS highly plastic - they face the tribunal
    of experience directly. Only internal nodes get centrality-based protection.

    η_i = base_lr / (1 + centrality_i * scale)  [for internal nodes only]

    Peripheral beliefs: high plasticity (observation sentences, always revisable)
    Core beliefs: low plasticity (protected by structural load)
    Homeostatic beliefs: zero plasticity (absolutely protected axioms)
    """
    # Base centrality-dependent rate for internal nodes
    lr = config.base_learning_rate / (1.0 + state.centrality * config.centrality_scale)

    # Peripheral nodes: ALWAYS high plasticity (ignore their centrality)
    # These are "observation sentences" - they face experience directly
    lr = jnp.where(state.is_peripheral, config.base_learning_rate, lr)

    # Homeostatic nodes: NEVER learn (infinite protection)
    lr = jnp.where(state.is_homeostatic, 0.0, lr)

    # Only active nodes learn
    lr = lr * state.active

    return lr


@partial(jit, static_argnums=(1,))
def update_weights(state: NetworkState, config: Config) -> NetworkState:
    """
    Hebbian learning modulated by prediction error.
    
    ΔW_td[i, j] = η_j * v_i * e_j
    
    "If node i was active and node j was surprised, 
     strengthen the prediction from i to j"
    """
    lr = compute_learning_rates(state, config)
    
    # Weight updates: outer product of values and (errors * learning_rates)
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    
    # Apply updates with weight decay
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    
    # Mask to active nodes only
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    
    # No self-connections
    diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
    new_W_td = new_W_td * diag_mask
    new_W_bu = new_W_bu * diag_mask
    
    # Update centrality based on new connectivity
    # Centrality = number of INTERNAL nodes that depend on this node
    # (Only count connections FROM internal nodes, not from peripheral)
    # This measures centrality within the web of beliefs, not just total connections
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]  # Zero out peripheral sources
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        W_td=new_W_td, 
        W_bu=new_W_bu, 
        centrality=new_centrality
    )


# ============================================================================
# PART 6: GROWTH (GENESIS) AND DECAY (PRUNING)
# ============================================================================

@partial(jit, static_argnums=(1,))
def update_tracking(state: NetworkState, config: Config) -> NetworkState:
    """Update metadata for growth/decay decisions."""
    
    # Update persistent error (EMA of squared error)
    new_persistent = (
        config.persistence_decay * state.persistent_error + 
        (1 - config.persistence_decay) * (state.errors ** 2)
    )
    
    # Update last activation time
    is_active_now = state.values > 0.1
    new_last_activation = jnp.where(
        is_active_now,
        state.timestep,
        state.last_activation
    )
    
    # Update utility: positive if active and reducing error, negative otherwise
    # Utility = activation * (0.5 - |error|)
    # Active with low error = helpful = positive utility
    # Active with high error = harmful = negative utility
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
    
    The new node connects to the high-error region, attempting to 
    explain away the recalcitrant experience.
    """
    k1, k2, k3 = random.split(key, 3)
    
    # Find first available (inactive) slot
    available_slots = ~state.active
    # Use argmax on available_slots to find first True (available)
    # If none available, this returns 0 but we'll check with any()
    new_idx = jnp.argmax(available_slots)
    has_slot = jnp.any(available_slots)
    
    # Check if any node has persistent high error
    high_error = state.persistent_error > config.error_threshold
    high_error = high_error & state.active  # Only active nodes count
    has_high_error = jnp.any(high_error)
    
    # Random gate: don't spawn every time
    spawn_roll = random.uniform(k1) < config.genesis_prob
    
    # Should we spawn?
    should_spawn = has_slot & has_high_error & spawn_roll
    
    # Find the node with highest persistent error (target for new connections)
    masked_error = jnp.where(high_error, state.persistent_error, -jnp.inf)
    target_idx = jnp.argmax(masked_error)
    
    # Create weights for new node
    # Connect FROM nodes that connect to target (share its inputs)
    # Connect TO target and its neighbors (try to help with its predictions)
    
    target_inputs = state.W_td[:, target_idx]  # Who predicts target?
    target_outputs = state.W_td[target_idx, :]  # Who does target predict?
    
    # New node receives from target's input sources
    new_incoming = random.normal(k2, (config.max_nodes,)) * config.init_weight_scale
    new_incoming = new_incoming * (jnp.abs(target_inputs) > 0.01)
    
    # New node projects to target and its outputs  
    new_outgoing = random.normal(k3, (config.max_nodes,)) * config.init_weight_scale
    new_outgoing = new_outgoing * (jnp.abs(target_outputs) > 0.01)
    new_outgoing = new_outgoing.at[target_idx].set(0.2)  # Direct connection to problem area
    
    # Conditionally apply changes
    new_active = jnp.where(should_spawn, state.active.at[new_idx].set(True), state.active)
    
    # Update weight matrices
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
    
    # Reset metadata for new node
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
    
    return state._replace(
        active=new_active,
        W_td=new_W_td,
        W_bu=new_W_bu,
        last_activation=new_last_activation,
        cumulative_utility=new_utility,
        persistent_error=new_persistent
    )


@partial(jit, static_argnums=(1,))
def decay(state: NetworkState, config: Config) -> NetworkState:
    """
    Prune nodes that are:
    1. Inactive for too long (not firing = not a real disposition)
    2. Not useful (firing but not helping = superstition)
    
    Never prune peripheral or homeostatic nodes.
    """
    # Time since last activation
    time_inactive = state.timestep - state.last_activation
    
    # Conditions for pruning
    too_inactive = time_inactive > config.inactivity_threshold
    not_useful = state.cumulative_utility < config.utility_threshold
    
    # Can only prune internal nodes (not peripheral or homeostatic)
    can_prune = state.active & ~state.is_peripheral & ~state.is_homeostatic
    
    # Should prune if inactive OR useless
    should_prune = can_prune & (too_inactive | not_useful)
    
    # Deactivate pruned nodes
    new_active = state.active & ~should_prune
    
    # Zero out connections to/from pruned nodes
    keep_mask = ~should_prune
    connection_mask = keep_mask[:, None] & keep_mask[None, :]
    new_W_td = state.W_td * connection_mask
    new_W_bu = state.W_bu * connection_mask
    
    # Recompute centrality (only count connections from internal nodes)
    internal_mask = new_active & ~state.is_peripheral & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        active=new_active,
        W_td=new_W_td,
        W_bu=new_W_bu,
        centrality=new_centrality
    )


# ============================================================================
# PART 7: MAIN STEP FUNCTION
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(
    state: NetworkState,
    external_input: jnp.ndarray,      # Shape: [n_peripheral]
    homeostatic_state: jnp.ndarray,   # Shape: [2] - (pleasure, pain)
    key: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    One complete step of the QSPN:
    
    1. Clamp inputs (peripheral from sensors, homeostatic from health metrics)
    2. Settle to equilibrium (inference)
    3. Update weights (learning)
    4. Update tracking (for growth/decay decisions)
    5. Maybe spawn new node (genesis)
    6. Maybe prune useless nodes (decay)
    
    This is the heartbeat of the Quinean web.
    """
    n_p = config.n_peripheral
    n_h = config.n_homeostatic
    
    # 1. Clamp peripheral nodes to external input
    new_values = state.values.at[:n_p].set(external_input)
    
    # 2. Clamp homeostatic nodes to health metrics
    # Homeostatic node 0 = Pleasure, node 1 = Pain
    new_values = new_values.at[n_p:n_p + n_h].set(homeostatic_state)
    
    state = state._replace(values=new_values)
    
    # 3. Settle to equilibrium
    state = settle(state, external_input, config)
    
    # 4. Update weights (learning)
    state = update_weights(state, config)
    
    # 5. Update tracking metadata
    state = update_tracking(state, config)
    
    # 6. Maybe grow
    k1, k2 = random.split(key)
    state = genesis(state, k1, config)
    
    # 7. Maybe prune
    state = decay(state, config)
    
    return state


# ============================================================================
# PART 8: BATCH STEPPING (for efficiency)
# ============================================================================

@partial(jit, static_argnums=(4,))
def step_batch(
    state: NetworkState,
    external_inputs: jnp.ndarray,      # Shape: [batch, n_peripheral]
    homeostatic_states: jnp.ndarray,   # Shape: [batch, 2]
    key: jnp.ndarray,
    config: Config
) -> NetworkState:
    """
    Run multiple steps efficiently using lax.scan.
    """
    batch_size = external_inputs.shape[0]
    keys = random.split(key, batch_size)
    
    def scan_fn(state, inputs):
        ext_input, homeo_state, step_key = inputs
        new_state = step(state, ext_input, homeo_state, step_key, config)
        return new_state, None
    
    final_state, _ = lax.scan(
        scan_fn, 
        state, 
        (external_inputs, homeostatic_states, keys)
    )
    
    return final_state


# ============================================================================
# PART 9: ANALYSIS UTILITIES
# ============================================================================

def get_network_stats(state: NetworkState, config: Config) -> dict:
    """Compute summary statistics about the network."""

    active_mask = state.active
    internal_mask = active_mask & ~state.is_peripheral & ~state.is_homeostatic

    # Count nodes
    n_active = jnp.sum(active_mask)
    n_internal = jnp.sum(internal_mask)

    # Centrality stats (excluding homeostatic)
    internal_centrality = jnp.where(internal_mask, state.centrality, jnp.nan)

    # Error stats
    active_error = jnp.where(active_mask, jnp.abs(state.errors), jnp.nan)

    # Learning rate stats
    lr = compute_learning_rates(state, config)
    peripheral_lr = jnp.where(state.is_peripheral, lr, jnp.nan)
    internal_lr = jnp.where(internal_mask, lr, jnp.nan)

    # Handle empty arrays (avoid NaN when no internal nodes exist)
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
        'mean_error': float(jnp.nanmean(active_error)),
        'mean_peripheral_lr': float(jnp.nanmean(peripheral_lr)),
        'mean_internal_lr': mean_internal_lr,
    }


def get_core_periphery_split(state: NetworkState, percentile: float = 75.0) -> tuple:
    """
    Identify core vs peripheral nodes based on centrality.
    
    Returns masks for (core_nodes, mid_nodes, edge_nodes).
    """
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_centrality = jnp.where(internal_mask, state.centrality, -1)
    
    threshold_high = jnp.percentile(
        jnp.where(internal_mask, state.centrality, jnp.nan), 
        percentile
    )
    threshold_low = jnp.percentile(
        jnp.where(internal_mask, state.centrality, jnp.nan),
        100 - percentile
    )
    
    core = internal_mask & (state.centrality >= threshold_high)
    edge = internal_mask & (state.centrality <= threshold_low)
    mid = internal_mask & ~core & ~edge
    
    return core, mid, edge


# ============================================================================
# PART 10: DEMONSTRATION
# ============================================================================

def demo_sequence_learning():
    """
    Demonstrate the QSPN learning a repeating sequence.
    
    Task: Predict the next symbol in a repeating pattern.
    The network should develop internal structure that captures the pattern.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("=" * 60)
    print("QUINEAN SELF-ORGANIZING PREDICTIVE NETWORK")
    print("Sequence Learning Demo")
    print("=" * 60)
    
    # Configuration
    config = Config(
        max_nodes=64,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=6,
        settling_steps=8,
        settling_rate=0.25,
        damping=0.1,
        base_learning_rate=0.08,
        centrality_scale=0.5,
        weight_decay=0.9995,           # SLOWER decay (was 0.998)
        error_threshold=0.2,           # MORE sensitive genesis trigger (was 0.25)
        persistence_decay=0.9,
        genesis_prob=0.15,             # MORE likely to spawn (was 0.08)
        init_weight_scale=0.25,        # STRONGER initial connections (was 0.15)
        inactivity_threshold=500,      # MUCH more patient (was 150)
        utility_threshold=-5.0         # MUCH more forgiving (was -0.8)
    )
    
    # Initialize
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    # Create a repeating pattern to learn
    pattern = jnp.array([0, 1, 2, 3, 2, 1])  # A-B-C-D-C-B repeating
    n_symbols = config.n_peripheral
    
    print(f"\nPattern to learn: {pattern.tolist()}")
    print(f"Initial active nodes: {jnp.sum(state.active)}")
    
    # Training
    n_epochs = 15
    steps_per_epoch = 100
    
    history = {
        'error': [],
        'n_nodes': [],
        'mean_centrality': [],
        'max_centrality': [],
    }
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        
        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)
            
            # Current and next symbol
            pos = step_i % len(pattern)
            current_symbol = pattern[pos]
            
            # One-hot encode input
            external_input = jax.nn.one_hot(current_symbol, n_symbols)
            
            # Homeostatic signal: pleasure when error is low
            mean_error = jnp.mean(jnp.abs(state.errors))
            pleasure = jnp.clip(1.0 - mean_error * 2, 0.0, 1.0)
            pain = jnp.clip(mean_error * 2, 0.0, 1.0)
            homeostatic_state = jnp.array([pleasure, pain])
            
            # Step the network
            state = step(state, external_input, homeostatic_state, step_key, config)
            epoch_error += jnp.mean(state.errors ** 2)
        
        # Record stats
        stats = get_network_stats(state, config)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['n_nodes'].append(stats['n_active'])
        history['mean_centrality'].append(stats['mean_centrality'])
        history['max_centrality'].append(stats['max_centrality'])
        
        print(f"Epoch {epoch+1:2d}/{n_epochs}: "
              f"Error={history['error'][-1]:.4f}, "
              f"Nodes={history['n_nodes'][-1]}, "
              f"Centrality={history['mean_centrality'][-1]:.1f}")
    
    # Analysis
    print("\n" + "=" * 60)
    print("FINAL ANALYSIS")
    print("=" * 60)
    
    final_stats = get_network_stats(state, config)
    print(f"\nFinal network: {final_stats['n_active']} nodes "
          f"({final_stats['n_internal']} internal)")
    print(f"Mean centrality: {final_stats['mean_centrality']:.2f}")
    print(f"Max centrality: {final_stats['max_centrality']:.2f}")
    
    # Learning rate demonstration
    print(f"\nQuinean Plasticity (learning rates):")
    print(f"  Peripheral nodes: {final_stats['mean_peripheral_lr']:.4f}")
    print(f"  Internal nodes:   {final_stats['mean_internal_lr']:.4f}")
    print(f"  Ratio: {final_stats['mean_peripheral_lr']/max(final_stats['mean_internal_lr'], 1e-6):.1f}x")
    
    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    axes[0, 0].plot(history['error'])
    axes[0, 0].set_title('Mean Squared Error')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(history['n_nodes'])
    axes[0, 1].set_title('Active Nodes (Growth/Decay)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(history['mean_centrality'], label='Mean')
    axes[1, 0].plot(history['max_centrality'], label='Max', linestyle='--')
    axes[1, 0].set_title('Centrality Over Time')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Centrality')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Centrality histogram
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    centralities = np.array(state.centrality[internal_mask])
    if len(centralities) > 0:
        axes[1, 1].hist(centralities, bins=15, edgecolor='black', alpha=0.7)
    axes[1, 1].set_title('Centrality Distribution (Final)')
    axes[1, 1].set_xlabel('Centrality')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('qspn_demo_results.png', dpi=150)
    print("\nResults saved to qspn_demo_results.png")
    
    return state, history, config


if __name__ == "__main__":
    state, history, config = demo_sequence_learning()