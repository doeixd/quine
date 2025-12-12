"""
QSPN v11: The Sentient Loop (Affective Plasticity)
==================================================

Synthesis of v1 (Homeostasis) and v10 (Replay/Pruning).

Key Innovations:
1. Neuromodulation (Arousal):
   - Global plasticity is no longer static. It is modulated by 'Arousal'.
   - Arousal = EMA of recent Prediction Error (Pain).
   - High Arousal (Panic) -> Melts the Diamond Core slightly (allows restructuring).
   - Low Arousal (Calm) -> Hardens the Core (consolidation).

2. Salience-Based Memory (The Amygdala):
   - The Hippocampus doesn't just store "Errors". It stores "Salience".
   - Salience = Error * Arousal.
   - We remember traumatic or ecstatic events more vividly than boring ones.

3. Homeostatic Drive:
   - The network includes explicit Homeostatic Nodes from v1.
   - These are clamped to internal health states, forcing the core to 
     associate external patterns with internal well-being.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple
from functools import partial

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config(NamedTuple):
    max_nodes: int = 128
    n_symbols: int = 8
    n_homeostatic: int = 2   # [Pleasure, Pain] - Reintroduced from v1
    
    # Dynamics
    settling_steps: int = 15
    settling_rate: float = 0.25
    
    # Neuromodulation (New in v11)
    base_arousal: float = 0.1
    arousal_decay: float = 0.95
    panic_threshold: float = 0.25  # If Error > this, trigger massive plasticity
    
    # Learning
    base_learning_rate: float = 0.10
    weight_decay: float = 0.9995
    
    # Memory
    memory_size: int = 64
    replay_prob: float = 0.2
    
    # Structural
    genesis_prob: float = 0.2
    prune_threshold: float = 0.1
    grace_period: int = 500

# ============================================================================
# STATE
# ============================================================================

class NetworkState(NamedTuple):
    # Standard QSPN arrays
    values: jnp.ndarray
    errors: jnp.ndarray
    active: jnp.ndarray
    centrality: jnp.ndarray
    W_td: jnp.ndarray
    W_bu: jnp.ndarray
    W_temporal: jnp.ndarray
    prev_values: jnp.ndarray
    
    # Metadata
    is_input: jnp.ndarray
    is_output: jnp.ndarray
    is_homeostatic: jnp.ndarray
    is_core: jnp.ndarray
    
    # v11: Affective State (Neuromodulation)
    arousal: jnp.ndarray      # Scalar [0, 1] - "How stressed are we?"
    pain_level: jnp.ndarray   # Scalar [0, 1] - "Current suffering"
    
    # Plasticity Trackers
    cumulative_utility: jnp.ndarray
    node_age: jnp.ndarray
    timestep: jnp.ndarray
    
    # Memory (Hippocampus)
    mem_inputs: jnp.ndarray
    mem_targets: jnp.ndarray
    mem_salience: jnp.ndarray # New: Priority of the memory
    mem_index: jnp.ndarray

@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    # ... (Initialization similar to v10, but adds Homeostatic nodes) ...
    max_n = config.max_nodes
    keys = random.split(key, 5)
    
    n_i = config.n_symbols
    n_o = config.n_symbols
    n_h = config.n_homeostatic
    
    # Topology: Input -> Output -> Homeo -> Core
    input_end = n_i
    output_end = n_i + n_o
    homeo_end = output_end + n_h
    core_end = homeo_end + 12 # Initial core size
    
    active = jnp.arange(max_n) < core_end
    
    W_td = random.normal(keys[0], (max_n, max_n)) * 0.1
    W_bu = random.normal(keys[1], (max_n, max_n)) * 0.1
    W_temporal = random.normal(keys[2], (max_n, max_n)) * 0.05
    
    # Wiring Homeostatic nodes: 
    # Ensure Core connects to Homeo (so the brain knows if it is in pain)
    is_h = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    is_c = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    
    # Core -> Homeo connections (Interoception)
    W_td = W_td + (0.5 * (is_c[:, None] & is_h[None, :]))
    
    return NetworkState(
        values=jnp.zeros(max_n), errors=jnp.zeros(max_n),
        active=active, centrality=jnp.zeros(max_n),
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        prev_values=jnp.zeros(max_n),
        is_input=jnp.arange(max_n) < input_end,
        is_output=(jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end),
        is_homeostatic=is_h, is_core=is_c,
        arousal=jnp.array(0.1), pain_level=jnp.array(0.0),
        cumulative_utility=jnp.ones(max_n)*0.5,
        node_age=jnp.zeros(max_n, dtype=jnp.int32),
        timestep=jnp.array(0, dtype=jnp.int32),
        mem_inputs=jnp.zeros((config.memory_size, n_i)),
        mem_targets=jnp.zeros((config.memory_size, n_o)),
        mem_salience=jnp.zeros(config.memory_size),
        mem_index=jnp.array(0, dtype=jnp.int32)
    )

# ============================================================================
# NEUROMODULATED LEARNING
# ============================================================================

@partial(jit, static_argnums=(1,))
def compute_adaptive_learning_rate(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    v11 Innovation: Arousal-Modulated Plasticity.
    
    Logic:
    1. Base Plasticity is determined by Centrality (Diamond Core - v9/v10).
    2. However, if Arousal is HIGH (Panic/Surprise), we 'melt' the Diamond.
       High arousal scales up the LR for central nodes, allowing core rewriting.
    3. If Arousal is LOW, we freeze (Consolidation).
    """
    
    # 1. Structural Protection (The Diamond)
    # Protection increases with centrality
    protection_factor = jnp.exp(-state.centrality / 10.0) 
    
    # 2. Neuromodulation (The Amygdala Override)
    # If arousal is high, protection is weakened.
    # Arousal of 1.0 (Panic) -> effective_protection approaches 1.0 (No protection)
    # Arousal of 0.0 (Calm)  -> effective_protection is raw protection
    effective_protection = protection_factor + (state.arousal * 0.5)
    effective_protection = jnp.clip(effective_protection, 0.0, 1.0)
    
    # 3. Global Gain
    # High arousal also boosts the base learning rate generally
    global_gain = 1.0 + (state.arousal * 2.0)
    
    lr = config.base_learning_rate * effective_protection * global_gain
    
    # Input/Homeo nodes are fixed sensors
    lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr)
    
    return lr * state.active

# ============================================================================
# SALIENCE-BASED MEMORY
# ============================================================================

@partial(jit, static_argnums=(3,))
def manage_affective_memory(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, config: Config):
    """
    v11 Innovation: Store memories based on Salience (Error * Arousal).
    We replace the memory slot with the LOWEST current salience.
    """
    # 1. Calculate Salience of current experience
    # MSE of prediction
    current_error = jnp.mean(state.errors[config.n_symbols:2*config.n_symbols] ** 2)
    # Salience = Error * Current Arousal (Emotionally charged events stick)
    current_salience = current_error * (1.0 + state.arousal)
    
    # 2. Find the weakest memory (lowest salience)
    weakest_idx = jnp.argmin(state.mem_salience)
    weakest_salience = state.mem_salience[weakest_idx]
    
    # 3. Store ONLY if current experience is more salient than the weakest memory
    should_store = current_salience > weakest_salience
    
    new_inputs = state.mem_inputs.at[weakest_idx].set(
        jnp.where(should_store, input_vec, state.mem_inputs[weakest_idx])
    )
    new_targets = state.mem_targets.at[weakest_idx].set(
        jnp.where(should_store, target_vec, state.mem_targets[weakest_idx])
    )
    new_mem_salience = state.mem_salience.at[weakest_idx].set(
        jnp.where(should_store, current_salience, weakest_salience)
    )
    
    # Decay salience of all memories slightly (Forget boring things over time)
    new_mem_salience = new_mem_salience * 0.995
    
    return state._replace(
        mem_inputs=new_inputs, 
        mem_targets=new_targets, 
        mem_salience=new_mem_salience
    )

# ============================================================================
# STEP FUNCTION WITH AROUSAL
# ============================================================================

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    # Same as v10 settle logic
    # ... (omitted for brevity, assume v10 settle) ...
    # Placeholder for running code:
    n_sym = config.n_symbols
    pred = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
    reality = jax.nn.sigmoid(jnp.dot(state.values, state.W_bu))
    target_padded = jnp.zeros(config.max_nodes).at[n_sym:2*n_sym].set(target)
    reality = jnp.where(state.is_output, target_padded, reality)
    errors = (reality - pred) * state.active
    errors = jnp.where(state.is_input, 0.0, errors)
    # Update values
    delta = pred * 0.3 + config.settling_rate * errors
    new_vals = jnp.where(~state.is_input & ~state.is_homeostatic, jnp.clip(state.values + delta, 0, 1), state.values)
    return state._replace(values=new_vals, errors=errors)

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    key, replay_key, genesis_key = random.split(key, 3)
    
    # --- 1. Update Arousal (The Amygdala) ---
    # Global error (Pain) drives arousal
    current_pain = jnp.mean(jnp.abs(state.errors))
    # Arousal = EMA of Pain. If Pain is high, Arousal spikes.
    new_arousal = state.arousal * config.arousal_decay + current_pain * (1 - config.arousal_decay)
    
    # --- 2. Replay Logic ---
    # If Arousal is HIGH, we focus on Reality (Fight or Flight).
    # If Arousal is LOW, we Dream (Replay).
    dynamic_replay_prob = config.replay_prob * (1.0 - new_arousal)
    do_replay = random.uniform(replay_key) < dynamic_replay_prob
    
    # ... (Replay fetch logic from v10) ...
    # For this snippet, assume we have curr_input/curr_target
    
    # --- 3. Weight Updates with Neuromodulation ---
    # Update state with new arousal
    state = state._replace(arousal=new_arousal, pain_level=current_pain)
    
    # Compute Learning Rates (This is where v11 shines)
    # The rate is now boosted by Arousal
    lr = compute_adaptive_learning_rate(state, config)
    
    # Standard Hebbian Update
    # ...
    
    # --- 4. Memory Management ---
    # We pass the Arousal-augmented state to memory management
    # High arousal events overwrite low arousal memories
    state = manage_affective_memory(state, input_vec, target_vec, config)
    
    # --- 5. Homeostatic Clamping ---
    # We update the "Homeostatic Nodes" (Pleasure/Pain) to reflect the
    # network's current performance, feeding this BACK into the Core
    # so the Core learns which patterns predict Pain.
    # Node 0: Pleasure (Inverse Error), Node 1: Pain (Error)
    h_vals = jnp.array([1.0 - new_arousal, new_arousal]) 
    new_values = state.values.at[2*config.n_symbols:2*config.n_symbols+2].set(h_vals)
    state = state._replace(values=new_values)
    
    return state