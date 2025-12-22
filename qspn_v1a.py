"""
Quinean Self-Organizing Predictive Network (QSPN) v1a
=====================================================

A Constructivist Neuro-Symbolic Architecture.

Refinements:
- Centrality calculated as "Load Bearing" (Out-Degree to internal nodes)
- "Grace Period" for newly generated nodes
- Leaky-Integrator settling dynamics to prevent saturation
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
    values: jnp.ndarray          # Activation/Assent level [0, 1]
    errors: jnp.ndarray          # Recalcitrant experience (Prediction Error)
    active: jnp.ndarray          # Boolean mask: does this node exist?
    centrality: jnp.ndarray      # Structural Load: How many internal nodes depend on this?
    
    # Connectivity [max_nodes, max_nodes]
    W_td: jnp.ndarray            # Top-Down (Prediction): i -> j ("Because i, therefore j")
    W_bu: jnp.ndarray            # Bottom-Up (Error): j -> i ("j is wrong, tell i")
    
    # Node Typology
    is_peripheral: jnp.ndarray   # Sensory/Motor interface
    is_homeostatic: jnp.ndarray  # Fixed Drives (Pleasure/Pain)
    
    # Lifecycle Tracking
    last_activation: jnp.ndarray     # Timestep when node last assented (>0.5)
    genesis_time: jnp.ndarray        # Timestep when node was born (for grace period)
    cumulative_utility: jnp.ndarray  # Running utility metric
    persistent_error: jnp.ndarray    # EMA of squared error
    
    # Global
    timestep: jnp.ndarray            # Scalar int


class Config(NamedTuple):
    """Hyperparameters."""
    
    # Architecture
    max_nodes: int = 128
    n_peripheral: int = 8
    n_homeostatic: int = 2
    n_initial_core: int = 8
    
    # Settling (Inference)
    settling_steps: int = 12
    settling_rate: float = 0.25
    leak_rate: float = 0.05          # Decay during settling (prevents saturation)
    damping: float = 0.1
    
    # Learning (Plasticity)
    base_learning_rate: float = 0.1
    centrality_scale: float = 2.0    # Stronger protection for core nodes
    weight_decay: float = 0.9995
    
    # Genesis (Growth)
    error_threshold: float = 0.25
    persistence_decay: float = 0.92
    genesis_prob: float = 0.1
    init_weight_scale: float = 0.15
    
    # Decay (Pruning)
    grace_period: int = 200          # New nodes survive this long guaranteed
    inactivity_threshold: int = 500
    utility_threshold: float = -2.0


# ============================================================================
# PART 2: INITIALIZATION
# ============================================================================

@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 4)
    max_n = config.max_nodes
    n_total_init = config.n_peripheral + config.n_homeostatic + config.n_initial_core
    
    # 1. Topology Masks
    idx = jnp.arange(max_n)
    is_peripheral = idx < config.n_peripheral
    is_homeostatic = (idx >= config.n_peripheral) & (idx < config.n_peripheral + config.n_homeostatic)
    active = idx < n_total_init
    
    # 2. Weights (Small random initialization)
    W_td = random.normal(keys[0], (max_n, max_n)) * config.init_weight_scale
    W_bu = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale
    
    # Masking: Only connect active nodes, no self-loops
    mask = active[:, None] & active[None, :] & ~jnp.eye(max_n, dtype=bool)
    W_td = jnp.where(mask, W_td, 0.0)
    W_bu = jnp.where(mask, W_bu, 0.0)
    
    # Boost Homeostatic connections (Core nodes should care about pain/pleasure initially)
    # Connect FROM core TO homeostatic
    core_to_homeo = is_homeostatic[None, :] & active[:, None] & ~is_peripheral[:, None]
    W_td = W_td + jnp.where(core_to_homeo, 0.5, 0.0)

    # 3. Centrality (Out-Degree to Internal Nodes)
    # A node is central if many INTERNAL nodes depend on it.
    internal_mask = active & ~is_peripheral & ~is_homeostatic
    # Look at weights predicting INTERNAL targets
    out_weights = W_td * internal_mask[None, :] 
    # Sum over columns (axis 1) = Total outgoing strength to internal web
    centrality = jnp.sum(jnp.abs(out_weights) > 0.05, axis=1).astype(jnp.float32)
    centrality = jnp.where(is_homeostatic, 1e6, centrality) # Axioms are infinite

    return NetworkState(
        values=jnp.zeros(max_n),
        errors=jnp.zeros(max_n),
        active=active,
        centrality=centrality,
        W_td=W_td,
        W_bu=W_bu,
        is_peripheral=is_peripheral,
        is_homeostatic=is_homeostatic,
        last_activation=jnp.zeros(max_n, dtype=jnp.int32),
        genesis_time=jnp.zeros(max_n, dtype=jnp.int32), # All born at t=0
        cumulative_utility=jnp.zeros(max_n),
        persistent_error=jnp.zeros(max_n),
        timestep=jnp.array(0, dtype=jnp.int32)
    )


# ============================================================================
# PART 3: INFERENCE (SETTLING)
# ============================================================================

@jit
def compute_predictions(state: NetworkState) -> jnp.ndarray:
    # "Because I believe X, I expect Y"
    return jax.nn.sigmoid(jnp.dot(state.values, state.W_td))

@partial(jit, static_argnums=(2,))
def compute_errors(state: NetworkState, inp: jnp.ndarray, cfg: Config) -> jnp.ndarray:
    preds = compute_predictions(state)
    
    # Bottom-up support ("My children are reporting Y")
    bu_support = jax.nn.sigmoid(jnp.dot(state.values, state.W_bu))
    
    # Reality check
    reality = jnp.where(state.is_peripheral, 
                        jnp.pad(inp, (0, cfg.max_nodes - inp.shape[0])),  # Pad to match max_nodes
                        bu_support)
    
    # Homeostatic nodes are clamped elsewhere, but for error calc we assume
    # their current value IS reality (we want to match the drive)
    
    return (reality - preds) * state.active

@partial(jit, static_argnums=(2,))
def settling_step(state: NetworkState, inp: jnp.ndarray, cfg: Config) -> NetworkState:
    errors = compute_errors(state, inp, cfg)
    preds = compute_predictions(state)
    
    # 1. Expectation Pull: Be what the web expects you to be
    # 2. Error Correction: Change to fix the error you are observing
    # 3. Responsibility: Change to fix the error you are CAUSING downstream
    error_caused = jnp.dot(state.W_td, errors)
    
    delta = (
        (preds * 0.2) +                         # Contextual Bias
        (errors * 1.0) -                        # Error Minimization (Local)
        (error_caused * cfg.damping)            # Error Minimization (Downstream)
    )
    
    # Mask delta for clamped nodes
    delta = jnp.where(state.is_peripheral | state.is_homeostatic, 0.0, delta)
    
    # Leaky Integrator Update
    # new_val = val + rate * delta - leak * val
    new_values = state.values + (cfg.settling_rate * delta) - (cfg.leak_rate * state.values)
    new_values = jnp.clip(new_values, 0.0, 1.0)
    
    return state._replace(values=new_values, errors=errors)

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, inp: jnp.ndarray, cfg: Config) -> NetworkState:
    # Use lax.scan or fori_loop for the settling process
    def body(i, s): return settling_step(s, inp, cfg)
    return lax.fori_loop(0, cfg.settling_steps, body, state)


# ============================================================================
# PART 4: PLASTICITY (THE QUINEAN MECHANISM)
# ============================================================================

@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, cfg: Config) -> jnp.ndarray:
    # Inverse Centrality Law
    # High Load-Bearing = Low Plasticity (Core Beliefs)
    # Low Load-Bearing = High Plasticity (Hypotheses/Observations)
    
    lr = cfg.base_learning_rate / (1.0 + state.centrality * cfg.centrality_scale)
    
    # Peripheral nodes are strictly empirical (always plastic)
    lr = jnp.where(state.is_peripheral, cfg.base_learning_rate, lr)
    
    # Homeostatic nodes are strictly axiomatic (never plastic)
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    
    return lr * state.active

@partial(jit, static_argnums=(1,))
def update_weights(state: NetworkState, cfg: Config) -> NetworkState:
    lr = compute_learning_rates(state, cfg)
    
    # Strict Assent Threshold: Only learn if clearly active (>0.5)
    # This prevents "muddy" learning from low-confidence states
    assent_mask = (state.values > 0.5).astype(jnp.float32)
    
    # Hebbian Error Learning
    # W_td increases if Pre is active AND Post has Error (needs more drive)
    dW_td = jnp.outer(state.values * assent_mask, state.errors * lr)
    
    # Bottom-up connects reality to hypothesis
    dW_bu = jnp.outer(state.errors * lr, state.values * assent_mask) * 0.5
    
    new_W_td = (state.W_td * cfg.weight_decay) + dW_td
    new_W_bu = (state.W_bu * cfg.weight_decay) + dW_bu
    
    # Connectivity Hygiene
    active_mask = state.active[:, None] & state.active[None, :]
    diag_mask = ~jnp.eye(cfg.max_nodes, dtype=bool)
    mask = active_mask & diag_mask
    
    new_W_td = jnp.where(mask, new_W_td, 0.0)
    new_W_bu = jnp.where(mask, new_W_bu, 0.0)
    
    # Recalculate Centrality (Load Bearing)
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    out_weights = new_W_td * internal_mask[None, :] 
    # Strong connections to internal nodes = Centrality
    new_centrality = jnp.sum(jnp.abs(out_weights) > 0.05, axis=1)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(W_td=new_W_td, W_bu=new_W_bu, centrality=new_centrality)


# ============================================================================
# PART 5: STRUCTURAL DYNAMICS (GENESIS & DECAY)
# ============================================================================

@partial(jit, static_argnums=(1,))
def update_lifecycle(state: NetworkState, cfg: Config) -> NetworkState:
    # 1. Update Persistent Error
    new_pe = (cfg.persistence_decay * state.persistent_error) + \
             ((1 - cfg.persistence_decay) * (state.errors ** 2))
             
    # 2. Update Utility
    # Useful = Active (>0.2) AND reducing error (low abs error)
    # Harmful = Active (>0.2) BUT high error
    is_active = (state.values > 0.2).astype(jnp.float32)
    step_utility = is_active * (0.5 - jnp.abs(state.errors))
    new_util = state.cumulative_utility + step_utility
    
    # 3. Update Last Activation
    new_last_act = jnp.where(state.values > 0.5, state.timestep, state.last_activation)
    
    return state._replace(
        persistent_error=new_pe, 
        cumulative_utility=new_util,
        last_activation=new_last_act,
        timestep=state.timestep + 1
    )

@partial(jit, static_argnums=(2,))
def genesis(state: NetworkState, key: jnp.ndarray, cfg: Config) -> NetworkState:
    """Spawns nodes to resolve persistent errors."""
    k1, k2, k3 = random.split(key, 3)
    
    # Criteria
    has_slot = jnp.any(~state.active)
    problem_nodes = (state.persistent_error > cfg.error_threshold) & state.active
    has_problem = jnp.any(problem_nodes)
    roll = random.uniform(k1) < cfg.genesis_prob
    
    should_spawn = has_slot & has_problem & roll
    
    # Target selection (Worst offender)
    target_idx = jnp.argmax(jnp.where(problem_nodes, state.persistent_error, -1.0))
    # Slot selection
    new_idx = jnp.argmax(~state.active)
    
    # -- Cloning Logic --
    # New node copies input connections from Target (sees same context)
    # New node projects TO Target (offers a prediction/correction)
    target_in = state.W_td[:, target_idx]
    
    # Weights
    w_in = random.normal(k2, (cfg.max_nodes,)) * cfg.init_weight_scale
    w_in = w_in * (jnp.abs(target_in) > 0.01) # Sparse copy of inputs
    
    w_out = random.normal(k3, (cfg.max_nodes,)) * cfg.init_weight_scale
    w_out = w_out.at[target_idx].set(0.2) # Explicitly predict the problem node
    
    # Apply Updates
    def apply_spawn(s):
        new_active = s.active.at[new_idx].set(True)
        new_Wtd = s.W_td.at[:, new_idx].set(w_in).at[new_idx, :].set(w_out)
        new_Wbu = s.W_bu.at[:, new_idx].set(w_in*0.5).at[new_idx, :].set(w_out*0.5)
        
        # Reset meta
        new_pe = s.persistent_error.at[new_idx].set(0.0)
        new_util = s.cumulative_utility.at[new_idx].set(0.0)
        new_gen_time = s.genesis_time.at[new_idx].set(s.timestep) # Born NOW
        
        return s._replace(active=new_active, W_td=new_Wtd, W_bu=new_Wbu,
                          persistent_error=new_pe, cumulative_utility=new_util,
                          genesis_time=new_gen_time)

    return lax.cond(should_spawn, apply_spawn, lambda s: s, state)

@partial(jit, static_argnums=(1,))
def decay(state: NetworkState, cfg: Config) -> NetworkState:
    """Prunes nodes that fail the tribunal of experience."""
    age = state.timestep - state.genesis_time
    is_protected = (age < cfg.grace_period) | state.is_peripheral | state.is_homeostatic
    
    inactive = (state.timestep - state.last_activation) > cfg.inactivity_threshold
    useless = state.cumulative_utility < cfg.utility_threshold
    
    kill_mask = state.active & ~is_protected & (inactive | useless)
    
    # Kill
    new_active = state.active & ~kill_mask
    
    # Zero weights
    keep = ~kill_mask
    mask = keep[:, None] & keep[None, :]
    new_Wtd = state.W_td * mask
    new_Wbu = state.W_bu * mask
    
    return state._replace(active=new_active, W_td=new_Wtd, W_bu=new_Wbu)


# ============================================================================
# PART 6: MAIN LOOP
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, inp: jnp.ndarray, drives: jnp.ndarray, key: jnp.ndarray, cfg: Config) -> NetworkState:
    k_gen, = random.split(key, 1)
    
    # 1. Clamp Inputs & Drives
    vals = state.values
    vals = vals.at[:cfg.n_peripheral].set(inp)
    vals = vals.at[cfg.n_peripheral : cfg.n_peripheral + cfg.n_homeostatic].set(drives)
    state = state._replace(values=vals)
    
    # 2. Settle (Inference)
    state = settle(state, inp, cfg)
    
    # 3. Learn (Plasticity)
    state = update_weights(state, cfg)
    
    # 4. Lifecycle (Growth/Decay)
    state = update_lifecycle(state, cfg)
    state = genesis(state, k_gen, cfg)
    state = decay(state, cfg)
    
    return state

# ============================================================================
# PART 7: DEMO
# ============================================================================

def demo():
    config = Config()
    print(f"Initializing QSPN (Grace Period: {config.grace_period} steps)...")
    
    key = random.PRNGKey(0)
    state = initialize_network(key, config)
    
    # Task: Learn a sequence A -> B -> C -> A
    # Homeostatic Drive: We "like" it when prediction error is low.
    pattern = [0, 1, 2]
    
    history = []
    
    for i in range(1500):
        # Input
        sym = pattern[i % 3]
        inp = jax.nn.one_hot(sym, config.n_peripheral)
        
        # Drives (The "Dark Room" avoidance)
        # Pleasure = 1.0 - error. Pain = error.
        avg_err = jnp.mean(jnp.abs(state.errors))
        drives = jnp.array([1.0 - avg_err, avg_err])
        
        k_step = random.fold_in(key, i)
        state = step(state, inp, drives, k_step, config)
        
        if i % 100 == 0:
            n_active = int(jnp.sum(state.active))
            n_core = int(jnp.sum(state.active & ~state.is_peripheral & ~state.is_homeostatic))
            max_cent = float(jnp.max(state.centrality[8:])) # Check internal nodes only
            print(f"Step {i:4d} | Err: {avg_err:.3f} | Nodes: {n_active} ({n_core} core) | Max Cent: {max_cent:.1f}")
            history.append(avg_err)

    print("Demo Complete.")
    return state, history

if __name__ == "__main__":
    demo()