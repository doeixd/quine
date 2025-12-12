"""
QSPN v10: The Hippocampal Loop (Replay & Pruning)
=================================================

Approach:
---------
1. Experience Replay (Hippocampus):
   - Instead of manually masking "irrelevant" errors (v9), v10 solves 
     catastrophic forgetting via Interleaved Replay.
   - A circular buffer stores (Input, Target) pairs that caused high prediction error.
   - During training, the network probabilistically "hallucinates" a past memory 
     instead of processing current reality. This forces weights to satisfy 
     both past and present constraints.

2. Apoptosis (Structural Pruning):
   - To counter "Adaptive Genesis" (Node Growth), v10 implements "Apoptosis".
   - Nodes track 'cumulative_utility' (how much they reduce error).
   - If a peripheral node exists for 'grace_period' steps but has low utility, 
     it is killed (reset), freeing space for new concepts.

3. Diamond Core (Refined):
   - We retain the exponential protection of centrality from v9, but Replay 
     ensures the Core remains generalizable across tasks.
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
    n_homeostatic: int = 2
    n_initial_core: int = 12
    
    # Dynamics
    settling_steps: int = 15
    settling_rate: float = 0.25
    damping: float = 0.08
    
    # Learning & Memory
    base_learning_rate: float = 0.15
    weight_decay: float = 0.9995
    temporal_lr: float = 0.08
    
    # Hippocampal Buffer
    memory_size: int = 32          # Size of the circular buffer
    replay_prob: float = 0.25      # Chance to train on memory vs reality
    storage_threshold: float = 0.1 # Minimum error to trigger memory storage
    
    # Structural Plasticity
    genesis_prob: float = 0.2
    apoptosis_rate: float = 0.01
    utility_decay: float = 0.99
    prune_threshold: float = 0.1   # Kill node if utility < this after grace period
    grace_period: int = 500        # Steps before a node can be pruned

# ============================================================================
# STATE
# ============================================================================

class NetworkState(NamedTuple):
    # Node States
    values: jnp.ndarray
    errors: jnp.ndarray
    active: jnp.ndarray
    centrality: jnp.ndarray
    
    # Weights
    W_td: jnp.ndarray
    W_bu: jnp.ndarray
    W_temporal: jnp.ndarray
    prev_values: jnp.ndarray
    
    # Meta-Data
    is_input: jnp.ndarray
    is_output: jnp.ndarray
    is_homeostatic: jnp.ndarray
    is_core: jnp.ndarray
    
    # Plasticity Trackers
    last_activation: jnp.ndarray
    cumulative_utility: jnp.ndarray
    node_age: jnp.ndarray
    persistent_error: jnp.ndarray
    timestep: jnp.ndarray
    
    # The Hippocampus (Circular Buffer)
    mem_inputs: jnp.ndarray   # [memory_size, max_nodes] (Only input slots used)
    mem_targets: jnp.ndarray  # [memory_size, n_symbols]
    mem_index: jnp.ndarray    # Current write head


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 8)
    
    max_n = config.max_nodes
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    
    # Slice indices
    input_end = n_sym
    output_end = 2 * n_sym
    homeo_end = output_end + n_h
    core_end = homeo_end + n_c
    
    # Topology Flags
    is_input = jnp.arange(max_n) < input_end
    is_output = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    is_homeostatic = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    is_core = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    active = jnp.arange(max_n) < core_end
    
    # Weight Initialization
    W_td = random.normal(keys[0], (max_n, max_n)) * 0.1
    W_bu = random.normal(keys[1], (max_n, max_n)) * 0.1
    W_temporal = random.normal(keys[2], (max_n, max_n)) * 0.05
    
    # Bias connections towards Core
    core_mask = is_core[:, None] | is_core[None, :]
    W_td = jnp.where(core_mask, W_td * 2.0, W_td)
    W_bu = jnp.where(core_mask, W_bu * 2.0, W_bu)
    
    # Zero out diagonal and inactive
    mask = (~jnp.eye(max_n, dtype=bool)) & active[:, None] & active[None, :]
    W_td *= mask
    W_bu *= mask
    
    centrality = jnp.zeros(max_n)
    centrality = jnp.where(is_core, 5.0, centrality)
    
    # Memory Buffer
    mem_inputs = jnp.zeros((config.memory_size, n_sym))
    mem_targets = jnp.zeros((config.memory_size, n_sym))
    
    return NetworkState(
        values=jnp.zeros(max_n),
        errors=jnp.zeros(max_n),
        active=active,
        centrality=centrality,
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        prev_values=jnp.zeros(max_n),
        is_input=is_input, is_output=is_output, 
        is_homeostatic=is_homeostatic, is_core=is_core,
        last_activation=jnp.zeros(max_n, dtype=jnp.int32),
        cumulative_utility=jnp.ones(max_n) * 0.5, # Start with some grace utility
        node_age=jnp.zeros(max_n, dtype=jnp.int32),
        persistent_error=jnp.zeros(max_n),
        timestep=jnp.array(0, dtype=jnp.int32),
        mem_inputs=mem_inputs,
        mem_targets=mem_targets,
        mem_index=jnp.array(0, dtype=jnp.int32)
    )

# ============================================================================
# DYNAMICS & LEARNING
# ============================================================================

@partial(jit, static_argnums=(1,))
def compute_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """Diamond Core Logic: Exponentially protect high-centrality nodes."""
    # Centrality acts as 'inertia'
    plasticity = jnp.exp(-state.centrality / 8.0) 
    
    # Peripheral nodes are highly plastic
    lr = config.base_learning_rate * plasticity
    
    # Fixed nodes (Input/Homeo) never learn
    lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr)
    return lr * state.active

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target_output: jnp.ndarray, config: Config) -> NetworkState:
    """Relaxation phase with Error Calculation."""
    n_sym = config.n_symbols
    
    def loop_fn(s, _):
        # 1. Predictions (Top-Down)
        pred = jax.nn.sigmoid(jnp.dot(s.values, s.W_td))
        
        # 2. Sensory (Bottom-Up)
        bu = jax.nn.sigmoid(jnp.dot(s.values, s.W_bu))
        
        # 3. Reality Clamp
        # If node is Output, reality = target_output. Else reality = bu signal.
        # Note: We do NOT use a mask here. We calculate error for ALL outputs.
        target_padded = jnp.zeros(config.max_nodes)
        target_padded = target_padded.at[n_sym:2*n_sym].set(target_output)
        
        reality = jnp.where(s.is_output, target_padded, bu)
        
        # 4. Error Calculation
        # Inputs are clamped, so error is 0.
        curr_error = (reality - pred) * s.active
        curr_error = jnp.where(s.is_input, 0.0, curr_error)
        
        # 5. Value Update
        # Nodes move to minimize error + maintain temporal continuity
        temporal = jnp.dot(s.prev_values, s.W_temporal)
        
        # Prediction + Temporal + Correction from Error
        delta = pred * 0.3 + temporal * 0.2 + config.settling_rate * curr_error
        
        # Clamped nodes (Input/Output/Homeo) don't settle via physics, they are driven
        # Actually, outputs SHOULD settle to allow error to propagate back
        is_internal = ~s.is_input & ~s.is_homeostatic
        
        # Only update internal/output nodes
        new_v = jnp.where(is_internal, jnp.clip(s.values + delta, 0.0, 1.0), s.values)
        
        return s._replace(values=new_v, errors=curr_error), None

    final_state, _ = lax.scan(loop_fn, state, None, length=config.settling_steps)
    return final_state

# ============================================================================
# MEMORY & STRUCTURAL PLASTICITY
# ============================================================================

@partial(jit, static_argnums=(3,))
def manage_memory(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, config: Config):
    """Hippocampal Buffer Management."""
    
    # Calculate global surprise (Mean Squared Error of the network)
    # If the network was wrong about this input, memorize it.
    mse = jnp.mean(state.errors[config.n_symbols:2*config.n_symbols] ** 2)
    should_store = mse > config.storage_threshold
    
    # Update Buffer (Functional Slice Update)
    idx = state.mem_index
    new_inputs = state.mem_inputs.at[idx].set(input_vec)
    new_targets = state.mem_targets.at[idx].set(target_vec)
    
    # Only advance index if we stored something
    new_idx = jnp.where(should_store, (idx + 1) % config.memory_size, idx)
    
    # If not storing, return old buffers
    final_inputs = jnp.where(should_store, new_inputs, state.mem_inputs)
    final_targets = jnp.where(should_store, new_targets, state.mem_targets)
    
    return state._replace(mem_inputs=final_inputs, mem_targets=final_targets, mem_index=new_idx)

@partial(jit, static_argnums=(1,))
def structural_plasticity(state: NetworkState, config: Config, key: jnp.ndarray) -> NetworkState:
    """Handles Genesis (Birth) and Apoptosis (Death)."""
    
    # 1. Update Utility & Age
    # Utility = Moving average of (Activity * (1 - Error))
    # A useful node is active and accurate.
    curr_utility = state.values * (1.0 - jnp.abs(state.errors))
    new_utility = state.cumulative_utility * config.utility_decay + curr_utility * (1 - config.utility_decay)
    new_age = state.node_age + 1
    
    # 2. Apoptosis (Pruning)
    # Kill if: Not Core AND Old Enough AND Useless
    is_periphery = ~state.is_core & ~state.is_input & ~state.is_output & ~state.is_homeostatic & state.active
    can_die = is_periphery & (new_age > config.grace_period)
    should_die = can_die & (new_utility < config.prune_threshold)
    
    # Apply Death: Reset weights, set inactive
    kill_mask = should_die
    new_active = state.active & ~kill_mask
    
    # Zero out weights of dead nodes
    keep_mask = ~kill_mask
    mask_matrix = keep_mask[:, None] & keep_mask[None, :]
    
    W_td = state.W_td * mask_matrix
    W_bu = state.W_bu * mask_matrix
    
    # 3. Genesis (Birth)
    # If error is high, find a dead node slot and activate it
    max_err = jnp.max(jnp.abs(state.errors))
    spawn_needed = max_err > 0.1
    
    # Find first inactive slot
    first_inactive = jnp.argmax(~new_active)
    # Check if slot exists (argmax returns 0 if all true, so check that)
    slot_available = ~new_active[first_inactive]
    
    do_spawn = spawn_needed & slot_available & (random.uniform(key) < config.genesis_prob)
    
    # Create connections for new node
    k1, k2 = random.split(key)
    new_in_w = random.normal(k1, (config.max_nodes,)) * 0.2
    new_out_w = random.normal(k2, (config.max_nodes,)) * 0.2
    
    # Only connect to active nodes
    new_in_w *= new_active
    new_out_w *= new_active
    
    # Update Weights if spawning
    W_td = W_td.at[:, first_inactive].set(jnp.where(do_spawn, new_in_w, W_td[:, first_inactive]))
    W_td = W_td.at[first_inactive, :].set(jnp.where(do_spawn, new_out_w, W_td[first_inactive, :]))
    
    new_active = new_active.at[first_inactive].set(do_spawn | new_active[first_inactive])
    
    # Reset stats for new node
    new_utility = new_utility.at[first_inactive].set(jnp.where(do_spawn, 0.5, new_utility[first_inactive]))
    new_age = new_age.at[first_inactive].set(jnp.where(do_spawn, 0, new_age[first_inactive]))
    
    return state._replace(
        active=new_active, W_td=W_td, W_bu=W_bu,
        cumulative_utility=new_utility, node_age=new_age
    )

# ============================================================================
# MAIN STEP
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    """
    Single simulation step with Interleaved Replay.
    """
    key, replay_key, genesis_key = random.split(key, 3)
    
    # --- 1. Interleaved Replay Selection ---
    # Decide whether to attend to reality or memory
    do_replay = random.uniform(replay_key) < config.replay_prob
    
    # Sample from memory
    mem_idx = random.randint(replay_key, (), 0, config.memory_size)
    mem_input = state.mem_inputs[mem_idx]
    mem_target = state.mem_targets[mem_idx]
    
    # Select Input/Target source
    # If buffer is empty (zeros), force reality
    buffer_valid = jnp.sum(state.mem_inputs) > 0.1
    use_memory = do_replay & buffer_valid
    
    curr_input = jnp.where(use_memory, mem_input, input_vec)
    curr_target = jnp.where(use_memory, mem_target, target_vec)
    
    # --- 2. Setup Inputs ---
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    new_prev = state.values
    # Set Inputs
    new_vals = state.values.at[:n_sym].set(curr_input)
    # Set Homeostatic (just random noise to keep system alive/shaking)
    new_vals = new_vals.at[2*n_sym:2*n_sym+n_h].set(random.uniform(key, (n_h,)))
    
    state = state._replace(values=new_vals, prev_values=new_prev)
    
    # --- 3. Settle ---
    state = settle(state, curr_target, config)
    
    # --- 4. Store Memory (Only if treating reality) ---
    # We don't re-memorize memories.
    state = lax.cond(
        ~use_memory,
        lambda s: manage_memory(s, input_vec, target_vec, config),
        lambda s: s,
        state
    )
    
    # --- 5. Weight Update ---
    lr = compute_learning_rates(state, config)
    
    # If replaying, we lower LR slightly to prevent overwriting new stuff too hard
    eff_lr = jnp.where(use_memory, lr * 0.5, lr)
    
    # Hebbian + Error Driven
    # delta_W = Pre * Error * LR
    d_W_td = jnp.outer(state.values, state.errors * eff_lr)
    d_W_bu = jnp.outer(state.errors * eff_lr, state.values) * 0.5
    
    W_td = state.W_td * config.weight_decay + d_W_td
    W_bu = state.W_bu * config.weight_decay + d_W_bu
    
    # Masking
    active_mask = state.active[:, None] & state.active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0) * (~jnp.eye(config.max_nodes, dtype=bool))
    W_bu = jnp.where(active_mask, W_bu, 0.0) * (~jnp.eye(config.max_nodes, dtype=bool))
    
    state = state._replace(W_td=W_td, W_bu=W_bu)
    
    # --- 6. Meta-Update ---
    # Centrality (Diamond Core logic)
    act = state.values * (1 - jnp.abs(state.errors))
    new_cent = state.centrality * 0.99 + act * 0.01
    new_core = state.is_core | (new_cent > 10.0) # Promotion
    
    state = state._replace(centrality=new_cent, is_core=new_core, timestep=state.timestep + 1)
    
    # --- 7. Structural Plasticity (Birth/Death) ---
    state = structural_plasticity(state, config, genesis_key)
    
    return state


@partial(jit, static_argnums=(1,))
def get_prediction(state: NetworkState, config: Config):
    """One-shot prediction for testing."""
    pred = jax.nn.sigmoid(jnp.dot(state.values, state.W_td))
    return pred[config.n_symbols:2*config.n_symbols]

# ============================================================================
# EXPERIMENT: The Forgetting Test
# ============================================================================

def run_hippocampal_experiment():
    print("=" * 70)
    print("QSPN v10: The Hippocampal Loop")
    print("Testing Stability-Plasticity without Manual Masking")
    print("=" * 70)
    
    config = Config(max_nodes=128, replay_prob=0.3)
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    
    state = initialize_network(init_key, config)
    n_sym = config.n_symbols
    
    # Task A: Inputs 0-3 -> Outputs 0-3 (Identity)
    # Task B: Inputs 4-7 -> Outputs 4-7 (Identity)
    # Crucially, when training B, we expect A to remain stable 
    # despite getting no external signal for A.
    
    def get_batch(task_id):
        # 0 = Task A, 1 = Task B
        start = 0 if task_id == 0 else 4
        indices = jnp.arange(start, start+4)
        c_idx = indices[state.timestep % 4]
        inp = jax.nn.one_hot(c_idx, n_sym)
        # Target is same as input (Identity map)
        tgt = inp
        return inp, tgt, c_idx

    def evaluate(s):
        # Test Task A
        corr_a = 0
        for i in range(4):
            inp = jax.nn.one_hot(i, n_sym)
            # Load inputs
            vals = s.values.at[:n_sym].set(inp)
            # Settle
            test_s = settle(s._replace(values=vals), jnp.zeros(8), config)
            pred = get_prediction(test_s, config)
            # Check A outputs (0-3)
            p_cls = jnp.argmax(pred[:4])
            if p_cls == i: corr_a += 1
            
        # Test Task B
        corr_b = 0
        for i in range(4):
            inp = jax.nn.one_hot(i+4, n_sym)
            vals = s.values.at[:n_sym].set(inp)
            test_s = settle(s._replace(values=vals), jnp.zeros(8), config)
            pred = get_prediction(test_s, config)
            # Check B outputs (4-7)
            p_cls = jnp.argmax(pred[4:])
            if p_cls == i: corr_b += 1
            
        return corr_a / 4.0, corr_b / 4.0

    print("\nPhase 1: Learning Task A (Inputs 0-3)")
    for i in range(500):
        key, step_key = random.split(key)
        inp, tgt, _ = get_batch(0)
        state = step(state, inp, tgt, step_key, config)
        
    acc_a, acc_b = evaluate(state)
    print(f"  End Phase 1 -> Acc A: {acc_a:.1%}, Acc B: {acc_b:.1%} (B is untrained)")
    print(f"  Network Size: {int(jnp.sum(state.active))} nodes")
    
    print("\nPhase 2: Learning Task B (Inputs 4-7)")
    print("  * Task A is REMOVED from external reality.")
    print("  * Replay buffer should maintain Task A knowledge.")
    
    for i in range(800): # Longer to allow balancing replay
        key, step_key = random.split(key)
        inp, tgt, _ = get_batch(1)
        state = step(state, inp, tgt, step_key, config)
        
        if i % 200 == 0:
            a, b = evaluate(state)
            print(f"    Step {i}: A={a:.1%} B={b:.1%}")
            
    final_a, final_b = evaluate(state)
    print("\nFINAL RESULTS:")
    print(f"  Task A Accuracy: {final_a:.1%}")
    print(f"  Task B Accuracy: {final_b:.1%}")
    print(f"  Final Node Count: {int(jnp.sum(state.active))} (Apoptosis cleaned up unused nodes)")
    print(f"  Core Nodes: {int(jnp.sum(state.is_core))}")

if __name__ == "__main__":
    run_hippocampal_experiment()