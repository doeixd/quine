"""
QSPN v13b: The Columnar Recurrent Network (Optimized)
=====================================================

Optimization Strategy:
----------------------
Instead of one monolithic 2048x2048 matrix (O(N^2)), we split the brain 
into 'n_columns' independent reservoirs (Cortical Columns).

We use `jax.vmap` to process these columns in parallel.
- v13 Cost: 2048^2 = ~4.2M ops
- v13b Cost: 8 * (256^2) = ~0.5M ops
-> ~8x Speedup with same capacity.

Communication:
--------------
Columns are internally dense but laterally sparse. They synchronize via:
1. Shared Inputs (Broadcast)
2. Summed Outputs (Consensus)
3. Arousal (Global Modulator)
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax, vmap
from typing import NamedTuple
from functools import partial

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config(NamedTuple):
    # Architecture: 8 Columns of 256 nodes = 2048 Total Nodes
    n_columns: int = 8
    nodes_per_col: int = 16
    
    # Local Sparsity: Top-4 winners per column = 32 Total Winners (Same as v13)
    active_k_per_col: int = 4 
    
    n_symbols: int = 8
    n_homeostatic: int = 2
    
    # Dynamics (Faster settling due to smaller matrices)
    settling_steps: int = 8  # Reduced from 12
    settling_rate: float = 0.35
    fatigue_accretion: float = 0.5
    fatigue_decay: float = 0.85
    
    # Plasticity
    base_learning_rate: float = 0.15
    weight_decay: float = 0.9995
    usage_dampening: float = 2.0
    
    # Arousal
    panic_threshold: float = 0.15
    arousal_decay: float = 0.9
    
    # Homeostasis
    target_rate: float = 0.02
    threshold_lr: float = 0.005


# ============================================================================
# STATE (Vectorized)
# ============================================================================

class NetworkState(NamedTuple):
    # Shapes are now [n_columns, nodes_per_col]
    values: jnp.ndarray
    prev_values: jnp.ndarray
    errors: jnp.ndarray
    
    # Weights are [n_columns, nodes_per_col, nodes_per_col]
    # We vmap over the first dimension
    W_td: jnp.ndarray
    W_bu: jnp.ndarray
    W_temporal: jnp.ndarray
    
    # Meta-Plasticity [n_columns, nodes_per_col]
    usage_count: jnp.ndarray
    firing_threshold: jnp.ndarray
    fatigue: jnp.ndarray
    
    # Global scalars
    arousal: jnp.ndarray
    timestep: jnp.ndarray
    
    # Masks [nodes_per_col] (Shared across columns logic)
    # Note: Inputs/Outputs are mapped to the first N nodes of EVERY column 
    # for simplicity (Redundant Representation), or split. 
    # Here: We Broadcast inputs to ALL columns.
    is_input: jnp.ndarray
    is_output: jnp.ndarray


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 4)
    C = config.n_columns
    N = config.nodes_per_col
    
    # Vectorized Initialization helper
    def init_col(k):
        # Sparse init per column
        w = random.normal(k, (N, N)) * 0.05
        m = random.uniform(k, (N, N)) < 0.1 # 10% density inside column
        return w * m

    # Generate keys for each column
    keys_td = random.split(keys[0], C)
    keys_bu = random.split(keys[1], C)
    keys_temp = random.split(keys[2], C)
    
    # vmap initialization
    W_td = vmap(init_col)(keys_td)
    W_bu = vmap(init_col)(keys_bu)
    W_temporal = vmap(init_col)(keys_temp)
    
    # I/O Definition:
    # First n_sym nodes in EACH column act as input receptors
    # Next n_sym nodes act as output voters
    is_input = jnp.arange(N) < config.n_symbols
    is_output = (jnp.arange(N) >= config.n_symbols) & (jnp.arange(N) < 2*config.n_symbols)
    
    return NetworkState(
        values=jnp.zeros((C, N)),
        prev_values=jnp.zeros((C, N)),
        errors=jnp.zeros((C, N)),
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        usage_count=jnp.ones((C, N)),
        firing_threshold=jnp.ones((C, N)) * 0.1,
        fatigue=jnp.zeros((C, N)),
        arousal=jnp.array(0.0),
        timestep=jnp.array(0, dtype=jnp.int32),
        is_input=is_input,
        is_output=is_output
    )

# ============================================================================
# COLUMNAR DYNAMICS (Vectorized)
# ============================================================================

# This function processes ONE column. We will vmap it later.
def column_dynamics(values, usage, threshold, fatigue, arousal, is_io, config):
    """
    Local k-WTA logic for a single column.
    """
    # 1. Effective Score
    scores = values - threshold - fatigue
    
    # 2. Stability Bias
    scores = scores + (jnp.log(usage) * 0.01)
    
    # 3. I/O Protection (Force IO nodes to win if active)
    scores = jnp.where(is_io, 100.0, scores)
    
    # 4. Local k-WTA
    # Arousal increases k slightly
    # v13b JIT Fix: lax.top_k requires static k. Disabling dynamic k for benchmark stability.
    curr_k = config.active_k_per_col # (config.active_k_per_col * (1.0 + arousal * 0.2)).astype(jnp.int32)
    
    top_k_vals, _ = lax.top_k(scores, curr_k)
    cutoff = top_k_vals[-1]
    
    winners = (scores >= cutoff) | is_io
    sparse_values = jnp.where(winners, values, 0.0)
    
    return sparse_values, winners

# This function settles ONE column.
def column_settle_step(vals, prev_vals, W_td, W_bu, W_temp, target_padded, 
                       usage, thresh, fatigue, arousal, is_in, is_out, config):
    
    # 1. Prediction (Intra-column + Temporal)
    td = jnp.dot(vals, W_td)
    temporal = jnp.dot(prev_vals, W_temp)
    pred = jax.nn.relu(td + temporal)
    
    # 2. Bottom-Up (Reality)
    bu = jax.nn.relu(jnp.dot(vals, W_bu))
    
    # 3. Reality Construct (Consensus)
    # In v13b, 'target_padded' is the GLOBAL consensus passed into the column
    reality = jnp.where(is_out, target_padded, bu)
    
    # 4. Error
    errors = reality - pred
    errors = jnp.where(is_in, 0.0, errors)
    
    # 5. Integrate
    delta = pred * 0.4 + config.settling_rate * errors
    raw_vals = jnp.clip(vals + delta, 0.0, 1.0)
    
    # 6. Apply Dynamics
    sparse_vals, _ = column_dynamics(raw_vals, usage, thresh, fatigue, arousal, is_in | is_out, config)
    
    return sparse_vals, errors

# ============================================================================
# SETTLING LOOP
# ============================================================================

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target_vec: jnp.ndarray, config: Config) -> NetworkState:
    
    # Prepare global target (broadcast to columns)
    # The target is only relevant for the output slots
    target_padded = jnp.zeros(config.nodes_per_col)
    target_padded = target_padded.at[config.n_symbols:2*config.n_symbols].set(target_vec)
    
    # VMAP the settle step!
    # This runs all columns in parallel
    v_step = vmap(partial(column_settle_step, config=config), 
                  in_axes=(0, 0, 0, 0, 0, None, 0, 0, 0, None, None, None))
    
    def loop_fn(s, _):
        # s.values is [C, N]
        # target_padded is [N] (Broadcasts automatically in vmap if we align axes)
        
        new_vals, new_errs = v_step(
            s.values, s.prev_values, s.W_td, s.W_bu, s.W_temporal,
            target_padded,
            s.usage_count, s.firing_threshold, s.fatigue, s.arousal,
            s.is_input, s.is_output
        )
        
        return s._replace(values=new_vals, errors=new_errs), None

    final_state, _ = lax.scan(loop_fn, state, None, length=config.settling_steps)
    return final_state

# ============================================================================
# MAIN STEP (Vectorized)
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    # 1. Setup Input (Broadcast to all columns)
    # We set the input nodes in ALL columns to the input vector
    new_prev = state.values
    new_vals = state.values
    
    # Use broadcasting to update [:, 0:n_sym]
    # new_vals[:, :n_sym] = input_vec
    new_vals = new_vals.at[:, :config.n_symbols].set(input_vec)
    
    state = state._replace(values=new_vals, prev_values=new_prev)
    
    # 2. Settle (Parallel Columns)
    state = settle(state, target_vec, config)
    
    # 3. Compute Winners & Consensus
    # We need to know global arousal based on average error
    # Error shape: [C, N]. We only care about output slots
    out_errs = state.errors[:, config.n_symbols:2*config.n_symbols]
    avg_out_err = jnp.mean(jnp.abs(out_errs)) # Scalar mean
    
    # 4. Update Arousal
    arousal_spike = jax.nn.relu(avg_out_err - config.panic_threshold) * 3.0
    new_arousal = state.arousal * config.arousal_decay + avg_out_err * 0.2 + arousal_spike
    new_arousal = jnp.clip(new_arousal, 0.0, 1.0)
    
    # 5. Re-run dynamics to get winner masks (VMAP)
    v_dyn = vmap(partial(column_dynamics, config=config), in_axes=(0,0,0,0,None,None))
    # Note: is_io is [N], broadcast to [C, N]
    io_mask = state.is_input | state.is_output
    _, winners = v_dyn(state.values, state.usage_count, state.firing_threshold, 
                       state.fatigue, new_arousal, io_mask)
    
    # 6. Update Meta-Parameters (Vectorized math)
    # Thresholds
    threshold_delta = (winners.astype(jnp.float32) - config.target_rate) * config.threshold_lr
    new_thresh = jnp.clip(state.firing_threshold + threshold_delta, 0.01, 1.0)
    
    # Fatigue
    new_fatigue = state.fatigue * config.fatigue_decay + (winners * config.fatigue_accretion)
    
    # Usage
    new_usage = state.usage_count + winners.astype(jnp.float32)
    
    # 7. Plasticity
    stiffness = 1.0 + config.usage_dampening * jnp.log(new_usage)
    plasticity = (1.0 + new_arousal * 4.0) / stiffness
    lr = config.base_learning_rate * plasticity * winners
    
    # 8. Weight Updates (Vectorized Outer Product)
    # We want to do this for each column:
    # dW = outer(vals[c], errs[c] * lr[c])
    
    def update_weights_col(vals, errs, lrate, w_td, w_bu, w_temp, p_vals):
        d_td = jnp.outer(vals, errs * lrate)
        d_bu = jnp.outer(errs * lrate, vals)
        d_temp = jnp.outer(p_vals, errs * lrate) * 0.5
        
        nw_td = w_td * config.weight_decay + d_td
        nw_bu = w_bu * config.weight_decay + d_bu
        nw_temp = w_temp * config.weight_decay + d_temp
        return nw_td, nw_bu, nw_temp

    v_update = vmap(update_weights_col)
    
    W_td, W_bu, W_temporal = v_update(
        state.values, state.errors, lr, 
        state.W_td, state.W_bu, state.W_temporal, state.prev_values
    )
    
    return state._replace(
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        usage_count=new_usage, firing_threshold=new_thresh,
        fatigue=new_fatigue, arousal=new_arousal,
        timestep=state.timestep + 1
    )

# ============================================================================
# CONSENSUS & PREDICTION
# ============================================================================

@partial(jit, static_argnums=(1,))
def get_consensus_prediction(state: NetworkState, config: Config):
    """
    Aggregation: Each column votes on the output.
    We take the mean activation across all columns for the output nodes.
    """
    # values shape: [C, N]
    # We want output slice: [C, n_sym:2*n_sym]
    raw_votes = state.values[:, config.n_symbols:2*config.n_symbols]
    
    # Sum votes
    consensus = jnp.mean(raw_votes, axis=0)
    return consensus

# ============================================================================
# EXPERIMENT
# ============================================================================

def run_v13b_experiment():
    print("="*70)
    print("QSPN v13b: The Columnar Recurrent Network")
    print("Speed Optimization via Cortical Columns (VMAP)")
    print("="*70)
    
    config = Config(n_columns=8, nodes_per_col=256) # 2048 Total
    key = random.PRNGKey(42)
    state = initialize_network(key, config)
    
    print(f"Structure: {config.n_columns} Columns x {config.nodes_per_col} Nodes")
    print(f"Parallel processing enabled via jax.vmap")
    
    # Learning Test
    seq = [0, 1, 2, 3]
    print("\nLearning Sequence: 0->1->2->3")
    
    import time
    t0 = time.time()
    
    for epoch in range(50):
        for i in range(len(seq)):
            k, key = random.split(key)
            inp = jax.nn.one_hot(seq[i], 8)
            tgt = jax.nn.one_hot(seq[(i+1)%4], 8)
            state = step(state, inp, tgt, k, config)
            
    t1 = time.time()
    print(f"Training Time (50 epochs): {t1-t0:.4f}s")
    
    # Verify Consensus
    print("\nTesting Consensus Prediction:")
    correct = 0
    for i in range(len(seq)):
        inp = jax.nn.one_hot(seq[i], 8)
        # Dummy settle
        new_vals = state.values.at[:, :8].set(inp)
        test_s = state._replace(values=new_vals, prev_values=state.values)
        test_s = settle(test_s, jnp.zeros(8), config)
        
        pred = get_consensus_prediction(test_s, config)
        pred_idx = jnp.argmax(pred)
        
        print(f"  Input {seq[i]} -> Output {pred_idx} (Expect {seq[(i+1)%4]})")
        if pred_idx == seq[(i+1)%4]: correct += 1
        
    print(f"Accuracy: {correct/4:.1%}")

if __name__ == "__main__":
    run_v13b_experiment()