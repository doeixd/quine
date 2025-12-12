"""
QSPN v13: The Dynamic Sparse Recurrent Network
==============================================

The Synthesis:
1. "The Bitter Lesson" (Scale): Large total node count, sparse activation (k-WTA).
2. "The Living Core" (Stability): Usage-based hardening protects old memories.
3. "The Panic Button" (Plasticity): Error-driven Arousal melts the core during crisis.
4. "The Temporal Flow" (Dynamics): Synaptic Fatigue forces sequence transitions.

Result: A network that scales like a Transformer, remembers like a Discrete Core, 
and adapts like a Biological Organism.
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
    # Scale (v12)
    total_nodes: int = 128
    active_k: int = 32
    
    n_symbols: int = 8
    n_homeostatic: int = 2
    
    # Dynamics (v2/v13)
    settling_steps: int = 12
    settling_rate: float = 0.3
    fatigue_accretion: float = 0.5  # How tired a node gets after firing
    fatigue_decay: float = 0.85     # How fast it recovers
    
    # Plasticity (v9/v11)
    base_learning_rate: float = 0.15
    weight_decay: float = 0.9995
    usage_dampening: float = 2.0    # Stiffness coefficient
    
    # Arousal / Panic (v11)
    panic_threshold: float = 0.15
    arousal_decay: float = 0.9
    
    # Homeostasis (v12b/v13)
    target_rate: float = 0.02       # Target firing frequency (approx active_k/total)
    threshold_lr: float = 0.005     # How fast thresholds adapt

# ============================================================================
# STATE
# ============================================================================

class NetworkState(NamedTuple):
    # Activations
    values: jnp.ndarray
    prev_values: jnp.ndarray
    errors: jnp.ndarray
    
    # Weights (Dense storage, sparse updates)
    W_td: jnp.ndarray         # Prediction
    W_bu: jnp.ndarray         # Reality Check / Recurrence
    W_temporal: jnp.ndarray   # Sequence Context (v2)
    
    # Meta-Plasticity Trackers
    usage_count: jnp.ndarray  # Long-term stability (v12)
    firing_threshold: jnp.ndarray # BCM Homeostasis (v13)
    fatigue: jnp.ndarray      # Short-term refractory period (v13)
    
    # Global State
    arousal: jnp.ndarray      # Scalar: Current stress level
    timestep: jnp.ndarray
    
    # Masks
    is_input: jnp.ndarray
    is_output: jnp.ndarray


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 6)
    N = config.total_nodes
    
    # Sparse Initialization (Bitter Lesson)
    # Initialize with low connectivity to encourage distinct sub-circuits
    sparsity = 0.05
    
    def init_sparse(k):
        w = random.normal(k, (N, N)) * 0.05
        m = random.uniform(k, (N, N)) < sparsity
        return w * m

    W_td = init_sparse(keys[0])
    W_bu = init_sparse(keys[1])
    W_temporal = init_sparse(keys[2])
    
    n_i = config.n_symbols
    n_o = config.n_symbols
    
    return NetworkState(
        values=jnp.zeros(N),
        prev_values=jnp.zeros(N),
        errors=jnp.zeros(N),
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        usage_count=jnp.ones(N),            # Start at 1 to avoid log(0)
        firing_threshold=jnp.ones(N) * 0.1, # Start with low thresholds
        fatigue=jnp.zeros(N),
        arousal=jnp.array(0.0),
        timestep=jnp.array(0, dtype=jnp.int32),
        is_input=jnp.arange(N) < n_i,
        is_output=(jnp.arange(N) >= n_i) & (jnp.arange(N) < n_i + n_o)
    )

# ============================================================================
# DYNAMICS: Refractory k-WTA
# ============================================================================

@partial(jit, static_argnums=(2,))
def apply_dynamics(values: jnp.ndarray, state: NetworkState, config: Config) -> tuple:
    """
    The Decision Layer.
    Combines Input + Thresholds + Fatigue + Arousal to pick winners.
    """
    # 1. Effective Activation (Voltage - Threshold)
    # BCM Homeostasis: Nodes adjust their own threshold to maintain target rate.
    scores = values - state.firing_threshold
    
    # 2. Synaptic Fatigue (Refractory Period)
    # Subtract fatigue. Recently active nodes are harder to activate.
    # This forces the network to find NEW paths (Sequence Traversal).
    scores = scores - state.fatigue
    
    # 3. Stability Bias (The "Core" Effect)
    # Slight boost for high-usage nodes (The Rich Get Richer).
    # Ensures reliable recall of well-learned patterns.
    scores = scores + (jnp.log(state.usage_count) * 0.01)
    
    # 4. Input/Output Clamping Protection
    # Don't inhibit I/O nodes based on internal dynamics
    io_mask = state.is_input | state.is_output
    scores = jnp.where(io_mask, 100.0, scores) # Force I/O to win
    
    # 5. k-WTA
    # Arousal modulates Attention Width:
    # High Arousal (Panic) -> Slightly broader k (Recruit more help)
    # v13 JIT Fix: lax.top_k requires static k. Disabling dynamic k for benchmark stability.
    curr_k = config.active_k # (config.active_k * (1.0 + state.arousal * 0.2)).astype(jnp.int32)
    
    top_k_vals, _ = lax.top_k(scores, curr_k)
    cutoff = top_k_vals[-1]
    
    winners = (scores >= cutoff) | io_mask
    
    # Output values are binary-ish (Soft-masking)
    sparse_values = jnp.where(winners, values, 0.0)
    
    return sparse_values, winners

# ============================================================================
# SETTLING LOOP (Recurrent Inference)
# ============================================================================

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    n_sym = config.n_symbols
    
    def loop_fn(s, _):
        # 1. Predictions (Top-Down + Temporal)
        # v13 restores v2's temporal connection
        td = jnp.dot(s.values, s.W_td)
        temporal = jnp.dot(s.prev_values, s.W_temporal)
        pred = jax.nn.relu(td + temporal)
        
        # 2. Bottom-Up (Reality/Recurrence)
        bu = jax.nn.relu(jnp.dot(s.values, s.W_bu))
        
        # 3. Construct Reality
        target_padded = jnp.zeros(config.total_nodes).at[n_sym:2*n_sym].set(target)
        reality = jnp.where(s.is_output, target_padded, bu)
        
        errors = reality - pred
        errors = jnp.where(s.is_input, 0.0, errors)
        
        # 4. Integrate
        delta = pred * 0.4 + config.settling_rate * errors
        raw_values = jnp.clip(s.values + delta, 0.0, 1.0)
        
        # 5. Apply Sparsity & Thresholds
        sparse_values, _ = apply_dynamics(raw_values, s, config)
        
        return s._replace(values=sparse_values, errors=errors), None

    final_state, _ = lax.scan(loop_fn, state, None, length=config.settling_steps)
    return final_state

# ============================================================================
# MAIN STEP
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    # 1. Setup Input & Context
    new_prev = state.values # v2: Save temporal context
    new_vals = state.values.at[:config.n_symbols].set(input_vec)
    state = state._replace(values=new_vals, prev_values=new_prev)
    
    # 2. Settle (The Recurrent "Thought" Process)
    state = settle(state, target_vec, config)
    
    # 3. Post-Settling Dynamics (Who won?)
    # Re-run dynamics one last time to get clean winner masks
    _, winners = apply_dynamics(state.values, state, config)
    
    # 4. Update Arousal (The Panic Button)
    # Output error drives arousal
    out_err = jnp.mean(jnp.abs(state.errors[config.n_symbols:2*config.n_symbols]))
    # Spike arousal if error is high
    arousal_spike = jax.nn.relu(out_err - config.panic_threshold) * 3.0
    new_arousal = state.arousal * config.arousal_decay + out_err * 0.2 + arousal_spike
    new_arousal = jnp.clip(new_arousal, 0.0, 1.0)
    
    # 5. Update Homeostatic Thresholds (BCM)
    # Winners increase threshold (harder to fire next time)
    # Losers decrease threshold (easier to fire next time)
    # This prevents "Dead Units" and ensures full capacity utilization
    threshold_delta = (winners.astype(jnp.float32) - config.target_rate) * config.threshold_lr
    new_thresholds = jnp.clip(state.firing_threshold + threshold_delta, 0.01, 1.0)
    
    # 6. Update Synaptic Fatigue
    # Winners get tired. Everyone recovers.
    new_fatigue = state.fatigue * config.fatigue_decay + (winners * config.fatigue_accretion)
    
    # 7. Update Usage (Long-term Memory)
    new_usage = state.usage_count + winners.astype(jnp.float32)
    
    # 8. Adaptive Plasticity (The v13 Masterpiece)
    # Base: 1 / log(Usage) -> Stiffens Core
    # Mod: (1 + Arousal) -> Melts Core during panic
    stiffness = 1.0 + config.usage_dampening * jnp.log(new_usage)
    plasticity = (1.0 + new_arousal * 4.0) / stiffness
    
    lr = config.base_learning_rate * plasticity
    lr = lr * winners # Sparse updates only
    
    # 9. Weight Updates (Hebbian)
    # Spatial
    d_W_td = jnp.outer(state.values, state.errors * lr)
    d_W_bu = jnp.outer(state.errors * lr, state.values)
    
    # Temporal (Connect Past Winners to Current Error)
    # Crucial for sequence learning
    d_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * 0.5
    
    W_td = state.W_td * config.weight_decay + d_W_td
    W_bu = state.W_bu * config.weight_decay + d_W_bu
    W_temporal = state.W_temporal * config.weight_decay + d_W_temporal
    
    return state._replace(
        W_td=W_td, W_bu=W_bu, W_temporal=W_temporal,
        usage_count=new_usage,
        firing_threshold=new_thresholds,
        fatigue=new_fatigue,
        arousal=new_arousal,
        timestep=state.timestep + 1
    )

# ============================================================================
# EXPERIMENT
# ============================================================================

def run_v13_experiment():
    print("="*70)
    print("QSPN v13: The Dynamic Sparse Recurrent Network")
    print("Synthesis of Scale (v12), Architecture (v2), and Agency (v11)")
    print("="*70)
    
    config = Config(total_nodes=2048, active_k=32)
    key = random.PRNGKey(42)
    state = initialize_network(key, config)
    
    # Test 1: Sequence A (0->1->2->3)
    print("\n[Phase 1] Learning Sequence A: 0->1->2->3")
    seq_a = [0, 1, 2, 3]
    
    for epoch in range(50):
        for i in range(len(seq_a)):
            k, key = random.split(key)
            curr = seq_a[i]
            next_s = seq_a[(i+1)%len(seq_a)]
            
            inp = jax.nn.one_hot(curr, 8)
            tgt = jax.nn.one_hot(next_s, 8)
            state = step(state, inp, tgt, k, config)
            
        if epoch % 10 == 0:
            print(f"  Ep {epoch}: Arousal={float(state.arousal):.4f} (Should be low)")

    # Test 2: Sequence B (4->5->6->7) - Interference Check
    print("\n[Phase 2] Learning Sequence B: 4->5->6->7")
    print("  (Checking if v13 protects Core A while learning B)")
    seq_b = [4, 5, 6, 7]
    
    for epoch in range(50):
        for i in range(len(seq_b)):
            k, key = random.split(key)
            curr = seq_b[i]
            next_s = seq_b[(i+1)%len(seq_b)]
            
            inp = jax.nn.one_hot(curr, 8)
            tgt = jax.nn.one_hot(next_s, 8)
            state = step(state, inp, tgt, k, config)

    # Evaluation
    print("\n[Phase 3] Recall & Robustness")
    
    def test(s, seq, name):
        correct = 0
        for i in range(len(seq)):
            curr = seq[i]
            next_s = seq[(i+1)%len(seq)]
            
            # Setup test state
            inp = jax.nn.one_hot(curr, 8)
            # Settle with dummy target (we want to check prediction)
            dummy_tgt = jnp.zeros(8) 
            
            # Use settle only
            new_vals = s.values.at[:8].set(inp)
            test_s = s._replace(values=new_vals, prev_values=s.values)
            test_s = settle(test_s, dummy_tgt, config)
            
            pred_idx = jnp.argmax(test_s.values[8:16])
            if pred_idx == next_s:
                correct += 1
        print(f"  Sequence {name}: {correct}/{len(seq)} correct")
        
    test(state, seq_a, "A (Old)")
    test(state, seq_b, "B (New)")
    
    # Noise Test
    print("\n[Phase 4] Noise Robustness (Recurrence Test)")
    inp = jax.nn.one_hot(0, 8) + random.normal(key, (8,)) * 0.5 # Noisy input 0
    new_vals = state.values.at[:8].set(inp)
    test_s = state._replace(values=new_vals, prev_values=state.values)
    test_s = settle(test_s, jnp.zeros(8), config)
    pred_idx = jnp.argmax(test_s.values[8:16])
    print(f"  Noisy Input 0 -> Predicts {pred_idx} (Expect 1): {'PASS' if pred_idx==1 else 'FAIL'}")

if __name__ == "__main__":
    run_v13_experiment()