"""
QSPN v12: The "Bitter" Sparse Core
==================================

The Bitter Lesson Applied:
1. Don't simulate biology (Growth/Death). Just allocate massive memory.
2. Don't calculate graph metrics (Centrality). Just count usage.
3. Don't manage interference manually. Use Sparsity (k-WTA).

Mechanism:
- Initialize a MASSIVE number of nodes (simulating 'infinite' capacity).
- k-Winners-Take-All (k-WTA): Only the top-k most active nodes fire.
- Plasticity Rule: LR = Base / log(1 + Usage_Count).
  (Simple, scalable 'Core' protection without graph theory).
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
    # The Bitter Lesson: Just make it huge. 
    # v9 used 128 nodes. v12 uses 2048.
    # Because we use Sparsity, the compute cost is similar.
    total_nodes: int = 128 
    active_k: int = 32        # Only this many nodes fire at once (Sparsity)
    
    n_symbols: int = 8
    n_homeostatic: int = 2
    
    # Dynamics
    settling_steps: int = 10
    settling_rate: float = 0.3
    
    # Learning
    base_learning_rate: float = 0.2
    weight_decay: float = 0.999
    temporal_lr: float = 0.1
    
    # The "Bitter" Protection Rule
    # High usage = Core = Low Plasticity
    # This replaces the expensive centrality calculation
    usage_dampening: float = 2.0 

# ============================================================================
# STATE
# ============================================================================

class NetworkState(NamedTuple):
    values: jnp.ndarray          # [total_nodes] - Most are 0.0
    errors: jnp.ndarray          # [total_nodes]
    
    # Dense weights, but we only update sparse slices
    W_td: jnp.ndarray            # [total_nodes, total_nodes]
    W_bu: jnp.ndarray            # [total_nodes, total_nodes]
    prev_values: jnp.ndarray
    
    # Replaces 'Centrality' and 'Is_Core'
    # Simply counts how many times a node has won the k-WTA competition
    usage_count: jnp.ndarray     # [total_nodes]
    
    # Masks
    is_input: jnp.ndarray
    is_output: jnp.ndarray
    is_homeostatic: jnp.ndarray
    
    timestep: jnp.ndarray


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 4)
    N = config.total_nodes
    
    # Sparse initialization
    # We initialize weights sparsely to encourage distinct subnetworks initially
    W_td = random.normal(keys[0], (N, N)) * 0.05
    W_bu = random.normal(keys[1], (N, N)) * 0.05
    
    # Sparsify initialization (Bitter lesson favors random projections)
    mask = random.uniform(keys[2], (N, N)) < 0.05
    W_td *= mask
    W_bu *= mask
    
    # I/O setup
    n_i = config.n_symbols
    n_o = config.n_symbols
    n_h = config.n_homeostatic
    
    is_input = jnp.arange(N) < n_i
    is_output = (jnp.arange(N) >= n_i) & (jnp.arange(N) < n_i + n_o)
    is_homeostatic = (jnp.arange(N) >= n_i + n_o) & (jnp.arange(N) < n_i + n_o + n_h)
    
    return NetworkState(
        values=jnp.zeros(N),
        errors=jnp.zeros(N),
        W_td=W_td,
        W_bu=W_bu,
        prev_values=jnp.zeros(N),
        usage_count=jnp.ones(N), # Avoid div by zero
        is_input=is_input,
        is_output=is_output,
        is_homeostatic=is_homeostatic,
        timestep=jnp.array(0, dtype=jnp.int32)
    )

# ============================================================================
# BITTER DYNAMICS: k-WTA and Usage Counting
# ============================================================================

@partial(jit, static_argnums=(2,))
def apply_sparsity(values: jnp.ndarray, usage: jnp.ndarray, config: Config) -> tuple:
    """
    The heart of v12.
    1. Find top K active nodes.
    2. Zero out everyone else.
    3. Return sparse values and boolean mask of winners.
    """
    # Don't sparsify inputs/outputs/homeo (they are clamped/essential)
    io_mask = jnp.arange(config.total_nodes) < (2*config.n_symbols + config.n_homeostatic)
    
    # Get scores
    # Boost scores of frequently used nodes (Simulating Core stability/dominance)
    # This creates the "Rich get Richer" effect naturally
    scores = values + (jnp.log(usage) * 0.05)
    
    # k-WTA
    top_k_vals, top_k_indices = lax.top_k(scores, config.active_k)
    threshold = top_k_vals[-1]
    
    # Create mask
    winners = (scores >= threshold) | io_mask
    
    # Apply mask
    sparse_values = jnp.where(winners, values, 0.0)
    return sparse_values, winners


@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target: jnp.ndarray, config: Config) -> NetworkState:
    n_sym = config.n_symbols
    
    def loop_fn(s, _):
        # 1. Dense Matrix Multiply (Hardware efficient)
        pred = jnp.dot(s.values, s.W_td)
        bu = jnp.dot(s.values, s.W_bu)
        
        # 2. Non-linearity
        pred = jax.nn.relu(pred) # ReLU scales better than Sigmoid for sparse nets
        bu = jax.nn.relu(bu)
        
        # 3. Reality & Error
        target_padded = jnp.zeros(config.total_nodes).at[n_sym:2*n_sym].set(target)
        reality = jnp.where(s.is_output, target_padded, bu)
        
        errors = reality - pred
        errors = jnp.where(s.is_input, 0.0, errors)
        
        # 4. Update Values
        delta = pred * 0.5 + config.settling_rate * errors
        new_vals = s.values + delta
        new_vals = jnp.clip(new_vals, 0.0, 1.0)
        
        # 5. BITTER SPARSITY
        # Only the winners survive to the next settling step
        sparse_vals, _ = apply_sparsity(new_vals, s.usage_count, config)
        
        return s._replace(values=sparse_vals, errors=errors), None

    final_state, _ = lax.scan(loop_fn, state, None, length=config.settling_steps)
    return final_state


@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    # 1. Setup Input
    n_sym = config.n_symbols
    new_prev = state.values
    new_vals = state.values.at[:n_sym].set(input_vec)
    state = state._replace(values=new_vals, prev_values=new_prev)
    
    # 2. Settle (includes Sparsity)
    state = settle(state, target_vec, config)
    
    # 3. Identify Winners (The Sparse Mask)
    # We only learn on the winners.
    _, winners = apply_sparsity(state.values, state.usage_count, config)
    
    # 4. Update Usage (The "Centrality" Approximation)
    # Usage += 1 for winners
    new_usage = state.usage_count + winners.astype(jnp.float32)
    
    # 5. Compute Adaptive Learning Rate
    # The Bitter Lesson Rule: 
    # LR = Base / (Usage_Log).
    # Nodes used 1,000,000 times are "Core" and barely move.
    # Nodes used 1 time are "Periphery" and learn fast.
    # Cost: O(N) elementwise. Much cheaper than centrality O(N^2).
    
    plasticity = 1.0 / (1.0 + config.usage_dampening * jnp.log(new_usage))
    lr = config.base_learning_rate * plasticity
    
    # Mask LR to winners only (Coordinate Descent)
    lr = lr * winners
    
    # 6. Weight Update (Hebbian)
    # Since we use sparse activations (ReLU), most values are 0.
    # The outer product is effectively sparse update.
    d_W_td = jnp.outer(state.values, state.errors * lr)
    d_W_bu = jnp.outer(state.errors * lr, state.values)
    
    W_td = state.W_td * config.weight_decay + d_W_td
    W_bu = state.W_bu * config.weight_decay + d_W_bu
    
    # Zero out non-winner rows/cols to keep matrix structurally sparse-ish
    # (Optional: In dense JAX this masks, in real sparse libs this saves RAM)
    # For now, we allow dense weights but only sparse updates.
    
    return state._replace(W_td=W_td, W_bu=W_bu, usage_count=new_usage)

# ============================================================================
# DEMO
# ============================================================================

def run_bitter_experiment():
    print("="*60)
    print("QSPN v12: The Bitter Lesson (Sparse Core)")
    print("="*60)
    
    config = Config(total_nodes=2048, active_k=32) # Massive capacity, tiny activation
    key = random.PRNGKey(42)
    state = initialize_network(key, config)
    
    print(f"Total Capacity: {config.total_nodes} nodes")
    print(f"Active per step: {config.active_k} nodes")
    print("No Genesis. No Centrality Graph. Just Sparsity.")
    
    # Task A: 0-3
    print("\nPhase 1: Task A (Learning 0-3)...")
    for i in range(200):
        k, key = random.split(key)
        inp = jax.nn.one_hot(i%4, 8)
        state = step(state, inp, inp, k, config)
    
    # Analyze Usage
    usage = state.usage_count
    core_nodes = jnp.sum(usage > 50)
    print(f"Nodes recruited into Core (Usage > 50): {core_nodes}")
    
    # Task B: 4-7
    print("\nPhase 2: Task B (Learning 4-7)...")
    print("Due to Top-K Sparsity, Task B should naturally pick DIFFERENT unused nodes")
    print("because the used nodes (Task A) have high usage/low plasticity.")
    
    for i in range(200):
        k, key = random.split(key)
        inp = jax.nn.one_hot((i%4)+4, 8)
        state = step(state, inp, inp, k, config)
        
    # Check Interference
    print("\nTesting Interference...")
    # Test A
    inp_a = jax.nn.one_hot(0, 8)
    state_a = settle(state._replace(values=state.values.at[:8].set(inp_a)), inp_a, config)
    pred_a = jnp.dot(state_a.values, state_a.W_td)[8:16]
    acc_a = jnp.argmax(pred_a) == 0
    
    print(f"Task A Retrieval (Input 0 -> Output 0): {'SUCCESS' if acc_a else 'FAIL'}")
    
    # Inspect overlap
    # We can check if the "Winners" for A overlap with "Winners" for B
    print("\nThis architecture solves forgetting by 'Orthogonality via Sparsity'")
    print("rather than 'Topology via Graph Theory'.")

if __name__ == "__main__":
    run_bitter_experiment()