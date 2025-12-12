"""
QSPN v6: Context-Dependent Routing
==================================

Key insight: Patterns A and B use different INPUT symbols (0-3 vs 4-7).
The network should be able to learn both if we route through different paths.

Approach: 
1. Input symbols naturally activate different input nodes
2. Those input nodes connect to different internal nodes
3. Internal nodes develop specialization for their input domain

The problem might be that internal nodes are too densely connected,
so ALL internals get updated for ALL patterns.

Solution: Sparse connectivity + stronger input→internal coupling
"""

import jax
import jax.numpy as jnp
from jax import random, jit
from functools import partial
import matplotlib.pyplot as plt

from qspn_v2 import Config, NetworkState, settle, get_output_predictions


@partial(jit, static_argnums=(1,))
def initialize_sparse_network(key: jnp.ndarray, config: Config) -> NetworkState:
    """
    Initialize network with SPARSE internal connectivity.
    This encourages modular structure.
    """
    keys = random.split(key, 10)
    
    max_n = config.max_nodes
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    n_c = config.n_initial_core
    
    input_end = n_sym
    output_end = 2 * n_sym
    homeo_end = output_end + n_h
    core_end = homeo_end + n_c
    
    # Standard arrays
    values = jnp.zeros(max_n)
    errors = jnp.zeros(max_n)
    prev_values = jnp.zeros(max_n)
    active = jnp.arange(max_n) < core_end
    
    is_input = jnp.arange(max_n) < input_end
    is_output = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    is_homeostatic = (jnp.arange(max_n) >= output_end) & (jnp.arange(max_n) < homeo_end)
    
    # SPARSE weights - much lower connectivity
    sparsity = 0.3  # Only 30% of possible connections exist
    sparse_mask = random.uniform(keys[0], (max_n, max_n)) < sparsity
    
    W_td = random.normal(keys[1], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_bu = random.normal(keys[2], (max_n, max_n)) * config.init_weight_scale * 0.5
    W_temporal = random.normal(keys[3], (max_n, max_n)) * config.init_weight_scale * 0.3
    
    W_td = W_td * sparse_mask
    W_bu = W_bu * sparse_mask
    W_temporal = W_temporal * sparse_mask
    
    # STRONG, DEDICATED input→internal connections
    # Each input connects to a few specific internals
    input_mask = jnp.arange(max_n) < input_end
    core_mask = (jnp.arange(max_n) >= homeo_end) & (jnp.arange(max_n) < core_end)
    
    # Create structured input→core: each input connects to specific cores
    n_cores = core_end - homeo_end
    for i in range(n_sym):
        # Input i connects strongly to cores i*n_cores//n_sym to (i+1)*n_cores//n_sym
        core_start = homeo_end + (i * n_cores) // n_sym
        core_end_i = homeo_end + ((i + 1) * n_cores) // n_sym
        
        input_to_dedicated = jnp.zeros((max_n, max_n))
        input_to_dedicated = input_to_dedicated.at[i, core_start:core_end_i].set(
            random.normal(keys[4+i % 6], (core_end_i - core_start,)) * 0.5
        )
        W_td = W_td + input_to_dedicated
    
    # Internal→output: each core connects to corresponding outputs
    output_mask = (jnp.arange(max_n) >= input_end) & (jnp.arange(max_n) < output_end)
    for i in range(n_sym):
        core_start = homeo_end + (i * n_cores) // n_sym
        core_end_i = homeo_end + ((i + 1) * n_cores) // n_sym
        
        for c in range(core_start, core_end_i):
            # This core connects to output i
            output_idx = input_end + i
            W_td = W_td.at[c, output_idx].set(random.normal(keys[(c % 6)], ()) * 0.4)
    
    # Active mask
    active_mask = active[:, None] & active[None, :]
    W_td = jnp.where(active_mask, W_td, 0.0)
    W_bu = jnp.where(active_mask, W_bu, 0.0)
    W_temporal = jnp.where(active_mask, W_temporal, 0.0)
    
    # No self-connections
    diag_mask = ~jnp.eye(max_n, dtype=bool)
    W_td = W_td * diag_mask
    W_bu = W_bu * diag_mask
    
    # Centrality
    internal_mask = active & ~is_input & ~is_output & ~is_homeostatic
    internal_weights = W_td * internal_mask[:, None]
    centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    centrality = jnp.where(is_homeostatic, 1e6, centrality)
    
    # Tracking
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
        genesis_count=jnp.array(0, dtype=jnp.int32),
    )


def run_sparse_routing_experiment():
    """Test if sparse, specialized routing helps with continual learning."""
    
    print("=" * 70)
    print("SPARSE ROUTING FOR CONTINUAL LEARNING")
    print("=" * 70)
    
    key = random.PRNGKey(42)
    
    config = Config(
        max_nodes=64,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=16,  # More cores for modularity
        settling_steps=20,  # More settling for sparse nets
        base_learning_rate=0.15,
        weight_decay=0.9995,
    )
    
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = config.n_symbols
    
    def train_phase(key, state, pattern, n_steps, lr_type="quinean"):
        for i in range(n_steps):
            pos = i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            # Clamp
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            state = state._replace(values=new_values, prev_values=state.values)
            
            # Settle
            state = settle(state, target, config)
            
            # LR based on type
            if lr_type == "quinean":
                lr = config.base_learning_rate / (1.0 + state.centrality * 0.8)
            else:
                lr = jnp.ones(config.max_nodes) * config.base_learning_rate
            
            lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr) * state.active
            
            # LOCALITY: Only update weights for ACTIVATED nodes
            # Nodes with low activation don't get updated
            activation_gate = (jnp.abs(state.values) > 0.1).astype(jnp.float32)
            lr = lr * activation_gate
            
            # Update
            delta_W_td = jnp.outer(state.values, state.errors * lr)
            new_W_td = state.W_td * config.weight_decay + delta_W_td
            
            active_mask = state.active[:, None] & state.active[None, :]
            new_W_td = jnp.where(active_mask, new_W_td, 0.0)
            new_W_td = new_W_td * (~jnp.eye(config.max_nodes, dtype=bool))
            
            # Update centrality
            internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
            internal_weights = new_W_td * internal_mask[:, None]
            new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
            new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
            
            state = state._replace(W_td=new_W_td, centrality=new_centrality)
        
        return state
    
    def test_pattern(state, pattern):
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
    
    # Compare dense vs sparse initialization
    approaches = [
        ("Dense (standard)", False),
        ("Sparse + Routing", True),
    ]
    
    results = {}
    
    for name, use_sparse in approaches:
        print(f"\n  {name}")
        
        if use_sparse:
            key, init_key = random.split(key)
            state = initialize_sparse_network(init_key, config)
        else:
            from qspn_v2 import initialize_network
            key, init_key = random.split(key)
            state = initialize_network(init_key, config)
        
        # Phase 1: Pattern A
        state = train_phase(key, state, pattern_a, 300, "quinean")
        acc_a_p1 = test_pattern(state, pattern_a)
        print(f"    After A: {acc_a_p1:.1%}")
        
        # Check which internal nodes are active for pattern A
        active_for_a = []
        for pos in range(len(pattern_a)):
            current = jax.nn.one_hot(pattern_a[pos], n_symbols)
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, jax.nn.one_hot(pattern_a[(pos+1)%len(pattern_a)], n_symbols), config)
            internal_activations = test_state.values[2*n_symbols+2:]
            active_for_a.append(jnp.sum(internal_activations > 0.1))
        
        # Phase 2: Pattern B
        state = train_phase(key, state, pattern_b, 300, "quinean")
        acc_a_p2 = test_pattern(state, pattern_a)
        acc_b_p2 = test_pattern(state, pattern_b)
        
        print(f"    After B: A={acc_a_p2:.1%}, B={acc_b_p2:.1%}")
        print(f"    Avg active internals for A: {jnp.mean(jnp.array(active_for_a)):.1f}")
        
        results[name] = {
            'a_after_a': acc_a_p1,
            'a_after_b': acc_a_p2,
            'b_after_b': acc_b_p2,
            'forgetting': acc_a_p1 - acc_a_p2,
        }
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: SPARSE ROUTING")
    print("=" * 70)
    print(f"\n{'Approach':<25} {'A after A':>12} {'A after B':>12} {'B':>10} {'Forgot':>10}")
    print("-" * 70)
    for name, r in results.items():
        print(f"{name:<25} {r['a_after_a']:>11.1%} {r['a_after_b']:>11.1%} {r['b_after_b']:>9.1%} {r['forgetting']:>9.1%}")
    
    return results


if __name__ == "__main__":
    results = run_sparse_routing_experiment()
