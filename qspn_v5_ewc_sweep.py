"""
QSPN v5: Balanced Continual Learning
=====================================

Key insight from v4: EWC works but is too aggressive.
Let's find the sweet spot.

Approach:
1. Weaker EWC penalty (allows some learning of new tasks)
2. Centrality-proportional protection (high centrality = more protection)
3. Test multiple lambda values to find optimal
"""

import jax
import jax.numpy as jnp
from jax import random, jit
from functools import partial
import matplotlib.pyplot as plt

from qspn_v2 import Config, NetworkState, initialize_network, settle, get_output_predictions


def run_balanced_ewc_experiment():
    """Find optimal EWC strength for balanced continual learning."""
    
    print("=" * 70)
    print("FINDING OPTIMAL EWC STRENGTH FOR CONTINUAL LEARNING")
    print("=" * 70)
    
    key = random.PRNGKey(42)
    
    config = Config(
        max_nodes=64,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.15,
        weight_decay=0.9995,
    )
    
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = config.n_symbols
    
    def train_step(state, current, target, lr, ewc_penalty_td=None, ewc_penalty_bu=None, penalty_strength=0.0):
        """Single training step with optional EWC penalty."""
        # Clamp
        new_values = state.values.at[:n_symbols].set(current)
        new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
        state = state._replace(values=new_values, prev_values=state.values)
        
        # Settle
        state = settle(state, target, config)
        
        # Weight update with optional EWC
        delta_W_td = jnp.outer(state.values, state.errors * lr)
        delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
        
        if ewc_penalty_td is not None:
            delta_W_td = delta_W_td - penalty_strength * ewc_penalty_td
            delta_W_bu = delta_W_bu - penalty_strength * ewc_penalty_bu
        
        new_W_td = state.W_td * config.weight_decay + delta_W_td
        new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
        
        active_mask = state.active[:, None] & state.active[None, :]
        new_W_td = jnp.where(active_mask, new_W_td, 0.0)
        new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
        new_W_td = new_W_td * (~jnp.eye(config.max_nodes, dtype=bool))
        new_W_bu = new_W_bu * (~jnp.eye(config.max_nodes, dtype=bool))
        
        # Update centrality
        internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
        internal_weights = new_W_td * internal_mask[:, None]
        new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
        new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
        
        return state._replace(W_td=new_W_td, W_bu=new_W_bu, centrality=new_centrality)
    
    def train_phase(key, state, pattern, n_steps, ewc_penalty_td=None, ewc_penalty_bu=None, penalty_strength=0.0):
        """Train on a pattern."""
        for i in range(n_steps):
            pos = i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            # Quinean LR with centrality protection
            lr = config.base_learning_rate / (1.0 + state.centrality * 0.5)
            lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr) * state.active
            
            state = train_step(state, current, target, lr, ewc_penalty_td, ewc_penalty_bu, penalty_strength)
        
        return state
    
    def test_pattern(state, pattern):
        """Test accuracy."""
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
    
    # Test different EWC strengths
    ewc_lambdas = [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
    
    results = []
    
    for ewc_lambda in ewc_lambdas:
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        # Phase 1: Train on A
        state = train_phase(key, state, pattern_a, 300)
        acc_a_p1 = test_pattern(state, pattern_a)
        
        # Compute importance (Fisher approximation)
        # importance ~ gradient magnitude = error * activity
        importance_td = jnp.abs(state.W_td) * (state.centrality[:, None] + state.centrality[None, :])
        importance_bu = jnp.abs(state.W_bu) * (state.centrality[:, None] + state.centrality[None, :])
        
        # Normalize importance
        importance_td = importance_td / (importance_td.max() + 1e-6)
        importance_bu = importance_bu / (importance_bu.max() + 1e-6)
        
        # Compute EWC penalty (difference from snapshot weighted by importance)
        W_td_snapshot = state.W_td.copy()
        W_bu_snapshot = state.W_bu.copy()
        
        # Phase 2: Train on B with EWC
        for i in range(300):
            pos = i % len(pattern_b)
            next_pos = (pos + 1) % len(pattern_b)
            current = jax.nn.one_hot(pattern_b[pos], n_symbols)
            target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
            
            lr = config.base_learning_rate / (1.0 + state.centrality * 0.5)
            lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr) * state.active
            
            # EWC penalty: pull weights toward snapshot
            ewc_penalty_td = importance_td * (state.W_td - W_td_snapshot)
            ewc_penalty_bu = importance_bu * (state.W_bu - W_bu_snapshot)
            
            state = train_step(state, current, target, lr, ewc_penalty_td, ewc_penalty_bu, ewc_lambda)
        
        acc_a_p2 = test_pattern(state, pattern_a)
        acc_b_p2 = test_pattern(state, pattern_b)
        
        results.append({
            'lambda': ewc_lambda,
            'a_after_a': acc_a_p1,
            'a_after_b': acc_a_p2,
            'b_after_b': acc_b_p2,
            'avg': (acc_a_p2 + acc_b_p2) / 2,
        })
        
        print(f"  lambda={ewc_lambda:.3f}: A={acc_a_p2:.1%}, B={acc_b_p2:.1%}, avg={results[-1]['avg']:.1%}")
    
    # Find best
    best = max(results, key=lambda x: x['avg'])
    print(f"\n  BEST: lambda={best['lambda']:.3f} with avg={(best['avg']):.1%}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: EWC STRENGTH SWEEP")
    print("=" * 70)
    print(f"\n{'Lambda':>10} {'A Retained':>12} {'B Learned':>12} {'Average':>12}")
    print("-" * 50)
    for r in results:
        marker = " <-- BEST" if r == best else ""
        print(f"{r['lambda']:>10.3f} {r['a_after_b']:>11.1%} {r['b_after_b']:>11.1%} {r['avg']:>11.1%}{marker}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    lambdas = [r['lambda'] for r in results]
    acc_a = [r['a_after_b'] for r in results]
    acc_b = [r['b_after_b'] for r in results]
    avg = [r['avg'] for r in results]
    
    ax.plot(lambdas, acc_a, 'b-o', label='Pattern A (after B)', markersize=8)
    ax.plot(lambdas, acc_b, 'r-s', label='Pattern B', markersize=8)
    ax.plot(lambdas, avg, 'g--^', label='Average', markersize=8)
    
    ax.set_xlabel('EWC Lambda')
    ax.set_ylabel('Accuracy')
    ax.set_title('Continual Learning: Finding Optimal EWC Strength')
    ax.set_xscale('symlog', linthresh=0.01)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.1])
    
    plt.tight_layout()
    plt.savefig('ewc_sweep.png', dpi=150)
    print("\n  Saved to ewc_sweep.png")
    
    return results


if __name__ == "__main__":
    results = run_balanced_ewc_experiment()
