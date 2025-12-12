"""
Testing the Genesis-Centrality Protection Hypothesis
=====================================================

The core Quinean theory:
1. First task → nodes form → become central
2. Second task → causes error → spawns NEW nodes  
3. Central nodes from task 1 → resist update (protected)
4. New nodes from task 2 → learn task 2

Let's verify each step is actually happening.
"""

import jax
import jax.numpy as jnp
from jax import random, lax
from functools import partial
import matplotlib.pyplot as plt

from qspn_v2 import (
    Config, NetworkState, initialize_network, step, settle,
    get_output_predictions, genesis, update_weights, update_tracking,
    compute_learning_rates, compute_predictions, compute_errors
)


def trace_genesis_and_centrality():
    """Detailed trace of genesis and centrality during continual learning."""
    
    print("=" * 70)
    print("TRACING GENESIS AND CENTRALITY PROTECTION")
    print("=" * 70)
    
    key = random.PRNGKey(42)
    
    # Config with aggressive genesis
    config = Config(
        max_nodes=96,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.15,
        centrality_scale=1.5,  # Strong centrality protection
        weight_decay=0.9998,
        error_threshold=0.05,  # Low threshold = spawn easily
        genesis_prob=0.4,      # High probability
        persistence_decay=0.8, # Fast error accumulation
        init_weight_scale=0.3, # Strong new connections
    )
    
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = config.n_symbols
    
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    initial_n_nodes = int(jnp.sum(state.active))
    print(f"\nInitial nodes: {initial_n_nodes}")
    print(f"  (input: {n_symbols}, output: {n_symbols}, homeostatic: 2, core: {initial_n_nodes - 2*n_symbols - 2})")
    
    # Track history
    history = {
        'phase': [],
        'n_active': [],
        'n_spawned': [],
        'mean_centrality': [],
        'max_centrality': [],
        'accuracy_a': [],
        'accuracy_b': [],
    }
    
    def test_accuracy(state, pattern):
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
    
    def record_state(phase_name, state):
        internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
        internal_centrality = state.centrality[internal_mask]
        
        history['phase'].append(phase_name)
        history['n_active'].append(int(jnp.sum(state.active)))
        history['n_spawned'].append(int(state.genesis_count))
        history['mean_centrality'].append(float(jnp.mean(internal_centrality)) if len(internal_centrality) > 0 else 0)
        history['max_centrality'].append(float(jnp.max(internal_centrality)) if len(internal_centrality) > 0 else 0)
        history['accuracy_a'].append(test_accuracy(state, pattern_a))
        history['accuracy_b'].append(test_accuracy(state, pattern_b))
    
    record_state("init", state)
    
    # ==========================================================================
    # PHASE 1: TRAIN ON PATTERN A
    # ==========================================================================
    print("\n" + "=" * 50)
    print("PHASE 1: TRAINING ON PATTERN A [0,1,2,3]")
    print("=" * 50)
    
    nodes_before_a = int(jnp.sum(state.active))
    genesis_before_a = int(state.genesis_count)
    
    for i in range(300):
        key, step_key = random.split(key)
        
        pos = i % len(pattern_a)
        next_pos = (pos + 1) % len(pattern_a)
        current = jax.nn.one_hot(pattern_a[pos], n_symbols)
        target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
        
        homeostatic = jnp.array([0.5, 0.5])
        state = step(state, current, target, homeostatic, config, step_key)
        
        if (i + 1) % 100 == 0:
            record_state(f"A_{i+1}", state)
            acc = test_accuracy(state, pattern_a)
            print(f"  Step {i+1}: accuracy={acc:.1%}, nodes={int(jnp.sum(state.active))}, spawned={int(state.genesis_count)}")
    
    nodes_after_a = int(jnp.sum(state.active))
    genesis_during_a = int(state.genesis_count) - genesis_before_a
    
    # Analyze centrality after Phase 1
    print(f"\n  Nodes at end: {nodes_after_a} (spawned {genesis_during_a} during phase A)")
    
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_indices = jnp.where(internal_mask)[0]
    internal_centrality = state.centrality[internal_indices]
    
    print(f"  Internal nodes: {int(jnp.sum(internal_mask))}")
    print(f"  Centrality range: {float(jnp.min(internal_centrality)):.2f} - {float(jnp.max(internal_centrality)):.2f}")
    print(f"  Mean centrality: {float(jnp.mean(internal_centrality)):.2f}")
    
    # Identify which internal nodes are "central" (high centrality)
    median_centrality = float(jnp.median(internal_centrality))
    high_centrality_mask = internal_centrality > median_centrality
    print(f"  High centrality nodes (>{median_centrality:.2f}): {int(jnp.sum(high_centrality_mask))}")
    
    # Snapshot learning rates
    lr_before_b = compute_learning_rates(state, config)
    internal_lr = lr_before_b[internal_indices]
    print(f"  LR range for internals: {float(jnp.min(internal_lr)):.4f} - {float(jnp.max(internal_lr)):.4f}")
    
    # Save which nodes existed before B
    nodes_from_a = state.active.copy()
    centrality_from_a = state.centrality.copy()
    
    # ==========================================================================
    # PHASE 2: TRAIN ON PATTERN B
    # ==========================================================================
    print("\n" + "=" * 50)
    print("PHASE 2: TRAINING ON PATTERN B [4,5,6,7]")
    print("=" * 50)
    
    genesis_before_b = int(state.genesis_count)
    
    for i in range(300):
        key, step_key = random.split(key)
        
        pos = i % len(pattern_b)
        next_pos = (pos + 1) % len(pattern_b)
        current = jax.nn.one_hot(pattern_b[pos], n_symbols)
        target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
        
        homeostatic = jnp.array([0.5, 0.5])
        state = step(state, current, target, homeostatic, config, step_key)
        
        if (i + 1) % 100 == 0:
            record_state(f"B_{i+1}", state)
            acc_a = test_accuracy(state, pattern_a)
            acc_b = test_accuracy(state, pattern_b)
            print(f"  Step {i+1}: acc_A={acc_a:.1%}, acc_B={acc_b:.1%}, nodes={int(jnp.sum(state.active))}, spawned={int(state.genesis_count)}")
    
    nodes_after_b = int(jnp.sum(state.active))
    genesis_during_b = int(state.genesis_count) - genesis_before_b
    
    print(f"\n  Nodes at end: {nodes_after_b} (spawned {genesis_during_b} during phase B)")
    
    # Check if NEW nodes were spawned for B
    new_nodes_for_b = state.active & ~nodes_from_a
    print(f"  New nodes spawned specifically for B: {int(jnp.sum(new_nodes_for_b))}")
    
    # Check if old nodes maintained centrality
    old_internal_mask = nodes_from_a & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    old_centrality_now = state.centrality[old_internal_mask]
    old_centrality_before = centrality_from_a[old_internal_mask]
    
    centrality_change = old_centrality_now - old_centrality_before
    print(f"  Centrality change for old nodes: mean={float(jnp.mean(centrality_change)):.2f}")
    
    # ==========================================================================
    # FINAL ANALYSIS
    # ==========================================================================
    print("\n" + "=" * 50)
    print("FINAL ANALYSIS")
    print("=" * 50)
    
    acc_a_final = test_accuracy(state, pattern_a)
    acc_b_final = test_accuracy(state, pattern_b)
    
    print(f"\n  Final accuracy: A={acc_a_final:.1%}, B={acc_b_final:.1%}")
    print(f"  Total nodes spawned: {int(state.genesis_count)}")
    print(f"    During Phase A: {genesis_during_a}")
    print(f"    During Phase B: {genesis_during_b}")
    
    # THE KEY QUESTION: Did spawning help?
    print("\n  KEY QUESTION: Did genesis create B-specialized nodes?")
    if genesis_during_b > 0:
        print(f"    YES: {genesis_during_b} nodes spawned during B training")
        if acc_a_final > 0.25:
            print(f"    AND: Pattern A partially retained ({acc_a_final:.1%})")
        else:
            print(f"    BUT: Pattern A still lost ({acc_a_final:.1%})")
            print(f"         → The new nodes didn't prevent old weights from updating")
    else:
        print(f"    NO: Zero nodes spawned during B training")
        print(f"         → Error wasn't high enough to trigger genesis")
        print(f"         → Need to lower error_threshold or increase persistence")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    phases = history['phase']
    
    axes[0, 0].plot(history['accuracy_a'], 'b-o', label='Pattern A')
    axes[0, 0].plot(history['accuracy_b'], 'r-s', label='Pattern B')
    axes[0, 0].set_title('Accuracy Over Time')
    axes[0, 0].set_xlabel('Checkpoint')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_xticks(range(len(phases)))
    axes[0, 0].set_xticklabels(phases, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(history['n_active'], 'g-^')
    axes[0, 1].set_title('Network Size (Active Nodes)')
    axes[0, 1].set_xlabel('Checkpoint')
    axes[0, 1].set_ylabel('Active Nodes')
    axes[0, 1].set_xticks(range(len(phases)))
    axes[0, 1].set_xticklabels(phases, rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(history['n_spawned'], 'm-d')
    axes[1, 0].set_title('Cumulative Nodes Spawned')
    axes[1, 0].set_xlabel('Checkpoint')
    axes[1, 0].set_ylabel('Total Spawned')
    axes[1, 0].set_xticks(range(len(phases)))
    axes[1, 0].set_xticklabels(phases, rotation=45)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(history['mean_centrality'], 'c-o', label='Mean')
    axes[1, 1].plot(history['max_centrality'], 'k--s', label='Max')
    axes[1, 1].set_title('Internal Node Centrality')
    axes[1, 1].set_xlabel('Checkpoint')
    axes[1, 1].set_ylabel('Centrality')
    axes[1, 1].set_xticks(range(len(phases)))
    axes[1, 1].set_xticklabels(phases, rotation=45)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('genesis_trace.png', dpi=150)
    print("\n  Saved to genesis_trace.png")
    
    return state, history


if __name__ == "__main__":
    state, history = trace_genesis_and_centrality()
