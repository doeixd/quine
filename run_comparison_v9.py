"""
QSPN v9 Comparison Runner
=========================

Runs the standard comparison suite (Baseline, Noisy Labels, Continual Learning)
using the perfected QSPN v9 architecture.
"""

import jax
import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt
import os
import time

from qspn_v9_refined import (
    Config, initialize_network, step, 
    get_output_predictions, settle
)

# Reuse experiment setups from run_comparison_v2 logic but adapted for v9
# (v9 requires task_id and target_indices)

def run_comparison_v9(seed: int = 42):
    print("=" * 70)
    print("QSPN v9 COMPARISON SUITE (Targeted Updates + Diamond Core)")
    print("=" * 70)
    
    os.makedirs("results_v9", exist_ok=True)
    key = random.PRNGKey(seed)
    
    # -------------------------------------------------------------------------
    # 1. BASELINE (Pattern A only)
    # -------------------------------------------------------------------------
    print("\n1. BASELINE TASK (Pattern A)")
    config = Config(max_nodes=128)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    pattern_a = jnp.array([0, 1, 2, 3])
    targets_a = jnp.array([1, 2, 3, 0])
    indices_a = jnp.array([8, 9, 10, 11]) # Output nodes for 0-3
    
    acc_history = []
    
    start_time = time.time()
    for i in range(500):
        key, step_key = random.split(key)
        pos = i % 4
        
        c = jax.nn.one_hot(pattern_a[pos], config.n_symbols)
        t = jax.nn.one_hot(targets_a[pos], config.n_symbols)
        
        state = step(state, c, t, jnp.array([0.5, 0.5]), 1, config, step_key, indices_a)
        
        # Eval (using masking for inference)
        if i % 10 == 0:
            mask = jnp.zeros(config.max_nodes, dtype=bool)
            test_v = state.values.at[:8].set(c)
            test_s = state._replace(values=test_v)
            settled = settle(test_s, jnp.zeros(8), config, mask)
            pred = get_output_predictions(settled, config)
            acc = 1.0 if jnp.argmax(pred) == targets_a[pos] else 0.0
            acc_history.append(acc)
            
    print(f"  Final Baseline Accuracy: {jnp.mean(jnp.array(acc_history[-20:])):.1%}")
    print(f"  Training Time: {time.time()-start_time:.2f}s")
    
    # -------------------------------------------------------------------------
    # 2. CONTINUAL LEARNING (Task A -> Task B)
    # -------------------------------------------------------------------------
    print("\n2. CONTINUAL LEARNING (Catastrophic Forgetting Test)")
    
    # Reset
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    pattern_b = jnp.array([4, 5, 6, 7])
    targets_b = jnp.array([5, 6, 7, 4])
    indices_b = jnp.array([12, 13, 14, 15]) # Output nodes for 4-7
    
    # Phase 1: A
    print("  Phase 1: Learning A...")
    for i in range(300):
        key, s_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_a[pos], 8)
        t = jax.nn.one_hot(targets_a[pos], 8)
        state = step(state, c, t, jnp.array([0.5,0.5]), 1, config, s_key, indices_a)
        
    # Check A
    acc_a_pre = 0
    mask = jnp.zeros(128, dtype=bool)
    for i in range(4):
        c = jax.nn.one_hot(pattern_a[i], 8)
        test_s = state._replace(values=state.values.at[:8].set(c))
        settled = settle(test_s, jnp.zeros(8), config, mask)
        if jnp.argmax(get_output_predictions(settled, config)) == targets_a[i]:
            acc_a_pre += 0.25
            
    print(f"  Accuracy A (Pre-B): {acc_a_pre:.1%}")
    nodes_pre = int(jnp.sum(state.active))
    
    # Phase 2: B
    print("  Phase 2: Learning B...")
    for i in range(300):
        key, s_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_b[pos], 8)
        t = jax.nn.one_hot(targets_b[pos], 8)
        state = step(state, c, t, jnp.array([0.5,0.5]), 2, config, s_key, indices_b)
        
    # Check A and B
    acc_a_post = 0
    acc_b_post = 0
    
    for i in range(4):
        c = jax.nn.one_hot(pattern_a[i], 8)
        test_s = state._replace(values=state.values.at[:8].set(c))
        settled = settle(test_s, jnp.zeros(8), config, mask)
        if jnp.argmax(get_output_predictions(settled, config)) == targets_a[i]:
            acc_a_post += 0.25
            
    for i in range(4):
        c = jax.nn.one_hot(pattern_b[i], 8)
        test_s = state._replace(values=state.values.at[:8].set(c))
        settled = settle(test_s, jnp.zeros(8), config, mask)
        if jnp.argmax(get_output_predictions(settled, config)) == targets_b[i]:
            acc_b_post += 0.25
            
    print(f"  Accuracy A (Post-B): {acc_a_post:.1%} (Retention!)")
    print(f"  Accuracy B (Post-B): {acc_b_post:.1%}")
    
    nodes_post = int(jnp.sum(state.active))
    print(f"  Growth: {nodes_pre} -> {nodes_post} nodes (+{nodes_post - nodes_pre})")
    print(f"  Structure: Core={int(jnp.sum(state.is_core))}, T1={int(jnp.sum(state.task_affinity==1))}, T2={int(jnp.sum(state.task_affinity==2))}")

    # -------------------------------------------------------------------------
    # 3. NOISY LABELS (Robustness)
    # -------------------------------------------------------------------------
    print("\n3. NOISY LABELS (20% Noise)")
    
    # New task with 20% noise
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    noise_prob = 0.2
    acc_hist_noise = []
    
    for i in range(1000):
        key, s_key, n_key = random.split(key, 3)
        pos = i % 4
        
        c = jax.nn.one_hot(pattern_a[pos], 8)
        
        # Inject noise into target
        target_idx = targets_a[pos]
        if random.uniform(n_key) < noise_prob:
            target_idx = random.randint(n_key, (), 0, 8)
            
        t = jax.nn.one_hot(target_idx, 8)
        
        state = step(state, c, t, jnp.array([0.5,0.5]), 3, config, s_key, indices_a)
        
        if i % 20 == 0:
            # Test on CLEAN target
            acc_avg = 0
            for k in range(4):
                ct = jax.nn.one_hot(pattern_a[k], 8)
                test_s = state._replace(values=state.values.at[:8].set(ct))
                settled = settle(test_s, jnp.zeros(8), config, mask)
                if jnp.argmax(get_output_predictions(settled, config)) == targets_a[k]:
                    acc_avg += 0.25
            acc_hist_noise.append(acc_avg)
            
    print(f"  Final Noisy Accuracy (vs Clean Truth): {acc_hist_noise[-1]:.1%}")
    print(f"  Nodes: {int(jnp.sum(state.active))}")

    # Plot
    plt.figure(figsize=(10, 4))
    plt.plot(acc_hist_noise)
    plt.title("Learning under 20% Noise")
    plt.ylabel("Accuracy (on clean test)")
    plt.xlabel("Step (x20)")
    plt.grid(True)
    plt.savefig("results_v9/noisy_learning.png")
    plt.close()

if __name__ == "__main__":
    run_comparison_v9()
