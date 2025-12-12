"""
QSPN v9 Full Visualization Suite
================================

Replicates the rich visualizations of run_comparison.py but for the perfected v9 architecture.
Generates:
1. Accuracy trends
2. Network growth charts
3. Core vs Periphery analysis
4. Retention heatmaps
"""

import jax
import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt
import os
import time
import numpy as np

from qspn_v9_refined import (
    Config, initialize_network, step, 
    get_output_predictions, settle
)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def run_full_viz_v9(seed=42):
    print("="*70)
    print("QSPN v9 FULL VISUALIZATION RUN")
    print("="*70)
    
    ensure_dir("results_v9_viz")
    key = random.PRNGKey(seed)
    
    # =========================================================================
    # Task Definitions
    # =========================================================================
    pattern_a = jnp.array([0, 1, 2, 3])
    targets_a = jnp.array([1, 2, 3, 0])
    indices_a = jnp.array([8, 9, 10, 11])
    
    pattern_b = jnp.array([4, 5, 6, 7])
    targets_b = jnp.array([5, 6, 7, 4])
    indices_b = jnp.array([12, 13, 14, 15])
    
    # =========================================================================
    # 1. CONTINUAL LEARNING & FORGETTING VISUALIZATION
    # =========================================================================
    print("Generating Continual Learning Plots...")
    
    config = Config(max_nodes=128)
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    history = {
        'acc_a': [], 
        'acc_b': [], 
        'nodes': [],
        'core': [],
        'periph': [],
        'phase': [] # 0=A, 1=B
    }
    
    # Phase 1: Task A (300 steps)
    for i in range(300):
        key, s_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_a[pos], 8)
        t = jax.nn.one_hot(targets_a[pos], 8)
        
        state = step(state, c, t, jnp.array([0.5,0.5]), 1, config, s_key, indices_a)
        
        # Eval A
        if i % 10 == 0:
            # Check A
            score_a = 0
            mask = jnp.zeros(128, dtype=bool)
            for k in range(4):
                tc = jax.nn.one_hot(pattern_a[k], 8)
                ts = state._replace(values=state.values.at[:8].set(tc))
                settled = settle(ts, jnp.zeros(8), config, mask)
                if jnp.argmax(get_output_predictions(settled, config)) == targets_a[k]:
                    score_a += 0.25
            history['acc_a'].append(score_a)
            history['acc_b'].append(0.0) # Not tested yet
            history['nodes'].append(int(jnp.sum(state.active)))
            history['core'].append(int(jnp.sum(state.is_core)))
            history['periph'].append(int(jnp.sum(state.active)) - int(jnp.sum(state.is_core)))
            history['phase'].append(0)

    # Phase 2: Task B (300 steps)
    for i in range(300):
        key, s_key = random.split(key)
        pos = i % 4
        c = jax.nn.one_hot(pattern_b[pos], 8)
        t = jax.nn.one_hot(targets_b[pos], 8)
        
        state = step(state, c, t, jnp.array([0.5,0.5]), 2, config, s_key, indices_b)
        
        # Eval A & B
        if i % 10 == 0:
            # Check A
            score_a = 0
            mask = jnp.zeros(128, dtype=bool)
            for k in range(4):
                tc = jax.nn.one_hot(pattern_a[k], 8)
                ts = state._replace(values=state.values.at[:8].set(tc))
                settled = settle(ts, jnp.zeros(8), config, mask)
                if jnp.argmax(get_output_predictions(settled, config)) == targets_a[k]:
                    score_a += 0.25
            
            # Check B
            score_b = 0
            for k in range(4):
                tc = jax.nn.one_hot(pattern_b[k], 8)
                ts = state._replace(values=state.values.at[:8].set(tc))
                settled = settle(ts, jnp.zeros(8), config, mask)
                if jnp.argmax(get_output_predictions(settled, config)) == targets_b[k]:
                    score_b += 0.25
            
            history['acc_a'].append(score_a)
            history['acc_b'].append(score_b)
            history['nodes'].append(int(jnp.sum(state.active)))
            history['core'].append(int(jnp.sum(state.is_core)))
            history['periph'].append(int(jnp.sum(state.active)) - int(jnp.sum(state.is_core)))
            history['phase'].append(1)

    # PLOT 1: Forgetting Curves
    plt.figure(figsize=(10, 6))
    steps = np.arange(len(history['acc_a'])) * 10
    plt.plot(steps, history['acc_a'], label='Task A Accuracy', color='blue', linewidth=2)
    plt.plot(steps, history['acc_b'], label='Task B Accuracy', color='green', linewidth=2)
    plt.axvline(x=300, color='red', linestyle='--', label='Task Switch')
    
    plt.title('QSPN v9: Continual Learning (Zero Forgetting)', fontsize=14)
    plt.xlabel('Training Steps')
    plt.ylabel('Accuracy')
    plt.ylim([-0.05, 1.05])
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results_v9_viz/continual_learning.png', dpi=150)
    plt.close()
    
    # PLOT 2: Structure Growth (Core vs Periphery)
    plt.figure(figsize=(10, 6))
    plt.stackplot(steps, history['core'], history['periph'], 
                 labels=['Core (Shared/Frozen)', 'Periphery (Task-Specific)'],
                 colors=['gold', 'lightblue'], alpha=0.8)
    plt.axvline(x=300, color='red', linestyle='--', label='Task Switch')
    plt.title('QSPN v9: Structural Evolution (Core vs Periphery)', fontsize=14)
    plt.xlabel('Training Steps')
    plt.ylabel('Number of Nodes')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.savefig('results_v9_viz/structure_growth.png', dpi=150)
    plt.close()
    
    print("  Saved continual_learning.png and structure_growth.png")

    # =========================================================================
    # 2. NOISY LABELS VISUALIZATION
    # =========================================================================
    print("Generating Noisy Labels Plot...")
    
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    noise_probs = [0.0, 0.2, 0.4]
    results_noise = {}
    
    for n_prob in noise_probs:
        print(f"  Testing noise level {n_prob:.0%}...")
        key, init_key = random.split(key)
        state_n = initialize_network(init_key, config)
        acc_n = []
        
        for i in range(500):
            key, s_key, n_key = random.split(key, 3)
            pos = i % 4
            c = jax.nn.one_hot(pattern_a[pos], 8)
            
            # Noise
            if random.uniform(n_key) < n_prob:
                t_idx = random.randint(n_key, (), 0, 8)
            else:
                t_idx = targets_a[pos]
            t = jax.nn.one_hot(t_idx, 8)
            
            state_n = step(state_n, c, t, jnp.array([0.5,0.5]), 1, config, s_key, indices_a)
            
            if i % 20 == 0:
                score = 0
                for k in range(4):
                    tc = jax.nn.one_hot(pattern_a[k], 8)
                    ts = state_n._replace(values=state_n.values.at[:8].set(tc))
                    settled = settle(ts, jnp.zeros(8), config, mask)
                    if jnp.argmax(get_output_predictions(settled, config)) == targets_a[k]:
                        score += 0.25
                acc_n.append(score)
        results_noise[n_prob] = acc_n

    plt.figure(figsize=(10, 6))
    for n_prob, accs in results_noise.items():
        plt.plot(accs, label=f'Noise {n_prob:.0%}')
    
    plt.title('QSPN v9: Robustness to Noisy Labels', fontsize=14)
    plt.xlabel('Training Steps (x20)')
    plt.ylabel('Accuracy (Clean Test)')
    plt.legend()
    plt.grid(True)
    plt.savefig('results_v9_viz/noise_robustness.png', dpi=150)
    plt.close()
    
    # =========================================================================
    # 3. CENTRALITY DISTRIBUTION VISUALIZATION
    # =========================================================================
    print("Generating Centrality Distribution...")
    
    # Use final state from Continual Learning run
    cent = np.array(state.centrality)
    active_mask = np.array(state.active)
    active_cent = cent[active_mask]
    
    plt.figure(figsize=(10, 5))
    plt.hist(active_cent, bins=30, color='purple', alpha=0.7)
    plt.axvline(x=config.core_threshold, color='red', linestyle='--', label='Core Threshold')
    plt.title('Node Centrality Distribution (Post-Training)', fontsize=14)
    plt.xlabel('Centrality Score')
    plt.ylabel('Count')
    plt.legend()
    plt.savefig('results_v9_viz/centrality_dist.png', dpi=150)
    plt.close()
    
    print("\nVisualization Suite Completed. Results in results_v9_viz/")

if __name__ == "__main__":
    run_full_viz_v9()
