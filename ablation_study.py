"""
QSPN v2 Ablation Study
======================

Tests the importance of each component by disabling them one at a time:
1. No Quinean mechanism (uniform learning rates)
2. No temporal memory (W_temporal = 0)
3. No genesis (fixed architecture)
4. No decay (nodes never pruned)

This helps answer: "What actually matters in this architecture?"
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Callable
from functools import partial

from qspn_v2 import (
    Config, NetworkState, initialize_network, step, 
    get_output_predictions, get_network_stats, compute_predictions,
    compute_learning_rates, update_weights, genesis, decay, settle, update_tracking
)
from tasks import Task, create_all_tasks


@dataclass
class AblationResult:
    """Results from one ablation condition."""
    condition: str
    description: str
    accuracy_history: list
    error_history: list
    final_accuracy: float
    final_error: float
    final_nodes: int
    training_time: float


# ============================================================================
# ABLATION 1: No Quinean Mechanism (Uniform Learning Rates)
# ============================================================================

@partial(jax.jit, static_argnums=(1,))
def compute_uniform_learning_rates(state: NetworkState, config: Config) -> jnp.ndarray:
    """
    ABLATION: All nodes have the same learning rate (ignoring centrality).
    This tests whether centrality-based plasticity matters.
    """
    lr = jnp.ones(config.max_nodes) * config.base_learning_rate
    
    # Input nodes still don't learn
    lr = jnp.where(state.is_input, 0.0, lr)
    
    # Homeostatic nodes still don't learn
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    
    # Only active nodes learn
    lr = lr * state.active
    
    return lr


@partial(jax.jit, static_argnums=(1,))
def update_weights_no_quinean(state: NetworkState, config: Config) -> NetworkState:
    """Update weights with uniform learning rates (no Quinean mechanism)."""
    lr = compute_uniform_learning_rates(state, config)
    
    delta_W_td = jnp.outer(state.values, state.errors * lr)
    delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
    delta_W_temporal = jnp.outer(state.prev_values, state.errors * lr) * config.temporal_lr / config.base_learning_rate
    
    new_W_td = state.W_td * config.weight_decay + delta_W_td
    new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
    new_W_temporal = state.W_temporal * config.weight_decay + delta_W_temporal
    
    active_mask = state.active[:, None] & state.active[None, :]
    new_W_td = jnp.where(active_mask, new_W_td, 0.0)
    new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
    new_W_temporal = jnp.where(active_mask, new_W_temporal, 0.0)
    
    diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
    new_W_td = new_W_td * diag_mask
    new_W_bu = new_W_bu * diag_mask
    
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
    
    return state._replace(
        W_td=new_W_td, W_bu=new_W_bu, W_temporal=new_W_temporal, centrality=new_centrality
    )


# ============================================================================
# ABLATION 2: No Temporal Memory
# ============================================================================

@jax.jit
def compute_predictions_no_temporal(state: NetworkState) -> jnp.ndarray:
    """Predictions without temporal context."""
    raw = jnp.dot(state.values, state.W_td)
    return jax.nn.sigmoid(raw)


# ============================================================================
# ABLATION STEP FUNCTIONS
# ============================================================================

@partial(jax.jit, static_argnums=(4,))
def step_no_quinean(state, current_input, target, homeostatic_state, config, key):
    """Step function with uniform learning rates (no Quinean mechanism)."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    new_prev_values = state.values
    new_values = state.values.at[:n_sym].set(current_input)
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    state = settle(state, target, config)
    state = update_weights_no_quinean(state, config)  # ABLATION: uniform LR
    state = update_tracking(state, config)
    
    k1, k2 = random.split(key)
    state = genesis(state, k1, config)
    state = decay(state, config)
    
    return state


@partial(jax.jit, static_argnums=(4,))
def step_no_genesis(state, current_input, target, homeostatic_state, config, key):
    """Step function without genesis (fixed architecture)."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    new_prev_values = state.values
    new_values = state.values.at[:n_sym].set(current_input)
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    state = settle(state, target, config)
    state = update_weights(state, config)
    state = update_tracking(state, config)
    # NO genesis
    state = decay(state, config)
    
    return state


@partial(jax.jit, static_argnums=(4,))
def step_no_decay(state, current_input, target, homeostatic_state, config, key):
    """Step function without decay (nodes never pruned)."""
    n_sym = config.n_symbols
    n_h = config.n_homeostatic
    
    new_prev_values = state.values
    new_values = state.values.at[:n_sym].set(current_input)
    homeo_start = 2 * n_sym
    new_values = new_values.at[homeo_start:homeo_start + n_h].set(homeostatic_state)
    state = state._replace(values=new_values, prev_values=new_prev_values)
    
    state = settle(state, target, config)
    state = update_weights(state, config)
    state = update_tracking(state, config)
    
    k1, k2 = random.split(key)
    state = genesis(state, k1, config)
    # NO decay
    
    return state


def train_with_step_fn(
    key: jnp.ndarray,
    task: Task,
    config: Config,
    step_fn: Callable,
    n_epochs: int = 25
) -> Tuple[NetworkState, dict]:
    """Generic training loop with custom step function."""
    start_time = time.time()
    
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    n_steps = len(task.inputs)
    steps_per_epoch = min(100, n_steps)
    
    history = {'error': [], 'accuracy': [], 'n_nodes': []}
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        correct = 0
        total = 0
        
        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)
            
            pos = (epoch * steps_per_epoch + step_i) % n_steps
            current_input = task.inputs[pos]
            target = task.targets[pos]
            
            output_start = config.n_symbols
            output_end = 2 * config.n_symbols
            recent_error = jnp.mean(jnp.abs(state.errors[output_start:output_end]))
            pleasure = jnp.clip(1.0 - recent_error * 3, 0.0, 1.0)
            pain = jnp.clip(recent_error * 3, 0.0, 1.0)
            homeostatic_state = jnp.array([pleasure, pain])
            
            state = step_fn(state, current_input, target, homeostatic_state, config, step_key)
            
            output_errors = state.errors[output_start:output_end]
            epoch_error += jnp.mean(output_errors ** 2)
            
            output_preds = get_output_predictions(state, config)
            if jnp.argmax(output_preds) == jnp.argmax(target):
                correct += 1
            total += 1
        
        history['accuracy'].append(correct / total)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['n_nodes'].append(int(jnp.sum(state.active)))
    
    training_time = time.time() - start_time
    
    return state, {
        'accuracy_history': history['accuracy'],
        'error_history': history['error'],
        'final_accuracy': history['accuracy'][-1],
        'final_error': history['error'][-1],
        'final_nodes': int(jnp.sum(state.active)),
        'training_time': training_time
    }


def run_ablation_study(seed: int = 42):
    """Run complete ablation study."""
    
    print("=" * 70)
    print("QSPN v2 ABLATION STUDY")
    print("=" * 70)
    
    os.makedirs("results_v2/ablation", exist_ok=True)
    
    key = random.PRNGKey(seed)
    
    # Config
    config = Config(
        max_nodes=96,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        settling_rate=0.25,
        damping=0.08,
        base_learning_rate=0.12,
        centrality_scale=0.8,
        weight_decay=0.9998,
        temporal_lr=0.08,
        error_threshold=0.06,
        persistence_decay=0.85,
        genesis_prob=0.3,
        init_weight_scale=0.2,
        inactivity_threshold=300,
        utility_threshold=-3.0
    )
    
    # Create test tasks (subset for speed)
    key, task_key = random.split(key)
    all_tasks = create_all_tasks(task_key)
    test_tasks = [all_tasks[0], all_tasks[1], all_tasks[5]]  # simple, multi_pattern, contextual
    
    # Define ablation conditions
    conditions = [
        ("Full QSPN v2", "All components enabled", step),
        ("No Quinean", "Uniform learning rates (ignore centrality)", step_no_quinean),
        ("No Genesis", "Fixed architecture (no node spawning)", step_no_genesis),
        ("No Decay", "Nodes never pruned", step_no_decay),
    ]
    
    all_results = {}
    
    for task in test_tasks:
        print(f"\n{'='*70}")
        print(f"Task: {task.name}")
        print("=" * 70)
        
        task_results = []
        
        for cond_name, cond_desc, step_fn in conditions:
            print(f"\n  Testing: {cond_name}")
            print(f"  ({cond_desc})")
            
            key, train_key = random.split(key)
            state, metrics = train_with_step_fn(train_key, task, config, step_fn, n_epochs=20)
            
            result = AblationResult(
                condition=cond_name,
                description=cond_desc,
                accuracy_history=metrics['accuracy_history'],
                error_history=metrics['error_history'],
                final_accuracy=metrics['final_accuracy'],
                final_error=metrics['final_error'],
                final_nodes=metrics['final_nodes'],
                training_time=metrics['training_time']
            )
            task_results.append(result)
            
            print(f"    Accuracy: {result.final_accuracy:.1%}, Nodes: {result.final_nodes}")
        
        all_results[task.name] = task_results
        
        # Plot comparison for this task
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for result in task_results:
            axes[0].plot(result.accuracy_history, label=result.condition)
            axes[1].plot(result.error_history, label=result.condition)
        
        axes[0].set_title(f'{task.name}: Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1.1])
        
        axes[1].set_title(f'{task.name}: Error')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MSE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"results_v2/ablation/{task.name}_ablation.png", dpi=150)
        plt.close()
    
    # Summary
    print("\n" + "=" * 70)
    print("ABLATION STUDY SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Condition':<20} ", end="")
    for task in test_tasks:
        print(f"{task.name:<18} ", end="")
    print()
    print("-" * 80)
    
    condition_names = [c[0] for c in conditions]
    for cond_name in condition_names:
        print(f"{cond_name:<20} ", end="")
        for task in test_tasks:
            result = next(r for r in all_results[task.name] if r.condition == cond_name)
            print(f"{result.final_accuracy:>8.1%} ({result.final_nodes:>2}) ", end="")
        print()
    
    # Calculate impact of each ablation
    print("\n" + "=" * 70)
    print("IMPACT ANALYSIS (Accuracy drop from Full QSPN v2)")
    print("=" * 70)
    
    for cond_name in condition_names[1:]:  # Skip full model
        impacts = []
        for task in test_tasks:
            full_acc = next(r for r in all_results[task.name] if r.condition == "Full QSPN v2").final_accuracy
            ablated_acc = next(r for r in all_results[task.name] if r.condition == cond_name).final_accuracy
            impacts.append(full_acc - ablated_acc)
        
        avg_impact = np.mean(impacts) * 100
        print(f"{cond_name:<20}: {avg_impact:+.1f}pp average accuracy change")
    
    # Summary figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(test_tasks))
    width = 0.2
    
    for i, cond_name in enumerate(condition_names):
        accs = [next(r for r in all_results[t.name] if r.condition == cond_name).final_accuracy 
                for t in test_tasks]
        offset = (i - len(condition_names)/2 + 0.5) * width
        ax.bar(x + offset, accs, width, label=cond_name, alpha=0.8)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy')
    ax.set_title('Ablation Study: Impact of Each Component')
    ax.set_xticks(x)
    ax.set_xticklabels([t.name for t in test_tasks])
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results_v2/ablation/summary.png", dpi=150)
    plt.close()
    
    print(f"\nResults saved to results_v2/ablation/")
    
    return all_results


if __name__ == "__main__":
    results = run_ablation_study()
