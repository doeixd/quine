"""
QSPN v2 Experiment Runner
=========================

Runs the improved QSPN on all tasks with proper accuracy tracking.
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import os
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple

from qspn_v2 import (
    Config, NetworkState, initialize_network, step, 
    get_output_predictions, get_network_stats, compute_predictions
)
from tasks import Task, create_all_tasks


@dataclass
class TrainingResult:
    """Results from training QSPN v2 on a task."""
    task_name: str
    final_error: float
    final_accuracy: float
    initial_nodes: int
    final_nodes: int
    nodes_spawned: int
    training_time: float
    error_history: list
    accuracy_history: list
    node_history: list
    centrality_history: list


def train_qspn_v2(
    key: jnp.ndarray,
    task: Task,
    config: Config,
    n_epochs: int = 20,
    verbose: bool = True
) -> Tuple[NetworkState, TrainingResult]:
    """
    Train QSPN v2 on a task.
    
    Key difference from v1: properly separates input (current symbol) 
    from output (next symbol prediction).
    """
    import time
    start_time = time.time()
    
    # Initialize
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    initial_nodes = int(jnp.sum(state.active))
    
    n_steps = len(task.inputs)
    steps_per_epoch = min(100, n_steps)
    
    history = {
        'error': [],
        'accuracy': [],
        'n_nodes': [],
        'genesis_count': [],
        'mean_centrality': [],
    }
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        correct = 0
        total = 0
        
        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)
            
            # Get current input and target (next symbol)
            pos = (epoch * steps_per_epoch + step_i) % n_steps
            current_input = task.inputs[pos]  # Current symbol (one-hot)
            target = task.targets[pos]        # Next symbol (one-hot)
            
            # Homeostatic signal based on recent error
            output_start = config.n_symbols
            output_end = 2 * config.n_symbols
            recent_error = jnp.mean(jnp.abs(state.errors[output_start:output_end]))
            pleasure = jnp.clip(1.0 - recent_error * 3, 0.0, 1.0)
            pain = jnp.clip(recent_error * 3, 0.0, 1.0)
            homeostatic_state = jnp.array([pleasure, pain])
            
            # Step the network
            state = step(state, current_input, target, homeostatic_state, config, step_key)
            
            # Track error on output nodes
            output_errors = state.errors[output_start:output_end]
            epoch_error += jnp.mean(output_errors ** 2)
            
            # Track accuracy
            output_preds = get_output_predictions(state, config)
            predicted = jnp.argmax(output_preds)
            actual = jnp.argmax(target)
            if predicted == actual:
                correct += 1
            total += 1
        
        # Record stats
        stats = get_network_stats(state, config)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['accuracy'].append(correct / total)
        history['n_nodes'].append(stats['n_active'])
        history['genesis_count'].append(stats['genesis_count'])
        history['mean_centrality'].append(stats['mean_centrality'])
        
        if verbose and (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:2d}/{n_epochs}: "
                  f"Error={history['error'][-1]:.4f}, "
                  f"Accuracy={history['accuracy'][-1]:.1%}, "
                  f"Nodes={stats['n_active']}, "
                  f"Spawned={stats['genesis_count']}")
    
    training_time = time.time() - start_time
    final_stats = get_network_stats(state, config)
    
    result = TrainingResult(
        task_name=task.name,
        final_error=history['error'][-1],
        final_accuracy=history['accuracy'][-1],
        initial_nodes=initial_nodes,
        final_nodes=final_stats['n_active'],
        nodes_spawned=final_stats['genesis_count'],
        training_time=training_time,
        error_history=history['error'],
        accuracy_history=history['accuracy'],
        node_history=history['n_nodes'],
        centrality_history=history['mean_centrality']
    )
    
    return state, result


def run_all_experiments(seed: int = 42):
    """Run QSPN v2 on all tasks."""
    
    print("=" * 70)
    print("QSPN v2 EXPERIMENT SUITE")
    print("=" * 70)
    
    # Create output directory
    os.makedirs("results_v2", exist_ok=True)
    os.makedirs("results_v2/visualizations", exist_ok=True)
    
    # Initialize
    key = random.PRNGKey(seed)
    
    # Create all tasks
    key, task_key = random.split(key)
    tasks = create_all_tasks(task_key)
    
    # Configuration - tuned for these tasks
    config = Config(
        max_nodes=96,          # More room to grow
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
        error_threshold=0.06,  # Very sensitive
        persistence_decay=0.85,
        genesis_prob=0.3,      # High spawn rate
        init_weight_scale=0.2,
        inactivity_threshold=300,
        utility_threshold=-3.0
    )
    
    all_results = []
    
    for task in tasks:
        print(f"\n{'='*70}")
        print(f"Task: {task.name} ({task.difficulty})")
        print(f"Description: {task.description}")
        print("=" * 70)
        
        key, train_key = random.split(key)
        state, result = train_qspn_v2(train_key, task, config, n_epochs=25, verbose=True)
        all_results.append(result)
        
        # Save task visualization
        save_path = f"results_v2/visualizations/{task.name}"
        os.makedirs(save_path, exist_ok=True)
        
        # Plot training curves
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].plot(result.error_history)
        axes[0, 0].set_title(f'{task.name}: Prediction Error')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MSE')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(result.accuracy_history)
        axes[0, 1].set_title(f'{task.name}: Prediction Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_ylim([0, 1])
        axes[0, 1].axhline(y=1/8, color='r', linestyle='--', label='Random (12.5%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(result.node_history)
        axes[1, 0].axhline(y=result.initial_nodes, color='g', linestyle='--', 
                          label=f'Initial ({result.initial_nodes})')
        axes[1, 0].set_title(f'{task.name}: Network Size')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Active Nodes')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(result.centrality_history)
        axes[1, 1].set_title(f'{task.name}: Mean Centrality')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Centrality')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/training_curves.png", dpi=150)
        plt.close()
        
        print(f"\n  Final: Accuracy={result.final_accuracy:.1%}, "
              f"Nodes={result.final_nodes} (+{result.nodes_spawned} spawned)")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Task':<20} {'Difficulty':<10} {'Accuracy':>10} {'Nodes':>8} {'Spawned':>8}")
    print("-" * 60)
    
    for result in all_results:
        task = next(t for t in tasks if t.name == result.task_name)
        print(f"{result.task_name:<20} {task.difficulty:<10} "
              f"{result.final_accuracy:>9.1%} {result.final_nodes:>8} {result.nodes_spawned:>8}")
    
    # Summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    names = [r.task_name for r in all_results]
    accuracies = [r.final_accuracy for r in all_results]
    nodes = [r.final_nodes for r in all_results]
    spawned = [r.nodes_spawned for r in all_results]
    
    # Accuracy comparison
    colors = ['green' if a > 0.5 else 'orange' if a > 0.25 else 'red' for a in accuracies]
    axes[0].barh(names, accuracies, color=colors, alpha=0.7)
    axes[0].axvline(x=1/8, color='gray', linestyle='--', label='Random (12.5%)')
    axes[0].set_xlabel('Accuracy')
    axes[0].set_title('Final Accuracy by Task')
    axes[0].set_xlim([0, 1])
    axes[0].legend()
    
    # Network growth
    initial = all_results[0].initial_nodes
    axes[1].barh(names, nodes, color='steelblue', alpha=0.7, label='Final')
    axes[1].axvline(x=initial, color='green', linestyle='--', label=f'Initial ({initial})')
    axes[1].set_xlabel('Active Nodes')
    axes[1].set_title('Network Size')
    axes[1].legend()
    
    # Nodes spawned
    axes[2].barh(names, spawned, color='purple', alpha=0.7)
    axes[2].set_xlabel('Nodes Spawned')
    axes[2].set_title('Genesis Activity')
    
    plt.tight_layout()
    plt.savefig("results_v2/summary.png", dpi=150)
    plt.close()
    
    # Save CSV
    import csv
    with open("results_v2/summary.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Task', 'Difficulty', 'Final_Accuracy', 'Final_Error', 
                        'Initial_Nodes', 'Final_Nodes', 'Nodes_Spawned', 'Training_Time'])
        for result in all_results:
            task = next(t for t in tasks if t.name == result.task_name)
            writer.writerow([
                result.task_name, task.difficulty, result.final_accuracy,
                result.final_error, result.initial_nodes, result.final_nodes,
                result.nodes_spawned, result.training_time
            ])
    
    print(f"\nResults saved to results_v2/")
    print(f"  • summary.csv")
    print(f"  • summary.png")
    print(f"  • visualizations/<task>/training_curves.png")
    
    return all_results


if __name__ == "__main__":
    results = run_all_experiments()
