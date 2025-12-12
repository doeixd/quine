"""
Comparison experiments between QSPN and Transformer baseline.

Includes:
- Parameter counting and matching
- Training both models on same tasks
- Adaptation experiments (switching tasks mid-training)
- Ablation experiments (robustness to parameter removal)
- Comparison visualizations
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import time
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import os

from qspn import (NetworkState, Config, initialize_network, step,
                  get_network_stats, compute_predictions)
from transformer_baseline import (TransformerConfig, init_transformer, transformer_forward,
                                 train_transformer, count_transformer_parameters,
                                 match_transformer_to_qspn)
from tasks import Task, evaluate_predictions
from visualization import TrainingSnapshot, plot_training_dashboard


def count_qspn_parameters(state: NetworkState) -> int:
    """
    Count trainable parameters in QSPN.

    Only counts weights between active nodes.
    """
    active_mask = state.active[:, None] & state.active[None, :]
    n_weights = int(jnp.sum(active_mask)) * 2  # W_td and W_bu
    return n_weights


def train_qspn_on_task(key: jnp.ndarray, task: Task, config: Config,
                      n_epochs: int = 15, steps_per_epoch: int = 100,
                      capture_snapshots: bool = False) -> Tuple[NetworkState, dict, List]:
    """
    Train QSPN on a task.

    Args:
        key: Random key
        task: Task to train on
        config: QSPN configuration
        n_epochs: Number of epochs
        steps_per_epoch: Steps per epoch
        capture_snapshots: Whether to capture detailed snapshots

    Returns:
        (final_state, history, snapshots)
    """
    # Initialize network
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)

    history = {
        'error': [],
        'n_nodes': [],
        'mean_centrality': [],
        'max_centrality': [],
        'std_centrality': [],
        'peripheral_lr': [],
        'internal_lr': [],
        'weight_magnitudes': [],
        'activation_sparsity': [],
    }

    snapshots = []
    n_symbols = config.n_peripheral

    for epoch in range(n_epochs):
        epoch_error = 0.0
        epoch_predictions = []
        epoch_targets = []

        for step_i in range(steps_per_epoch):
            key, step_key = random.split(key)

            # Get input/target from task
            pos = (epoch * steps_per_epoch + step_i) % len(task.inputs)
            external_input = task.inputs[pos]
            target = task.targets[pos]

            # Homeostatic signal: pleasure when error is low
            mean_error = jnp.mean(jnp.abs(state.errors))
            pleasure = jnp.clip(1.0 - mean_error * 2, 0.0, 1.0)
            pain = jnp.clip(mean_error * 2, 0.0, 1.0)
            homeostatic_state = jnp.array([pleasure, pain])

            # Step the network
            state = step(state, external_input, homeostatic_state, step_key, config)

            # Track error
            epoch_error += jnp.mean(state.errors ** 2)

            # Collect predictions for evaluation
            predictions = compute_predictions(state)[:n_symbols]
            epoch_predictions.append(predictions)
            epoch_targets.append(target)

        # Compute stats
        stats = get_network_stats(state, config)
        history['error'].append(float(epoch_error / steps_per_epoch))
        history['n_nodes'].append(stats['n_active'])
        history['mean_centrality'].append(stats['mean_centrality'])
        history['max_centrality'].append(stats['max_centrality'])

        # Compute std of centrality
        internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
        internal_cents = state.centrality[internal_mask]
        std_cent = float(jnp.std(internal_cents)) if len(internal_cents) > 0 else 0.0
        history['std_centrality'].append(std_cent)

        # Learning rates
        history['peripheral_lr'].append([stats['mean_peripheral_lr']] * 10)
        history['internal_lr'].append([stats['mean_internal_lr']] * 10)

        # Weight magnitudes
        active_mask = state.active[:, None] & state.active[None, :]
        active_weights = np.abs(np.array(state.W_td[active_mask]))
        history['weight_magnitudes'].append(active_weights)

        # Activation sparsity
        sparsity = float(jnp.mean(state.values > 0.1))
        history['activation_sparsity'].append(sparsity)

        # Capture snapshot
        if capture_snapshots and epoch % 3 == 0:
            snapshots.append(TrainingSnapshot(
                timestep=epoch * steps_per_epoch,
                centralities=state.centrality.copy(),
                active_mask=state.active.copy(),
                mean_error=history['error'][-1],
                n_active=stats['n_active'],
                state=state
            ))

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs}: Error={history['error'][-1]:.4f}, "
                  f"Nodes={stats['n_active']}, Centrality={stats['mean_centrality']:.1f}")

    return state, history, snapshots


def run_single_comparison(key: jnp.ndarray, task: Task, qspn_config: Config) -> dict:
    """
    Run both QSPN and Transformer on a single task.

    Args:
        key: Random key
        task: Task to evaluate
        qspn_config: QSPN configuration

    Returns:
        Dictionary with results for both models
    """
    print(f"\n{'='*60}")
    print(f"Task: {task.name}")
    print(f"Description: {task.description}")
    print(f"Difficulty: {task.difficulty}")
    print(f"{'='*60}")

    # Train QSPN
    print("\nTraining QSPN...")
    key, qspn_key = random.split(key)
    start_time = time.time()
    qspn_state, qspn_history, qspn_snapshots = train_qspn_on_task(
        qspn_key, task, qspn_config, capture_snapshots=True
    )
    qspn_time = time.time() - start_time
    qspn_params = count_qspn_parameters(qspn_state)

    print(f"QSPN finished in {qspn_time:.2f}s")
    print(f"QSPN parameters: {qspn_params}")

    # Match Transformer to QSPN parameter count
    print("\nMatching Transformer configuration...")
    transformer_config = match_transformer_to_qspn(qspn_params, qspn_config.n_peripheral, task.inputs.shape[0])

    # Train Transformer
    print("\nTraining Transformer...")
    key, tf_key = random.split(key)
    start_time = time.time()
    tf_params, tf_history = train_transformer(
        tf_key, task.inputs, task.targets, transformer_config,
        n_epochs=15, learning_rate=0.001, batch_size=32
    )
    tf_time = time.time() - start_time
    tf_params_count = count_transformer_parameters(tf_params)

    print(f"Transformer finished in {tf_time:.2f}s")
    print(f"Transformer parameters: {tf_params_count}")

    # Evaluate final predictions
    # QSPN predictions (need to run through full sequence)
    qspn_final_predictions = []
    temp_state = qspn_state
    for i in range(len(task.inputs)):
        external_input = task.inputs[i]
        preds = compute_predictions(temp_state)[:qspn_config.n_peripheral]
        qspn_final_predictions.append(preds)

    qspn_final_predictions = jnp.array(qspn_final_predictions)
    qspn_metrics = evaluate_predictions(qspn_final_predictions, task.targets)

    # Transformer predictions
    input_indices = jnp.argmax(task.inputs, axis=-1)
    tf_logits = transformer_forward(tf_params, input_indices, transformer_config)
    tf_probs = jax.nn.softmax(tf_logits, axis=-1)
    tf_metrics = evaluate_predictions(tf_probs, task.targets)

    print(f"\nFinal Results:")
    print(f"  QSPN - Error: {qspn_history['error'][-1]:.4f}, Accuracy: {qspn_metrics['accuracy']:.3f}")
    print(f"  Transformer - Loss: {tf_history['loss'][-1]:.4f}, Accuracy: {tf_metrics['accuracy']:.3f}")

    return {
        'task': task,
        'qspn': {
            'state': qspn_state,
            'history': qspn_history,
            'snapshots': qspn_snapshots,
            'metrics': qspn_metrics,
            'n_params': qspn_params,
            'time': qspn_time,
        },
        'transformer': {
            'params': tf_params,
            'config': transformer_config,
            'history': tf_history,
            'metrics': tf_metrics,
            'n_params': tf_params_count,
            'time': tf_time,
        }
    }


def run_comparison(tasks: List[Task], qspn_config: Config, key: jnp.ndarray,
                  n_runs: int = 1) -> List[dict]:
    """
    Run comparison on multiple tasks.

    Args:
        tasks: List of tasks
        qspn_config: QSPN configuration
        key: Random key
        n_runs: Number of runs per task (for averaging)

    Returns:
        List of results dictionaries
    """
    all_results = []

    for task in tasks:
        task_results = []
        for run in range(n_runs):
            key, subkey = random.split(key)
            print(f"\n{'='*70}")
            print(f"Task: {task.name} | Run {run+1}/{n_runs}")
            print(f"{'='*70}")

            result = run_single_comparison(subkey, task, qspn_config)
            task_results.append(result)

        all_results.append(task_results)

    return all_results


def adaptation_experiment(key: jnp.ndarray, task_a: Task, task_b: Task,
                         qspn_config: Config, transformer_config: TransformerConfig,
                         switch_step: int = 500) -> dict:
    """
    Test adaptation: train on task_a, then switch to task_b.

    Measures how quickly each model adapts to the new pattern.

    Args:
        key: Random key
        task_a: First task
        task_b: Second task
        qspn_config: QSPN config
        transformer_config: Transformer config
        switch_step: When to switch tasks

    Returns:
        Results dictionary
    """
    print(f"\n{'='*60}")
    print("ADAPTATION EXPERIMENT")
    print(f"Train on '{task_a.name}', switch to '{task_b.name}' at step {switch_step}")
    print(f"{'='*60}")

    # This is a simplified version - full implementation would alternate tasks
    # during training and measure error before/after switch

    print("(Simplified placeholder - full implementation would alternate tasks during training)")

    return {
        'task_a': task_a.name,
        'task_b': task_b.name,
        'switch_step': switch_step,
    }


def ablation_experiment(key: jnp.ndarray, state: NetworkState, task: Task,
                       config: Config, ablation_fraction: float = 0.2) -> dict:
    """
    Ablation experiment: remove random parameters and measure degradation.

    Tests robustness of QSPN's core/periphery structure.

    Args:
        key: Random key
        state: Trained QSPN state
        task: Task to evaluate on
        config: Configuration
        ablation_fraction: Fraction of parameters to remove

    Returns:
        Results dictionary
    """
    print(f"\n{'='*60}")
    print(f"ABLATION EXPERIMENT")
    print(f"Removing {ablation_fraction*100:.0f}% of parameters")
    print(f"{'='*60}")

    # Get baseline performance
    baseline_preds = []
    temp_state = state
    for i in range(min(100, len(task.inputs))):
        external_input = task.inputs[i]
        preds = compute_predictions(temp_state)[:config.n_peripheral]
        baseline_preds.append(preds)

    baseline_preds = jnp.array(baseline_preds)
    baseline_targets = task.targets[:len(baseline_preds)]
    baseline_metrics = evaluate_predictions(baseline_preds, baseline_targets)

    # Ablate random weights
    key, subkey = random.split(key)
    active_mask = state.active[:, None] & state.active[None, :]
    n_active_weights = int(jnp.sum(active_mask))
    n_ablate = int(n_active_weights * ablation_fraction)

    # Find active weight positions
    active_positions = jnp.where(active_mask)

    # Randomly select positions to ablate
    ablate_indices = random.choice(subkey, len(active_positions[0]),
                                   shape=(n_ablate,), replace=False)

    # Zero out selected weights
    ablated_W_td = state.W_td
    ablated_W_bu = state.W_bu

    for idx in ablate_indices:
        i, j = active_positions[0][idx], active_positions[1][idx]
        ablated_W_td = ablated_W_td.at[i, j].set(0.0)
        ablated_W_bu = ablated_W_bu.at[i, j].set(0.0)

    ablated_state = state._replace(W_td=ablated_W_td, W_bu=ablated_W_bu)

    # Evaluate ablated model
    ablated_preds = []
    temp_state = ablated_state
    for i in range(min(100, len(task.inputs))):
        external_input = task.inputs[i]
        preds = compute_predictions(temp_state)[:config.n_peripheral]
        ablated_preds.append(preds)

    ablated_preds = jnp.array(ablated_preds)
    ablated_metrics = evaluate_predictions(ablated_preds, baseline_targets)

    print(f"\nBaseline accuracy: {baseline_metrics['accuracy']:.3f}")
    print(f"Ablated accuracy: {ablated_metrics['accuracy']:.3f}")
    print(f"Degradation: {(baseline_metrics['accuracy'] - ablated_metrics['accuracy']):.3f}")

    return {
        'ablation_fraction': ablation_fraction,
        'baseline_metrics': baseline_metrics,
        'ablated_metrics': ablated_metrics,
        'degradation': baseline_metrics['accuracy'] - ablated_metrics['accuracy'],
    }


def plot_comparison(results: dict, save_path: str):
    """
    Create comparison figure for QSPN vs Transformer on a single task.

    Args:
        results: Results dictionary from run_single_comparison
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    task = results['task']
    qspn = results['qspn']
    tf = results['transformer']

    # Row 1, Col 1: Learning curves
    ax1 = fig.add_subplot(gs[0, 0])
    qspn_epochs = range(len(qspn['history']['error']))
    tf_epochs = range(len(tf['history']['loss']))
    ax1.plot(qspn_epochs, qspn['history']['error'], 'o-', label='QSPN', linewidth=2)
    ax1.plot(tf_epochs, tf['history']['loss'], 's-', label='Transformer', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Error/Loss')
    ax1.set_title('Learning Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    # Row 1, Col 2: Final metrics bar chart
    ax2 = fig.add_subplot(gs[0, 1])
    metrics = ['Accuracy']
    qspn_vals = [qspn['metrics']['accuracy']]
    tf_vals = [tf['metrics']['accuracy']]
    x = np.arange(len(metrics))
    width = 0.35
    ax2.bar(x - width/2, qspn_vals, width, label='QSPN', color='blue', alpha=0.7)
    ax2.bar(x + width/2, tf_vals, width, label='Transformer', color='orange', alpha=0.7)
    ax2.set_ylabel('Value')
    ax2.set_title('Final Metrics')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Row 1, Col 3: Resource comparison
    ax3 = fig.add_subplot(gs[0, 2])
    resources = ['Parameters\n(thousands)', 'Time (s)']
    qspn_res = [qspn['n_params']/1000, qspn['time']]
    tf_res = [tf['n_params']/1000, tf['time']]
    x = np.arange(len(resources))
    ax3.bar(x - width/2, qspn_res, width, label='QSPN', color='blue', alpha=0.7)
    ax3.bar(x + width/2, tf_res, width, label='Transformer', color='orange', alpha=0.7)
    ax3.set_ylabel('Value')
    ax3.set_title('Resource Usage')
    ax3.set_xticks(x)
    ax3.set_xticklabels(resources)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # Row 2: QSPN-specific metrics
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(qspn_epochs, qspn['history']['n_nodes'], 'o-', linewidth=2, color='green')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Active Nodes')
    ax4.set_title('QSPN: Network Growth')
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(qspn_epochs, qspn['history']['mean_centrality'], 'o-', label='Mean', linewidth=2)
    ax5.plot(qspn_epochs, qspn['history']['max_centrality'], 's--', label='Max', linewidth=2)
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Centrality')
    ax5.set_title('QSPN: Centrality Evolution')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[1, 2])
    # Learning rate comparison
    final_p_lr = np.mean(qspn['history']['peripheral_lr'][-1])
    final_i_lr = np.mean(qspn['history']['internal_lr'][-1])
    ax6.bar(['Peripheral', 'Internal'], [final_p_lr, final_i_lr],
           color=['lightgreen', 'lightcoral'], alpha=0.7)
    ax6.set_ylabel('Learning Rate')
    ax6.set_title('QSPN: Quinean Plasticity')
    ax6.grid(True, alpha=0.3, axis='y')

    # Row 3: Summary text
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')

    summary_text = f"""
Task: {task.name} ({task.difficulty})
Description: {task.description}

QSPN Results:
  • Final Error: {qspn['history']['error'][-1]:.4f}
  • Accuracy: {qspn['metrics']['accuracy']:.3f}
  • Final Nodes: {qspn['history']['n_nodes'][-1]}
  • Parameters: {qspn['n_params']:,}
  • Training Time: {qspn['time']:.1f}s
  • Quinean Ratio: {final_p_lr/max(final_i_lr, 1e-6):.1f}x (peripheral/internal plasticity)

Transformer Results:
  • Final Loss: {tf['history']['loss'][-1]:.4f}
  • Accuracy: {tf['metrics']['accuracy']:.3f}
  • Parameters: {tf['n_params']:,}
  • Training Time: {tf['time']:.1f}s
  • Config: d_model={tf['config'].d_model}, n_layers={tf['config'].n_layers}, n_heads={tf['config'].n_heads}
    """

    ax7.text(0.1, 0.5, summary_text, transform=ax7.transAxes,
            fontsize=11, verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.suptitle(f'QSPN vs Transformer: {task.name}', fontsize=16, y=0.98)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison figure saved to {save_path}")
