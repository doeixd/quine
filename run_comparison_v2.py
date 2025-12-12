"""
QSPN v2 vs Transformer Comparison
==================================

Fair comparison with matched parameter counts.
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple

from qspn_v2 import (
    Config, NetworkState, initialize_network, step, 
    get_output_predictions, get_network_stats, compute_predictions
)
from transformer_baseline import (
    TransformerConfig, init_transformer, train_transformer,
    transformer_forward, count_transformer_parameters
)
from tasks import Task, create_all_tasks


def count_qspn_v2_parameters(state: NetworkState) -> int:
    """
    Count trainable parameters in QSPN v2.
    
    Includes:
    - W_td (top-down prediction weights)
    - W_bu (bottom-up error weights)
    - W_temporal (temporal memory weights)
    
    Only counts weights between active nodes.
    """
    active_mask = state.active[:, None] & state.active[None, :]
    n_connections = int(jnp.sum(active_mask))
    # W_td + W_bu + W_temporal = 3 weight matrices
    n_weights = n_connections * 3
    return n_weights


def match_transformer_to_qspn_v2(n_qspn_params: int, vocab_size: int, seq_len: int = 64) -> TransformerConfig:
    """
    Create TransformerConfig with approximately matching parameter count.
    """
    best_config = None
    best_diff = float('inf')
    best_n_params = 0
    
    for d_model in [8, 16, 24, 32, 48, 64, 96]:
        for n_layers in [1, 2, 3, 4]:
            for n_heads in [1, 2, 4]:
                if d_model % n_heads != 0:
                    continue
                
                d_ff = d_model * 2
                
                config = TransformerConfig(
                    vocab_size=vocab_size,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=n_layers,
                    d_ff=d_ff,
                    max_seq_len=seq_len,
                    dropout=0.0
                )
                
                # Estimate parameter count
                n_params = (
                    vocab_size * d_model +  # Token embed
                    seq_len * d_model +  # Pos embed
                    n_layers * (
                        4 * d_model * d_model +  # Attention QKV + output
                        2 * d_model * d_ff  # FF layers
                    ) +
                    d_model * vocab_size  # Output projection
                )
                
                diff = abs(n_params - n_qspn_params)
                if diff < best_diff:
                    best_diff = diff
                    best_config = config
                    best_n_params = n_params
    
    return best_config, best_n_params


@dataclass
class ComparisonResult:
    """Results from comparing QSPN v2 and Transformer on a task."""
    task_name: str
    difficulty: str
    
    # QSPN v2 results
    qspn_accuracy: float
    qspn_error: float
    qspn_initial_nodes: int
    qspn_final_nodes: int
    qspn_nodes_spawned: int
    qspn_params: int
    qspn_time: float
    
    # Transformer results
    transformer_accuracy: float
    transformer_loss: float
    transformer_params: int
    transformer_time: float


def train_qspn_v2_for_comparison(
    key: jnp.ndarray,
    task: Task,
    config: Config,
    n_epochs: int = 25
) -> Tuple[NetworkState, dict]:
    """Train QSPN v2 and return state + metrics."""
    start_time = time.time()
    
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    initial_nodes = int(jnp.sum(state.active))
    
    n_steps = len(task.inputs)
    steps_per_epoch = min(100, n_steps)
    
    final_accuracy = 0.0
    final_error = 0.0
    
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
            
            state = step(state, current_input, target, homeostatic_state, config, step_key)
            
            output_errors = state.errors[output_start:output_end]
            epoch_error += jnp.mean(output_errors ** 2)
            
            output_preds = get_output_predictions(state, config)
            if jnp.argmax(output_preds) == jnp.argmax(target):
                correct += 1
            total += 1
        
        final_accuracy = correct / total
        final_error = epoch_error / steps_per_epoch
    
    training_time = time.time() - start_time
    n_params = count_qspn_v2_parameters(state)
    
    return state, {
        'accuracy': final_accuracy,
        'error': float(final_error),
        'initial_nodes': initial_nodes,
        'final_nodes': int(jnp.sum(state.active)),
        'nodes_spawned': int(state.genesis_count),
        'params': n_params,
        'time': training_time
    }


def train_transformer_for_comparison(
    key: jnp.ndarray,
    task: Task,
    qspn_params: int,
    n_epochs: int = 25
) -> dict:
    """Train Transformer with matched parameter count."""
    start_time = time.time()
    
    vocab_size = task.inputs.shape[1]  # n_symbols from one-hot
    n_total_steps = len(task.inputs)
    seq_len = min(64, n_total_steps)  # Transformer max sequence length
    
    # Match transformer size to QSPN
    config, estimated_params = match_transformer_to_qspn_v2(qspn_params, vocab_size, seq_len)
    
    print(f"    Transformer config: d_model={config.d_model}, n_layers={config.n_layers}, "
          f"n_heads={config.n_heads}")
    print(f"    QSPN params: {qspn_params}, Transformer params: ~{estimated_params}")
    
    # Initialize
    key, init_key = random.split(key)
    params = init_transformer(init_key, config)
    actual_params = count_transformer_parameters(params)
    print(f"    Actual Transformer params: {actual_params}")
    
    # Convert one-hot to indices
    input_indices = jnp.argmax(task.inputs, axis=1)
    target_indices = jnp.argmax(task.targets, axis=1)
    
    # Initialize optimizer
    import optax
    optimizer = optax.adam(0.001)
    opt_state = optimizer.init(params)
    
    @jax.jit
    def train_step(params, opt_state, x, y_onehot):
        def loss_fn(p):
            logits = transformer_forward(p, x, config)
            return jnp.mean(optax.softmax_cross_entropy(logits, y_onehot))
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state_new = optimizer.update(grads, opt_state)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss
    
    history = {'loss': [], 'accuracy': []}
    batch_size = min(32, seq_len)
    
    for epoch in range(n_epochs):
        key, subkey = random.split(key)
        epoch_losses = []
        
        # Train on batches
        for start_idx in range(0, n_total_steps - batch_size, batch_size):
            # Take a window that fits transformer max_seq_len
            window_len = min(batch_size, seq_len)
            x_batch = input_indices[start_idx:start_idx + window_len]
            y_batch = task.targets[start_idx:start_idx + window_len]
            
            params, opt_state, loss = train_step(params, opt_state, x_batch, y_batch)
            epoch_losses.append(float(loss))
        
        # Evaluate accuracy on multiple windows
        correct = 0
        total = 0
        for start_idx in range(0, n_total_steps - seq_len, seq_len):
            x_eval = input_indices[start_idx:start_idx + seq_len]
            y_eval = target_indices[start_idx:start_idx + seq_len]
            
            logits = transformer_forward(params, x_eval, config)
            preds = jnp.argmax(logits, axis=-1)
            correct += int(jnp.sum(preds == y_eval))
            total += len(y_eval)
        
        accuracy = correct / max(total, 1)
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        
        history['loss'].append(avg_loss)
        history['accuracy'].append(accuracy)
        
        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{n_epochs}: Loss={avg_loss:.4f}, Acc={accuracy:.3f}")
    
    training_time = time.time() - start_time
    
    return {
        'accuracy': history['accuracy'][-1] if history['accuracy'] else 0.0,
        'loss': history['loss'][-1] if history['loss'] else float('inf'),
        'params': actual_params,
        'time': training_time,
        'config': config
    }


def run_comparison(seed: int = 42):
    """Run full comparison between QSPN v2 and Transformer."""
    
    print("=" * 70)
    print("QSPN v2 vs TRANSFORMER COMPARISON")
    print("(With Matched Parameter Counts)")
    print("=" * 70)
    
    os.makedirs("results_v2/comparison", exist_ok=True)
    
    key = random.PRNGKey(seed)
    
    # Create tasks
    key, task_key = random.split(key)
    tasks = create_all_tasks(task_key)
    
    # QSPN config
    qspn_config = Config(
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
    
    all_results = []
    
    for task in tasks:
        print(f"\n{'='*70}")
        print(f"Task: {task.name} ({task.difficulty})")
        print(f"Description: {task.description}")
        print("=" * 70)
        
        # Train QSPN v2
        print("\n  Training QSPN v2...")
        key, qspn_key = random.split(key)
        qspn_state, qspn_metrics = train_qspn_v2_for_comparison(
            qspn_key, task, qspn_config, n_epochs=25
        )
        print(f"    QSPN v2: Accuracy={qspn_metrics['accuracy']:.1%}, "
              f"Nodes={qspn_metrics['final_nodes']} (+{qspn_metrics['nodes_spawned']} spawned), "
              f"Params={qspn_metrics['params']}")
        
        # Train Transformer with matched params
        print("\n  Training Transformer (matched params)...")
        key, tf_key = random.split(key)
        tf_metrics = train_transformer_for_comparison(
            tf_key, task, qspn_metrics['params'], n_epochs=25
        )
        print(f"    Transformer: Accuracy={tf_metrics['accuracy']:.1%}, "
              f"Params={tf_metrics['params']}")
        
        result = ComparisonResult(
            task_name=task.name,
            difficulty=task.difficulty,
            qspn_accuracy=qspn_metrics['accuracy'],
            qspn_error=qspn_metrics['error'],
            qspn_initial_nodes=qspn_metrics['initial_nodes'],
            qspn_final_nodes=qspn_metrics['final_nodes'],
            qspn_nodes_spawned=qspn_metrics['nodes_spawned'],
            qspn_params=qspn_metrics['params'],
            qspn_time=qspn_metrics['time'],
            transformer_accuracy=tf_metrics['accuracy'],
            transformer_loss=tf_metrics['loss'],
            transformer_params=tf_metrics['params'],
            transformer_time=tf_metrics['time']
        )
        all_results.append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: QSPN v2 vs Transformer (Matched Parameters)")
    print("=" * 70)
    
    print(f"\n{'Task':<20} {'QSPN v2':>12} {'Transformer':>12} {'QSPN Params':>12} {'TF Params':>12}")
    print("-" * 70)
    
    for r in all_results:
        winner = "←" if r.qspn_accuracy > r.transformer_accuracy else "→" if r.transformer_accuracy > r.qspn_accuracy else "="
        print(f"{r.task_name:<20} {r.qspn_accuracy:>11.1%} {r.transformer_accuracy:>11.1%} "
              f"{r.qspn_params:>12} {r.transformer_params:>12}  {winner}")
    
    # Overall stats
    qspn_wins = sum(1 for r in all_results if r.qspn_accuracy > r.transformer_accuracy)
    tf_wins = sum(1 for r in all_results if r.transformer_accuracy > r.qspn_accuracy)
    ties = len(all_results) - qspn_wins - tf_wins
    
    print(f"\nOverall: QSPN v2 wins {qspn_wins}, Transformer wins {tf_wins}, Ties {ties}")
    
    avg_qspn_acc = np.mean([r.qspn_accuracy for r in all_results])
    avg_tf_acc = np.mean([r.transformer_accuracy for r in all_results])
    print(f"Average accuracy: QSPN v2 = {avg_qspn_acc:.1%}, Transformer = {avg_tf_acc:.1%}")
    
    # Create comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    names = [r.task_name for r in all_results]
    qspn_accs = [r.qspn_accuracy for r in all_results]
    tf_accs = [r.transformer_accuracy for r in all_results]
    
    x = np.arange(len(names))
    width = 0.35
    
    axes[0].bar(x - width/2, qspn_accs, width, label='QSPN v2', color='steelblue', alpha=0.8)
    axes[0].bar(x + width/2, tf_accs, width, label='Transformer', color='coral', alpha=0.8)
    axes[0].axhline(y=1/8, color='gray', linestyle='--', alpha=0.5, label='Random (12.5%)')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Accuracy Comparison (Matched Parameters)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].set_ylim([0, 1.1])
    axes[0].grid(True, alpha=0.3)
    
    # Parameter comparison
    qspn_params = [r.qspn_params for r in all_results]
    tf_params = [r.transformer_params for r in all_results]
    
    axes[1].bar(x - width/2, qspn_params, width, label='QSPN v2', color='steelblue', alpha=0.8)
    axes[1].bar(x + width/2, tf_params, width, label='Transformer', color='coral', alpha=0.8)
    axes[1].set_ylabel('Parameters')
    axes[1].set_title('Parameter Count Comparison')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results_v2/comparison/comparison.png", dpi=150)
    plt.close()
    
    # Save CSV
    import csv
    with open("results_v2/comparison/results.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Task', 'Difficulty',
            'QSPN_Accuracy', 'QSPN_Error', 'QSPN_Params', 'QSPN_Time',
            'QSPN_Initial_Nodes', 'QSPN_Final_Nodes', 'QSPN_Spawned',
            'Transformer_Accuracy', 'Transformer_Loss', 'Transformer_Params', 'Transformer_Time'
        ])
        for r in all_results:
            writer.writerow([
                r.task_name, r.difficulty,
                r.qspn_accuracy, r.qspn_error, r.qspn_params, r.qspn_time,
                r.qspn_initial_nodes, r.qspn_final_nodes, r.qspn_nodes_spawned,
                r.transformer_accuracy, r.transformer_loss, r.transformer_params, r.transformer_time
            ])
    
    print(f"\nResults saved to results_v2/comparison/")
    
    return all_results


if __name__ == "__main__":
    results = run_comparison()
