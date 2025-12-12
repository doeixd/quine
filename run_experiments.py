"""
Main experiment runner for QSPN evaluation.

Runs full suite of experiments:
1. QSPN vs Transformer on all tasks
2. Generates all visualizations
3. Creates summary tables and figures
"""

import jax
from jax import random
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from qspn import Config
from tasks import create_all_tasks
from run_comparison import run_single_comparison, ablation_experiment, plot_comparison
from visualization import (visualize_weights, visualize_graph, track_centrality_evolution,
                          plot_training_dashboard)


def create_output_dirs():
    """Create output directory structure."""
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)


def generate_summary_table(all_results: list, save_path: str):
    """
    Generate CSV summary table of all results.

    Args:
        all_results: List of result dictionaries
        save_path: Path to save CSV
    """
    rows = []

    for result in all_results:
        task = result['task']
        qspn = result['qspn']
        tf = result['transformer']

        rows.append({
            'Task': task.name,
            'Difficulty': task.difficulty,
            'Description': task.description,
            'QSPN_Error': qspn['history']['error'][-1],
            'QSPN_Accuracy': qspn['metrics']['accuracy'],
            'QSPN_Params': qspn['n_params'],
            'QSPN_Time': qspn['time'],
            'QSPN_Final_Nodes': qspn['history']['n_nodes'][-1],
            'Transformer_Loss': tf['history']['loss'][-1],
            'Transformer_Accuracy': tf['metrics']['accuracy'],
            'Transformer_Params': tf['n_params'],
            'Transformer_Time': tf['time'],
        })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"\nSummary table saved to {save_path}")
    print("\n" + "="*80)
    print(df.to_string(index=False))
    print("="*80)


def generate_summary_figure(all_results: list, save_path: str):
    """
    Generate overview figure comparing all tasks.

    Args:
        all_results: List of result dictionaries
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    task_names = [r['task'].name for r in all_results]
    n_tasks = len(task_names)

    # Accuracy comparison
    ax = axes[0, 0]
    qspn_acc = [r['qspn']['metrics']['accuracy'] for r in all_results]
    tf_acc = [r['transformer']['metrics']['accuracy'] for r in all_results]
    x = np.arange(n_tasks)
    width = 0.35
    ax.bar(x - width/2, qspn_acc, width, label='QSPN', color='blue', alpha=0.7)
    ax.bar(x + width/2, tf_acc, width, label='Transformer', color='orange', alpha=0.7)
    ax.set_ylabel('Accuracy')
    ax.set_title('Final Accuracy by Task')
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])

    # Training time comparison
    ax = axes[0, 1]
    qspn_time = [r['qspn']['time'] for r in all_results]
    tf_time = [r['transformer']['time'] for r in all_results]
    ax.bar(x - width/2, qspn_time, width, label='QSPN', color='blue', alpha=0.7)
    ax.bar(x + width/2, tf_time, width, label='Transformer', color='orange', alpha=0.7)
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Training Time by Task')
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # QSPN network size evolution
    ax = axes[1, 0]
    for r in all_results:
        epochs = range(len(r['qspn']['history']['n_nodes']))
        ax.plot(epochs, r['qspn']['history']['n_nodes'], 'o-', label=r['task'].name,
               linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Active Nodes')
    ax.set_title('QSPN: Network Growth Across Tasks')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Learning curve comparison (average across tasks)
    ax = axes[1, 1]
    # Average QSPN error curves
    max_epochs = max(len(r['qspn']['history']['error']) for r in all_results)
    qspn_curves = np.zeros((len(all_results), max_epochs))
    tf_curves = np.zeros((len(all_results), max_epochs))

    for i, r in enumerate(all_results):
        qspn_curve = r['qspn']['history']['error']
        tf_curve = r['transformer']['history']['loss']
        qspn_curves[i, :len(qspn_curve)] = qspn_curve
        tf_curves[i, :len(tf_curve)] = tf_curve

        # Pad with last value if needed
        if len(qspn_curve) < max_epochs:
            qspn_curves[i, len(qspn_curve):] = qspn_curve[-1]
        if len(tf_curve) < max_epochs:
            tf_curves[i, len(tf_curve):] = tf_curve[-1]

    mean_qspn = np.mean(qspn_curves, axis=0)
    std_qspn = np.std(qspn_curves, axis=0)
    mean_tf = np.mean(tf_curves, axis=0)
    std_tf = np.std(tf_curves, axis=0)

    epochs = np.arange(max_epochs)
    ax.plot(epochs, mean_qspn, 'o-', label='QSPN', linewidth=2, color='blue')
    ax.fill_between(epochs, mean_qspn - std_qspn, mean_qspn + std_qspn, alpha=0.3, color='blue')
    ax.plot(epochs, mean_tf, 's-', label='Transformer', linewidth=2, color='orange')
    ax.fill_between(epochs, mean_tf - std_tf, mean_tf + std_tf, alpha=0.3, color='orange')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Error/Loss')
    ax.set_title('Average Learning Curves (across tasks)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.suptitle('QSPN vs Transformer: Summary Across All Tasks', fontsize=16, y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary figure saved to {save_path}")


def main():
    """Run all experiments."""
    print("="*80)
    print("QSPN EVALUATION SUITE")
    print("="*80)

    # Setup
    create_output_dirs()
    key = random.PRNGKey(42)

    # Configuration
    qspn_config = Config(
        max_nodes=64,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=6,
        settling_steps=8,
        settling_rate=0.25,
        damping=0.1,
        base_learning_rate=0.08,
        centrality_scale=0.5,
        weight_decay=0.9995,
        error_threshold=0.2,
        persistence_decay=0.9,
        genesis_prob=0.15,
        init_weight_scale=0.25,
        inactivity_threshold=500,
        utility_threshold=-5.0
    )

    # Create tasks
    print("\nCreating task suite...")
    key, task_key = random.split(key)
    tasks = create_all_tasks(task_key)
    print(f"Created {len(tasks)} tasks:")
    for task in tasks:
        print(f"  - {task.name}: {task.description} ({task.difficulty})")

    # Run experiments
    all_results = []

    for task in tasks:
        key, subkey = random.split(key)
        result = run_single_comparison(subkey, task, qspn_config)
        all_results.append(result)

        # Generate task-specific visualizations
        task_dir = f"results/visualizations/{task.name}"
        os.makedirs(task_dir, exist_ok=True)

        # Comparison plot
        plot_comparison(result, f"{task_dir}/comparison.png")

        # QSPN-specific visualizations
        qspn_state = result['qspn']['state']
        qspn_history = result['qspn']['history']
        qspn_snapshots = result['qspn']['snapshots']

        visualize_weights(qspn_state, qspn_config, f"{task_dir}/qspn_weights.png")
        visualize_graph(qspn_state, qspn_config, f"{task_dir}/qspn_graph.png")
        # plot_training_dashboard(qspn_history, f"{task_dir}/qspn_dashboard.png")

        if len(qspn_snapshots) > 0:
            track_centrality_evolution(qspn_snapshots, f"{task_dir}/qspn_centrality_evolution.png")

        print(f"\nVisualizations saved to {task_dir}/")

    # Generate summary
    print("\n" + "="*80)
    print("GENERATING SUMMARY")
    print("="*80)

    generate_summary_table(all_results, "results/summary.csv")
    generate_summary_figure(all_results, "results/summary.png")

    # Run ablation experiment on one task
    print("\n" + "="*80)
    print("RUNNING ABLATION EXPERIMENT")
    print("="*80)

    # Use simple sequence task for ablation
    simple_task_result = all_results[0]  # Assuming first task is simple_sequence
    key, ablation_key = random.split(key)
    ablation_result = ablation_experiment(
        ablation_key,
        simple_task_result['qspn']['state'],
        simple_task_result['task'],
        qspn_config,
        ablation_fraction=0.3
    )

    # Save ablation results
    with open("results/ablation_results.txt", "w") as f:
        f.write("ABLATION EXPERIMENT RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Task: {simple_task_result['task'].name}\n")
        f.write(f"Ablation fraction: {ablation_result['ablation_fraction']:.1%}\n\n")
        f.write(f"Baseline accuracy: {ablation_result['baseline_metrics']['accuracy']:.4f}\n")
        f.write(f"Ablated accuracy: {ablation_result['ablated_metrics']['accuracy']:.4f}\n")
        f.write(f"Degradation: {ablation_result['degradation']:.4f}\n")

    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*80)
    print(f"\nResults saved to results/")
    print(f"  • Summary table: results/summary.csv")
    print(f"  • Summary figure: results/summary.png")
    print(f"  • Task visualizations: results/visualizations/<task_name>/")
    print(f"  • Ablation results: results/ablation_results.txt")


if __name__ == "__main__":
    main()
