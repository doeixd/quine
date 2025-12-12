"""
Visualization: QSPN v9 vs Transformer on Hard Tasks
===================================================

Generates comparative learning curves for the "Hard Tasks" where QSPN showed dominance.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, value_and_grad
import matplotlib.pyplot as plt
import os
import time
import numpy as np

# Imports
from qspn_v9_refined import (
    Config as QConfig, initialize_network as init_qspn, 
    step as step_qspn, get_output_predictions as predict_qspn,
    settle
)
from harder_tasks import create_harder_tasks
from benchmark_v9_vs_simple_transformer import (
    TransformerConfig, init_transformer_params, 
    train_step_transformer, transformer_forward
)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def moving_average(a, n=50):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

def run_viz_hard_tasks():
    print("="*70)
    print("VISUALIZING HARD TASKS: QSPN v9 vs Transformer")
    print("="*70)
    
    ensure_dir("results_hard_viz")
    key = random.PRNGKey(42)
    key, task_key = random.split(key)
    tasks = create_harder_tasks(task_key)
    
    # 1. Large Vocab (Index 1) - QSPN 75% vs Trans 0%
    # 2. Hierarchy (Index 5) - QSPN 94% vs Trans 19%
    selected_indices = [1, 5] 
    
    for task_idx in selected_indices:
        task = tasks[task_idx]
        print(f"\nProcessing {task.name} ({task.description})...")
        
        # --- QSPN Training & Trace ---
        print("  Tracing QSPN v9...")
        q_config = QConfig(
            max_nodes=128, 
            n_symbols=task.n_symbols,
            n_initial_core=min(12, task.n_symbols)
        )
        key, k1 = random.split(key)
        q_state = init_qspn(k1, q_config)
        
        q_acc_trace = []
        target_indices = jnp.arange(task.n_symbols) + task.n_symbols # V9 needs this
        mask_infer = jnp.zeros(q_config.max_nodes, dtype=bool)
        
        # QSPN Loop
        # To get a granular curve, we'll record 0/1 for every step
        # But prediction requires `settle`. `step` does settle+train.
        # We'll use specific logic: Settle(Infer) -> Record -> Step(Train).
        # This doubles compute but ensures valid graph.
        
        steps = len(task.inputs)
        
        for i in range(steps):
             key, s_key = random.split(key)
             curr = task.inputs[i]
             tgt = task.targets[i]
             
             # 1. Infer (Zero mask)
             # Inject input
             t_v = q_state.values.at[:task.n_symbols].set(curr)
             t_s = q_state._replace(values=t_v)
             settled = settle(t_s, jnp.zeros(task.n_symbols), q_config, mask_infer)
             preds = predict_qspn(settled, q_config)
             
             is_correct = (jnp.argmax(preds) == jnp.argmax(tgt))
             q_acc_trace.append(float(is_correct))
             
             # 2. Train (Real mask)
             q_state = step_qspn(q_state, curr, tgt, jnp.array([0.5,0.5]), 
                                 1, q_config, s_key, target_indices)

        # --- Transformer Training & Trace ---
        print("  Tracing Transformer...")
        t_config = TransformerConfig(vocab_size=task.n_symbols)
        key, k2 = random.split(key)
        t_params = init_transformer_params(k2, t_config)
        
        t_acc_trace = []
        seq_indices = jnp.argmax(task.inputs, axis=-1)
        
        # Train + Eval Step-by-Step (Online simulation)
        # Standard Transformers batch. But to compare "Learning Curve over Time",
        # we should eval on the *next* token before training on it?
        # Or just train on chunks and eval on chunks.
        
        # To match QSPN's "Every step counts" x-axis, we'll iterate token by token?
        # That's slow for Transformer but fair for "Online" plot.
        # Efficient compromise: Chunk size 1 (SGD).
        
        context_len = 64
        lr = 3e-4
        
        for i in range(len(seq_indices) - 1):
            # Input: window ending at i
            start = max(0, i + 1 - context_len)
            ctx = seq_indices[start:i+1] # Input x
            truth = seq_indices[i+1]     # Target y
            
            x_in = ctx.reshape(1, -1)
            y_in = jnp.array([[truth]])
            
            # 1. Predict (Before update)
            logits = transformer_forward(t_params, x_in)
            pred_tok = jnp.argmax(logits[0, -1, :])
            is_correct = (pred_tok == truth)
            t_acc_trace.append(float(is_correct))
            
            # 2. Update
            t_params, _ = train_step_transformer(t_params, x_in, y_in, lr)
            
        # Smoothing
        window = 100
        q_smooth = moving_average(q_acc_trace, window)
        t_smooth = moving_average(t_acc_trace, window)
        
        # Align lengths (Transformer has 1 less step due to next-token)
        min_len = min(len(q_smooth), len(t_smooth))
        q_smooth = q_smooth[:min_len]
        t_smooth = t_smooth[:min_len]
        
        # Plot
        plt.figure(figsize=(10, 6))
        x_axis = np.arange(min_len) + window
        
        plt.plot(x_axis, q_smooth, label='QSPN v9 (Online)', color='blue', linewidth=2)
        plt.plot(x_axis, t_smooth, label='Simple Transformer (Online SGD)', color='orange', linewidth=2, alpha=0.8)
        
        plt.title(f'Learning Curve: {task.name.replace("_", " ").title()}', fontsize=14)
        plt.xlabel('Training Steps (Tokens processed)')
        plt.ylabel(f'Accuracy (Rolling {window})')
        plt.ylim([-0.05, 1.05])
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        outfile = f"results_hard_viz/{task.name}.png"
        plt.savefig(outfile, dpi=150)
        plt.close()
        print(f"  Saved {outfile}")

    print("\nVisualization Completed.")

if __name__ == "__main__":
    run_viz_hard_tasks()
