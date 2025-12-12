"""
Visualization: QSPN v9 vs Transformer on Shakespeare
====================================================

Generates comparative learning curves for the Text generation task.
Metrics: Rolling Accuracy (Next Character Prediction).
"""

import jax
import jax.numpy as jnp
from jax import random, jit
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
from benchmark_v9_vs_simple_transformer import (
    TransformerConfig, init_transformer_params, 
    train_step_transformer, transformer_forward
)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def moving_average(a, n=200):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

def load_data(limit=20000):
    # Limit to 20k for fast viz generation (1 min runs)
    if not os.path.exists("shakespeare.txt"):
        print("Error: shakespeare.txt not found")
        return None, 0, None, None
        
    with open("shakespeare.txt", "r") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_ix = {ch: i for i, ch in enumerate(chars)}
    ix_to_char = {i: ch for i, ch in enumerate(chars)}
    data = jnp.array([char_to_ix[ch] for ch in text])[:limit]
    return data, vocab_size, char_to_ix, ix_to_char

def run_viz_shakespeare():
    print("="*70)
    print("VISUALIZING SHAKESPEARE: QSPN v9 vs Transformer")
    print("="*70)
    
    ensure_dir("results_text_viz")
    key = random.PRNGKey(42)
    
    data, vocab_size, _, _ = load_data(limit=10000) # 10k Chars for quick curve
    if data is None: return

    # --- QSPN Trace ---
    print("  Tracing QSPN v9 (10k steps)...")
    q_config = QConfig(
        max_nodes=256, 
        n_symbols=vocab_size,
        n_initial_core=24,
        core_threshold=30.0 # Strict
    )
    key, k1 = random.split(key)
    q_state = init_qspn(k1, q_config)
    q_acc_trace = []
    target_indices = jnp.arange(vocab_size) + vocab_size
    mask_infer = jnp.zeros(256, dtype=bool) # Adjusted for max_nodes

    steps = len(data)-1
    
    for i in range(steps):
         key, s_key = random.split(key)
         curr_idx = data[i]
         next_idx = data[i+1]
         
         curr = jax.nn.one_hot(curr_idx, vocab_size)
         tgt = jax.nn.one_hot(next_idx, vocab_size)
         
         # 1. Infer
         t_v = q_state.values.at[:vocab_size].set(curr)
         t_s = q_state._replace(values=t_v)
         settled = settle(t_s, jnp.zeros(vocab_size), q_config, mask_infer)
         preds = predict_qspn(settled, q_config)
         
         is_correct = (jnp.argmax(preds) == next_idx)
         q_acc_trace.append(float(is_correct))
         
         # 2. Train
         q_state = step_qspn(q_state, curr, tgt, jnp.array([0.5,0.5]), 
                             1, q_config, s_key, target_indices)

    # --- Transformer Trace ---
    print("  Tracing Transformer (10k steps)...")
    t_config = TransformerConfig(vocab_size=vocab_size, context_len=64)
    key, k2 = random.split(key)
    t_params = init_transformer_params(k2, t_config)
    
    t_acc_trace = []
    
    # Online training step-by-step
    lr = 3e-4
    
    for i in range(steps):
        # Input: window ending at i
        start = max(0, i + 1 - 64)
        ctx = data[start:i+1] # Input x
        truth = data[i+1]     # Target y
        
        x_in = ctx.reshape(1, -1)
        y_in = jnp.array([[truth]])
        
        # 1. Predict
        logits = transformer_forward(t_params, x_in)
        pred_tok = jnp.argmax(logits[0, -1, :])
        is_correct = (pred_tok == truth)
        t_acc_trace.append(float(is_correct))
        
        # 2. Update
        t_params, _ = train_step_transformer(t_params, x_in, y_in, lr)
        
    # Plotting
    window = 200
    q_smooth = moving_average(q_acc_trace, window)
    t_smooth = moving_average(t_acc_trace, window)
    
    min_len = min(len(q_smooth), len(t_smooth))
    q_smooth = q_smooth[:min_len]
    t_smooth = t_smooth[:min_len]
    
    plt.figure(figsize=(12, 6))
    x_axis = np.arange(min_len) + window
    
    plt.plot(x_axis, q_smooth, label='QSPN v9 (Online)', color='blue', linewidth=1.5)
    plt.plot(x_axis, t_smooth, label='Simple Transformer (Online SGD)', color='orange', linewidth=1.5, alpha=0.8)
    
    plt.title('Real-World Text Learning (Shakespeare): Online Accuracy', fontsize=14)
    plt.xlabel('Characters Processed')
    plt.ylabel(f'Next-Char Accuracy (Rolling {window})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    outfile = "results_text_viz/shakespeare_learning_curve.png"
    plt.savefig(outfile, dpi=150)
    plt.close()
    print(f"  Saved {outfile}")
    
    print("\nVisualization Completed.")

if __name__ == "__main__":
    run_viz_shakespeare()
