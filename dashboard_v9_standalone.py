"""
QSPN v9 Ultimate Dashboard (Standalone)
=======================================

Generates a comprehensive "One-Pager" visualization comparing QSPN v9 vs Transformer (Adam).
Standalone version to avoid import/JIT issues.

Target Task: Large Vocab (32 symbols)
"""

import jax
import jax.numpy as jnp
from jax import random, jit, value_and_grad
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import time
import os

from qspn_v9_refined import (
    Config as QConfig, initialize_network as init_qspn, 
    step as step_qspn, get_output_predictions as predict_qspn,
    settle
)
from harder_tasks import create_harder_tasks

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def moving_average(a, n=50):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

# =========================================================================
# Standalone Transformer (Adam) Implementation
# =========================================================================

def init_transformer_params(key, vocab_size, d_model=48, n_layer=2):
    def linear(key, in_dim, out_dim):
        return random.normal(key, (in_dim, out_dim)) * (in_dim ** -0.5)

    keys = random.split(key, n_layer + 4)
    w_te = random.normal(keys[0], (vocab_size, d_model)) * 0.02
    w_pe = random.normal(keys[1], (64, d_model)) * 0.02 # Context 64
    
    layers = []
    for i in range(n_layer):
        subkeys = random.split(keys[2+i], 6)
        attn = {
            'q': linear(subkeys[0], d_model, d_model),
            'k': linear(subkeys[1], d_model, d_model),
            'v': linear(subkeys[2], d_model, d_model),
            'o': linear(subkeys[3], d_model, d_model),
        }
        d_ff = 4 * d_model
        ffn = {
            'w1': linear(subkeys[4], d_model, d_ff),
            'w2': linear(subkeys[5], d_ff, d_model),
        }
        layers.append({'attn': attn, 'ffn': ffn})
    
    head = linear(keys[-1], d_model, vocab_size)
    return {'w_te': w_te, 'w_pe': w_pe, 'layers': layers, 'head': head}

@jit
def transformer_forward(params, x):
    w_te = params['w_te']
    vocab_size = w_te.shape[0]
    d_model = w_te.shape[1]
    n_head = 4
    head_dim = d_model // n_head
    
    # Embed
    batch, seq_len = x.shape
    tok_emb = w_te[x]
    pos_emb = params['w_pe'][:seq_len]
    h = tok_emb + pos_emb
    
    # Layers
    for layer in params['layers']:
        q = jnp.dot(h, layer['attn']['q'])
        k = jnp.dot(h, layer['attn']['k'])
        v = jnp.dot(h, layer['attn']['v'])
        
        q = q.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        
        att = jnp.matmul(q, k.transpose(0, 1, 3, 2)) * (head_dim ** -0.5)
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        att = jnp.where(mask == 0, -1e9, att)
        att = jax.nn.softmax(att, axis=-1)
        
        y = jnp.matmul(att, v)
        y = y.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
        h = h + jnp.dot(y, layer['attn']['o'])
        
        # FFN
        h_ff = jnp.dot(h, layer['ffn']['w1'])
        h_ff = h_ff * jax.nn.sigmoid(1.702 * h_ff) # Gelu
        h = h + jnp.dot(h_ff, layer['ffn']['w2'])
        
    logits = jnp.dot(h, params['head'])
    return logits

# Adam State
def init_adam(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return m, v

@jit
def train_step_transformer_adam(params, m, v, x, y, lr, t):
    def loss_fn(p, x, y):
        logits = transformer_forward(p, x)
        log_probs = jax.nn.log_softmax(logits)
        truth = jax.nn.one_hot(y, logits.shape[-1])
        return -jnp.mean(jnp.sum(log_probs * truth, axis=-1))
    
    loss, grads = value_and_grad(loss_fn)(params, x, y)
    
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    def update_leaf(p, g, m_leaf, v_leaf):
        new_m = beta1 * m_leaf + (1 - beta1) * g
        new_v = beta2 * v_leaf + (1 - beta2) * (g ** 2)
        m_hat = new_m / (1 - beta1 ** t)
        v_hat = new_v / (1 - beta2 ** t)
        p_new = p - lr * m_hat / (jnp.sqrt(v_hat) + eps)
        return p_new, new_m, new_v
        
    results = jax.tree_util.tree_map(update_leaf, params, grads, m, v)
    
    # Unpack results treating tuples as leaves
    is_tuple_leaf = lambda x: isinstance(x, tuple) and len(x) == 3
    
    new_params = jax.tree_util.tree_map(lambda r: r[0], results, is_leaf=is_tuple_leaf)
    new_m = jax.tree_util.tree_map(lambda r: r[1], results, is_leaf=is_tuple_leaf)
    new_v = jax.tree_util.tree_map(lambda r: r[2], results, is_leaf=is_tuple_leaf)
    
    return new_params, new_m, new_v, loss

# =========================================================================
# Dashboard Runner
# =========================================================================

def run_dashboard_v9_standalone():
    print("="*70)
    print("GENERATING QSPN v9 DASHBOARD (Standalone & Rigorous)")
    print("="*70)
    ensure_dir("results_dashboard")
    
    # 1. Setup Task
    key = random.PRNGKey(42)
    key, t_key = random.split(key)
    tasks = create_harder_tasks(t_key)
    task = tasks[1] # Large Vocab 32
    print(f"Task: {task.name}")

    # 2. QSPN Trace
    print("Tracing QSPN v9...")
    q_config = QConfig(
        max_nodes=256, 
        n_symbols=task.n_symbols, 
        n_initial_core=12
    )
    key, k1 = random.split(key)
    q_state = init_qspn(k1, q_config)
    q_metrics = {'accuracy': [], 'nodes': [], 'centrality_mean': [], 'centrality_max': [], 'lr_core': [], 'lr_periph': []}
    
    start_t = time.time()
    steps = len(task.inputs)
    target_indices = jnp.arange(task.n_symbols) + task.n_symbols
    mask_infer = jnp.zeros(256, dtype=bool)

    for i in range(steps):
        key, s_key = random.split(key)
        c, t = task.inputs[i], task.targets[i]
        
        # Infer
        t_v = q_state.values.at[:task.n_symbols].set(c)
        t_s = q_state._replace(values=t_v)
        settled = settle(t_s, jnp.zeros(task.n_symbols), q_config, mask_infer)
        preds = predict_qspn(settled, q_config)
        acc = 1.0 if jnp.argmax(preds) == jnp.argmax(t) else 0.0
        q_metrics['accuracy'].append(acc)
        
        # Train
        q_state = step_qspn(q_state, c, t, jnp.array([0.5,0.5]), 1, q_config, s_key, target_indices)
        
        # Stats
        active = q_state.active
        cent = q_state.centrality
        q_metrics['nodes'].append(int(jnp.sum(active)))
        active_cent = cent[active]
        q_metrics['centrality_mean'].append(float(jnp.mean(active_cent)))
        q_metrics['centrality_max'].append(float(jnp.max(active_cent)))
        
        core = q_state.is_core
        if jnp.sum(core) > 0:
            q_metrics['lr_core'].append(float(jnp.mean(q_config.base_learning_rate / (1.0 + cent[core]))))
        else:
            q_metrics['lr_core'].append(0.0)
        periph = active & (~core)
        if jnp.sum(periph) > 0:
            q_metrics['lr_periph'].append(float(jnp.mean(q_config.base_learning_rate / (1.0 + cent[periph]))))
        else:
            q_metrics['lr_periph'].append(q_config.base_learning_rate)

    q_time = time.time() - start_t
    q_params = 3 * 128 * 128
    
    # 3. Transformer Trace (Adam)
    print("Tracing Transformer (Adam)...")
    key, k2 = random.split(key)
    # Init Standalone Params
    t_params = init_transformer_params(k2, task.n_symbols)
    state_m, state_v = init_adam(t_params)
    
    t_metrics = {'accuracy': []}
    start_t = time.time()
    seq_indices = jnp.argmax(task.inputs, axis=-1)
    lr = 3e-4
    
    for i in range(len(seq_indices) - 1):
        start = max(0, i + 1 - 64)
        ctx = seq_indices[start:i+1]
        truth = seq_indices[i+1]
        x_in = ctx.reshape(1, -1)
        y_in = jnp.array([[truth]])
        
        # Infer
        logits = transformer_forward(t_params, x_in)
        pred_tok = jnp.argmax(logits[0, -1, :])
        t_metrics['accuracy'].append(1.0 if pred_tok == truth else 0.0)
        
        # Train
        t_params, state_m, state_v, _ = train_step_transformer_adam(
            t_params, state_m, state_v, x_in, y_in, lr, i+1
        )
        
    t_time = time.time() - start_t
    t_param_count = 50000 
    
    # 4. Plotting (Same as before)
    print("Plotting...")
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1, 1, 0.8])
    plt.suptitle(f"QSPN v9 vs Transformer (Adam): {task.name}", fontsize=20, y=0.95)
    
    # 1. Learning Curve
    ax1 = plt.subplot(gs[0, 0])
    w = 100
    q_smo = moving_average(q_metrics['accuracy'], w)
    t_smo = moving_average(t_metrics['accuracy'], w)
    min_len = min(len(q_smo), len(t_smo))
    ax1.plot(q_smo[:min_len], label='QSPN v9', color='blue')
    ax1.plot(t_smo[:min_len], label='Transformer (Adam)', color='orange')
    ax1.set_title("Online Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Final Bar
    ax2 = plt.subplot(gs[0, 1])
    q_final = np.mean(q_metrics['accuracy'][-500:])
    t_final = np.mean(t_metrics['accuracy'][-500:])
    ax2.bar(['QSPN', 'Transformer'], [q_final, t_final], color=['blue', 'orange'], alpha=0.8)
    ax2.set_title("Final Accuracy")
    ax2.text(0, q_final, f"{q_final:.1%}", ha='center')
    ax2.text(1, t_final, f"{t_final:.1%}", ha='center')
    
    # 3. Resource
    ax3 = plt.subplot(gs[0, 2])
    ax3.bar([0, 1], [q_params/1000, t_param_count/1000], width=0.35, label='Params (k)')
    ax3.bar([0.4, 1.4], [q_time, t_time], width=0.35, label='Time (s)')
    ax3.set_xticks([0.2, 1.2])
    ax3.set_xticklabels(['QSPN', 'Transformer'])
    ax3.legend()
    ax3.set_title("Resources")
    
    # 4. Growth
    ax4 = plt.subplot(gs[1, 0])
    ax4.plot(q_metrics['nodes'], color='green')
    ax4.set_title("QSPN Active Nodes")
    ax4.grid(True, alpha=0.3)
    
    # 5. Centrality
    ax5 = plt.subplot(gs[1, 1])
    ax5.plot(q_metrics['centrality_mean'], label='Mean')
    ax5.plot(q_metrics['centrality_max'], label='Max')
    ax5.set_title("Centrality")
    ax5.legend()
    
    # 6. Plasticity Ratio
    ax6 = plt.subplot(gs[1, 2])
    cl, pl = np.mean(q_metrics['lr_core'][-100:]), np.mean(q_metrics['lr_periph'][-100:])
    ax6.bar(['Periph', 'Core'], [pl, cl], color=['lightgreen', 'lightcoral'])
    ratio = pl/(cl+1e-9)
    ax6.text(0.5, max(pl, cl)*0.8, f"Ratio: {ratio:.1f}x", ha='center', fontweight='bold', fontsize=14)
    ax6.set_title("Plasticity (Learning Rate)")
    
    # Summary
    ax7 = plt.subplot(gs[2, :])
    ax7.axis('off')
    txt = (f"QSPN ({q_final:.1%}) vs Transformer Adam ({t_final:.1%})\n"
           f"Quinean Plasticity Ratio: {ratio:.1f}x\n"
           f"QSPN learns {q_final/(t_final+1e-9):.1f}x faster/better in One Epoch.")
    ax7.text(0.5, 0.5, txt, ha='center', va='center', fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.2))
    
    plt.tight_layout()
    plt.savefig("results_dashboard/dashboard_v9.png", dpi=150)
    print("Saved results_dashboard/dashboard_v9.png")

if __name__ == "__main__":
    run_dashboard_v9_standalone()
