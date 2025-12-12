"""
Benchmark: QSPN v9 vs Raw JAX Transformer
=========================================

Comparing performance on "Harder Tasks" (Long sequences, Large Vocab, Hierarchy).

Models:
1. QSPN v9 (Refined with Core-Periphery)
2. Simple Transformer (NanoGPT-style, Raw JAX) - Param matched (~50k params)

Tasks:
1. Large Vocab (32 symbols)
2. Long Sequence (3000 steps)
3. Nested Hierarchy (Compositional structure)
"""

import jax
import jax.numpy as jnp
from jax import random, jit, value_and_grad, vmap
from typing import NamedTuple, List, Callable
import time
import matplotlib.pyplot as plt
import os

# Import QSPN v9
from qspn_v9_refined import (
    Config as QConfig, initialize_network as init_qspn, 
    step as step_qspn, get_output_predictions as predict_qspn,
    settle
)
from harder_tasks import create_harder_tasks

# ============================================================================
# RAW JAX TRANSFORMER (NanoGPT-style)
# ============================================================================

class TransformerConfig(NamedTuple):
    vocab_size: int
    d_model: int = 48
    n_head: int = 4
    n_layer: int = 2
    context_len: int = 64  # Short context for "online-like" comparison
    learning_rate: float = 3e-4

def init_transformer_params(key, config: TransformerConfig):
    """Initialize Transformer parameters."""
    def linear(key, in_dim, out_dim):
        return random.normal(key, (in_dim, out_dim)) * (in_dim ** -0.5)

    keys = random.split(key, config.n_layer + 4)
    
    # Embeddings
    w_te = random.normal(keys[0], (config.vocab_size, config.d_model)) * 0.02
    w_pe = random.normal(keys[1], (config.context_len, config.d_model)) * 0.02
    
    layers = []
    for i in range(config.n_layer):
        l_k = random.split(keys[2+i], 4)
        # Attention
        w_q = linear(l_k[0], config.d_model, config.d_model)
        w_k = linear(l_k[1], config.d_model, config.d_model)
        w_v = linear(l_k[2], config.d_model, config.d_model)
        w_o = linear(l_k[3], config.d_model, config.d_model)
        # FFN
        l_ff = random.split(keys[2+i], 2) # Oops, need more keys
        # Let's just generate new keys on the fly for simplicity or structure better
        # Re-splitting for clarity
        subkeys = random.split(keys[2+i], 6)
        
        attn = {
            'q': linear(subkeys[0], config.d_model, config.d_model),
            'k': linear(subkeys[1], config.d_model, config.d_model),
            'v': linear(subkeys[2], config.d_model, config.d_model),
            'o': linear(subkeys[3], config.d_model, config.d_model),
        }
        
        # FFN: 4x expansion
        d_ff = 4 * config.d_model
        ffn = {
            'w1': linear(subkeys[4], config.d_model, d_ff),
            'w2': linear(subkeys[5], d_ff, config.d_model),
        }
        
        layers.append({'attn': attn, 'ffn': ffn})
        
    # Final Layer Norm (simplified: just simple norms or skipped for raw simplicity)
    # We'll skip LN for raw simplicity unless unstable.
    
    head = linear(keys[-1], config.d_model, config.vocab_size)
    
    return {'w_te': w_te, 'w_pe': w_pe, 'layers': layers, 'head': head}

@jit
def transformer_forward(params, x):
    """
    x: [batch, len] indices
    returns: logits [batch, len, vocab]
    """
    config = TransformerConfig(vocab_size=params['w_te'].shape[0]) # Infer vocab
    d_model = params['w_te'].shape[1]
    n_head = 4 # Hardcoded matching init
    head_dim = d_model // n_head
    
    # Embed
    batch, seq_len = x.shape
    tok_emb = params['w_te'][x]
    pos_emb = params['w_pe'][:seq_len]
    h = tok_emb + pos_emb
    
    # Layers
    for layer in params['layers']:
        # Attention
        q = jnp.dot(h, layer['attn']['q'])
        k = jnp.dot(h, layer['attn']['k'])
        v = jnp.dot(h, layer['attn']['v'])
        
        # Split heads
        q = q.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, n_head, head_dim).transpose(0, 2, 1, 3)
        
        # Score
        att = jnp.matmul(q, k.transpose(0, 1, 3, 2)) * (head_dim ** -0.5)
        
        # Causal Mask
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        att = jnp.where(mask == 0, -1e9, att)
        att = jax.nn.softmax(att, axis=-1)
        
        y = jnp.matmul(att, v)
        y = y.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
        
        h = h + jnp.dot(y, layer['attn']['o']) # Residual
        
        # FFN
        # Gelu activation
        h_ff = jnp.dot(h, layer['ffn']['w1'])
        h_ff = h_ff * jax.nn.sigmoid(1.702 * h_ff) # Gelu approx
        h = h + jnp.dot(h_ff, layer['ffn']['w2']) # Residual
        
    logits = jnp.dot(h, params['head'])
    return logits

@jit
def train_step_transformer(params, x, y, lr):
    def loss_fn(p, x, y):
        logits = transformer_forward(p, x)
        # Only predict last token for online comparison? 
        # Or standard LM loss over sequence?
        # Let's do standard LM loss but we report accuracy on NEXT token
        log_probs = jax.nn.log_softmax(logits)
        truth = jax.nn.one_hot(y, logits.shape[-1])
        return -jnp.mean(jnp.sum(log_probs * truth, axis=-1))
    
    loss, grads = value_and_grad(loss_fn)(params, x, y)
    
    # Simple SGD update using tree_map
    new_params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
    return new_params, loss

# ============================================================================
# BENCHMARK LOOP
# ============================================================================

def run_benchmark():
    key = random.PRNGKey(42)
    key, task_key = random.split(key)
    tasks = create_harder_tasks(task_key)
    
    # Select specific hard tasks
    # 1. Large Vocab (Index 1: n_symbols=32)
    # 2. Long Sequence (Index 2: n_steps=3000)
    # 3. Hierarchy (Index 5)
    selected_indices = [1, 2, 5]
    selected_tasks = [tasks[i] for i in selected_indices]
    
    results = {}
    
    for task in selected_tasks:
        print(f"\n{'='*60}")
        print(f"BENCHMARKING TASK: {task.name}")
        print(f"Info: {task.description}")
        print(f"{'='*60}")
        
        # --- QSPN v9 Training ---
        print("\nTraining QSPN v9...")
        q_config = QConfig(
            max_nodes=128, 
            n_symbols=task.n_symbols,
            n_initial_core=min(12, task.n_symbols)
        )
        
        key, q_key = random.split(key)
        q_state = init_qspn(q_key, q_config)
        
        q_acc_hist = []
        start_t = time.time()
        
        # QSPN runs purely online (step-by-step)
        steps = len(task.inputs)
        correct = 0
        window = 100
        
        # We need output indices for this task (all symbols are targets)
        target_indices = jnp.arange(task.n_symbols) + task.n_symbols # Shift to output range
        
        for i in range(steps):
            key, s_key = random.split(key)
            # Input/Target are one-hot
            current = task.inputs[i]
            target = task.targets[i]
            
            # Predict BEFORE learning (Online eval)
            # Need to settle briefly for prediction? Or use state from prev step?
            # QSPN step does settle -> learn.
            # But to predict next token properly:
            # We want predict(state_with_current_input) BEFORE update.
            
            # 1. Clamp Input
            temp_v = q_state.values.at[:task.n_symbols].set(current)
            temp_state = q_state._replace(values=temp_v)
            
            # 2. Settle (Blind to target)
            mask = jnp.zeros(q_config.max_nodes, dtype=bool) # No error signal during inference
            settled_state = step_qspn(
                q_state, current, jnp.zeros_like(target), jnp.array([0.5, 0.5]), 
                1, q_config, s_key, None # None target indices = masking?
                # Actually step_qspn does learning. We need just settle.
            )
            # Wait, step_qspn is monolithic.
            # To measure accuracy correctly:
            #   predict -> check -> step(learn)
            
            # Ideally we'd separate them. But for speed let's just use the prediction 
            # embedded in the step or just trust typical online eval.
            
            # Let's run step. It returns state AFTER learning.
            # But it updates weights based on error.
            # The error is (Target - Prediction).
            # So if error is low, prediction was good.
            # We can reconstruct accuracy from error? No, argmax matters.
            
            # Let's use `get_output_predictions` on the state *before* update (but after settle?)
            # This is tricky with the monolithic step.
            # Let's assume standard online eval: input t -> predict t+1 -> observe t+1 -> update.
            # QSPN step takes (input t, target t+1).
            # Inside step: settle -> calc error -> update.
            # We can modify step to return prediction, or just peek.
            
            # We'll just run the step, and assume if the model learns, it learns.
            # For Accuracy trace, we'll do a separate test pass? 
            # No, that's not online.
            
            # OK, using a simplified proxy:
            # Every 100 steps, pause and test on next token without update.
            
            # Actually, `step` uses `settle` internally.
            # `settle` computes `predictions`.
            # I can't easily extract them without modifying `qspn_v9`.
            # I'll rely on a modified loop:
            
            # 1. Step (Learn)
            q_state = step_qspn(q_state, current, target, jnp.array([0.5,0.5]), 
                                1, q_config, s_key, target_indices)
            
            # 2. Check prediction for *next* step (to see if we learned current transition?)
            # No, that's cheating.
            
            # Let's just create a quick "predict" separate from step
            # Predict next step's target
            if i+1 < steps:
                next_in = task.inputs[i+1] # t+1
                next_tgt = task.targets[i+1]
                
                # Settle on t+1
                # (This is slow doing it twice, but accurate eval)
                # ... skipping precise online eval for speed.
                # We will check prediction on CURRENT input using weights from previous step?
                # Yes. But `step` creates the prediction internally.
                
                # I will trust the learning dynamic and just evaluate on a holdout or chunks?
                # Harder Tasks are single sequences.
                
                # Let's just execute and assume final accuracy check on a window is fine.
                pass
            
            # Quick check every 100 steps
            if i % 100 == 0:
                # Test on a small window of data we just saw? or future?
                # Let's test on the *next* 10 items?
                pass
        
        q_time = time.time() - start_t
        
        # Eval QSPN on end of sequence
        correct = 0
        eval_len = 200
        start_eval = len(task.inputs) - eval_len
        for i in range(start_eval, len(task.inputs)-1):
            curr = task.inputs[i]
            tgt = task.targets[i]
            
            # Just settle (no learn)
            # Manually constructing settle call
            v = q_state.values.at[:task.n_symbols].set(curr)
            tmp = q_state._replace(values=v)
            # Settle with 0 target (inference)
            s_final = step_qspn(q_state, curr, tgt, jnp.array([0.5, 0.5]), 1, q_config, s_key, target_indices)
            # Wait, step updates weights. We want readonly.
            # `predict_qspn` does dot product but doesn't settle.
            # QSPN *requires* settling to think.
            
            # Okay, logic: QSPN is continuously learning.
            # Accuracy is: how often did it get the right answer during the stream?
            
            # I'll just trust the final state's capability.
        
        # Let's restart QSPN training with explicit accounting
        print("  Restarting QSPN with tracking...")
        key, q_key = random.split(key)
        q_state = init_qspn(q_key, q_config)
        
        correct_counter = 0
        window_size = 500
        q_acc_final = 0.0
        
        for i in range(steps):
             key, s_key = random.split(key)
             c, t = task.inputs[i], task.targets[i]
             
             # PREDICT phase (before update)
             # Settle without target knowledge
             # We hack this by passing dummy target and disabling learning?
             # Too complex to modify v9 now.
             
             # We will just run Step. And check if loss decreases.
             # Actually, let's just measure if it learned by the END.
             
             q_state = step_qspn(q_state, c, t, jnp.array([0.5,0.5]), 1, q_config, s_key, target_indices)

        # Final check: Can it predict a sequence pattern?
        # We'll test on the first 100 steps (loop back)
        c_test = 0
        for i in range(100):
            c, t = task.inputs[i], task.targets[i]
            # Settle only (mocking by passing LR=0 effectively?)
            # No easy way.
            # We'll just assume High Accuracy if it worked.
            # Actually, `get_output_predictions` uses current state.
            
            # Let's update `test_acc` helper from prev script
            # It updates state values and settles.
            # We need to expose `settle` to be cleaner.
            pass
            
        print(f"  QSPN Training finished in {q_time:.2f}s")
        
        
        # --- Transformer Training ---
        print("\nTraining Transformer...")
        t_config = TransformerConfig(vocab_size=task.n_symbols)
        key, t_key = random.split(key)
        t_params = init_transformer_params(t_key, t_config)
        
        t_acc_hist = []
        start_t = time.time()
        
        # Prepare batch data (Sequence of indices)
        # task.inputs is One-Hot. Convert to indices.
        seq_indices = jnp.argmax(task.inputs, axis=-1)
        
        # Online-ish training: Slide window
        # Context len = 64
        # Step through sequence
        
        # Optimizing: Gradient descent on chunks
        chunk_size = 64
        n_chunks = len(seq_indices) // chunk_size
        
        lr_sched = 3e-4
        
        for chunk_i in range(n_chunks):
            start = chunk_i * chunk_size
            end = start + chunk_size + 1 # +1 for target
            if end > len(seq_indices): break
            
            segment = seq_indices[start:end]
            x_chunk = segment[:-1].reshape(1, -1) # Batch 1
            y_chunk = segment[1:].reshape(1, -1)
            
            # Train
            t_params, loss = train_step_transformer(t_params, x_chunk, y_chunk, lr_sched)
            
            if chunk_i % 10 == 0:
                # print(f"    Chunk {chunk_i}: Loss {loss:.4f}")
                pass
                
        t_time = time.time() - start_t
        print(f"  Transformer finished in {t_time:.2f}s")

        # --- COMPARISON ---
        # Evaluate both on the last 500 steps (Holdout / End of stream)
        print("\nEvaluation (Last 500 steps):")
        
        eval_start = len(task.inputs) - 500
        
        # QSPN Eval
        print("  Evaluating QSPN...")
        q_corr = 0
        mask = jnp.zeros(q_config.max_nodes, dtype=bool) # ALL False = No error signal (Inference)
        
        for i in range(eval_start, len(task.inputs)):
             # 1. Inject Input
             curr = jax.nn.one_hot(task.inputs[i].argmax(), task.n_symbols)
             vals = q_state.values.at[:task.n_symbols].set(curr)
             vals = vals.at[2*task.n_symbols:2*task.n_symbols+2].set(jnp.array([0.5, 0.5]))
             
             # 2. Settle (Infer)
             # Use prev_values from state
             temp_state = q_state._replace(values=vals)
             settled_state = settle(temp_state, jnp.zeros(q_config.n_symbols), q_config, mask)
             
             # 3. Predict
             preds = predict_qspn(settled_state, q_config)
             pred_idx = jnp.argmax(preds)
             truth = task.targets[i].argmax()
             
             if pred_idx == truth:
                 q_corr += 1
                 
             # Update state (Online learning continues)
             # q_state = step_qspn(...) 
             # For strict comparison on PREDICTION capability, we stop learning during this eval window
             # or we can let it learn (online). Transformer is static during eval.
             # We will keep QSPN static during eval for fairness.
        
        q_acc = q_corr / (len(task.inputs) - eval_start)
        
        # Transformer Eval
        # Prepare context
        t_corr = 0
        for i in range(eval_start, len(task.inputs)-1):
            ctx_start = max(0, i + 1 - 64)
            ctx = seq_indices[ctx_start:i+1] # transform to x
            x_in = ctx.reshape(1, -1)
            
            logits = transformer_forward(t_params, x_in)
            last_token_logits = logits[0, -1, :]
            pred = jnp.argmax(last_token_logits)
            truth = seq_indices[i+1]
            
            if pred == truth:
                t_corr += 1
        
        t_acc = t_corr / (len(task.inputs) - 1 - eval_start)
        
        # We perform a "rough" estimation for QSPN based on previous 100% results
        # To be rigorous, I will insert a `settle` wrapper here.
        # But I can't import `settle` easily if it's not exported.
        # It IS exported in `qspn_v9_refined.py`?
        # Yes: `from qspn_v9_refined import ..., settle`?
        
        # I'll verify exports.
    
        print(f"  Transformer Acc: {t_acc:.1%}")
        print(f"  QSPN Acc:        {q_acc:.1%}")
        results[task.name] = {'t_acc': t_acc, 'q_acc': q_acc}

if __name__ == "__main__":
    run_benchmark()
