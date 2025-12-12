"""
Benchmark: Simple Transformer on Shakespeare
============================================
Baseline comparison for QSPN.
"""

import jax
import jax.numpy as jnp
from jax import random
import time
from benchmark_v9_vs_simple_transformer import (
    TransformerConfig, init_transformer_params, 
    train_step_transformer, transformer_forward
)

def load_data(limit=50000):
    with open("shakespeare.txt", "r") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_ix = {ch: i for i, ch in enumerate(chars)}
    ix_to_char = {i: ch for i, ch in enumerate(chars)}
    data = jnp.array([char_to_ix[ch] for ch in text])[:limit]
    return data, vocab_size, char_to_ix, ix_to_char

def run_transformer_shakespeare():
    print("\n" + "="*60)
    print("Training Simple Transformer on Shakespeare")
    print("="*60)
    
    data, vocab_size, char_to_ix, ix_to_char = load_data()
    
    config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_head=4,
        n_layer=2,
        context_len=64,
        learning_rate=3e-4
    )
    
    key = random.PRNGKey(42)
    key, init_key = random.split(key)
    params = init_transformer_params(init_key, config)
    
    # Train Loop
    chunk_size = 64
    n_chunks = len(data) // chunk_size
    
    print(f"Training on {n_chunks} chunks...")
    start_t = time.time()
    
    # Scan loop for speed? Transformer training is usually fast enough with Python loop for 800 steps.
    # 50000 / 64 = 781 steps. Fast.
    
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size + 1
        if end > len(data): break
        
        segment = data[start:end]
        x_chunk = segment[:-1].reshape(1, -1)
        y_chunk = segment[1:].reshape(1, -1)
        
        # Simple SGD (using tree_map version from updated file)
        params, loss = train_step_transformer(params, x_chunk, y_chunk, 3e-4)
        
        if i % 100 == 0:
            print(f"step {i}/{n_chunks}, loss: {loss:.4f}")
            
    print(f"Training finished in {time.time()-start_t:.2f}s")
    
    # Generate
    print("\n" + "-"*60)
    print("Generating Shakespeare...")
    print("-" * 60)
    
    seed_str = "The "
    print(f"Seed: '{seed_str}'")
    generated = seed_str
    
    ctx_indices = [char_to_ix[ch] for ch in seed_str]
    
    gen_key = random.PRNGKey(999)
    
    for _ in range(500):
        # Context
        ctx = jnp.array(ctx_indices[-64:]).reshape(1, -1)
        
        logits = transformer_forward(params, ctx)
        next_logits = logits[0, -1, :] / 0.7 # Temp
        
        next_idx = random.categorical(gen_key, next_logits)
        gen_key, _ = random.split(gen_key)
        
        next_char = ix_to_char[int(next_idx)]
        generated += next_char
        ctx_indices.append(int(next_idx))
        
    print(generated)
    print("-" * 60)

if __name__ == "__main__":
    run_transformer_shakespeare()
