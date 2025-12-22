import jax
import jax.numpy as jnp
from jax import random
import qspn_v20 as v20

def sanity_simple_pattern():
    print("Running Sanity Test: Simple Pattern (ABCD)")
    n_symbols = 4
    l0_cfg = v20.LevelConfig(
        n_symbols=n_symbols,
        n_state=16,
        d_model=n_symbols + 16 + 16, # symbols + state + context
        n_experts=32,
        active_k=4,
        lr_fast=0.2,
        lr_slow=0.05,
        state_decay=0.9,
        usage_threshold=5.0,
        n_context=16
    )
    l1_cfg = v20.LevelConfig(
        n_symbols=16,
        n_state=16,
        d_model=16 + 16 + 0,
        n_experts=16,
        active_k=4,
        lr_fast=0.2,
        lr_slow=0.05,
        state_decay=0.9,
        usage_threshold=5.0,
        n_context=0
    )
    cfg = v20.Config(level_0=l0_cfg, level_1=l1_cfg, temporal_window=4)
    
    key = random.PRNGKey(42)
    state = v20.init(key, cfg)
    
    # Simple repeating pattern: A, B, C, D (represented as one-hot)
    pattern = jnp.eye(n_symbols)
    
    losses = []
    for i in range(200):
        # Current input and next target
        inp = pattern[i % n_symbols]
        tgt = pattern[(i + 1) % n_symbols]
        
        state, loss = v20.step(state, inp, tgt, cfg)
        losses.append(loss)
        
        if i % 50 == 0:
            print(f"  Step {i:3d}: Loss={loss:8.6f}")

    # Check if a cycle is learned
    correct = 0
    for i in range(20):
        inp = pattern[i % n_symbols]
        tgt = pattern[(i + 1) % n_symbols]
        pred = v20.predict(state, inp, cfg)
        if jnp.argmax(pred) == jnp.argmax(tgt):
            correct += 1
            
    acc = correct / 20
    print(f"Final Sanity Accuracy: {acc:.1%}")
    if acc > 0.9:
        print("Sanity PASSED!")
    else:
        print("Sanity FAILED!")

if __name__ == "__main__":
    sanity_simple_pattern()
