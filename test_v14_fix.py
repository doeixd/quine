#!/usr/bin/env python3
import jax
import jax.numpy as jnp
from jax import random
import qspn_v14 as v14

def test_v14_simple():
    print("Testing v14 with simple task...")
    config = v14.Config()
    key = random.PRNGKey(42)
    state = v14.initialize_network(key, config)
    
    # Test one step
    inp = jax.nn.one_hot(0, 8, dtype=jnp.float32)
    tgt = jax.nn.one_hot(1, 8, dtype=jnp.float32)
    
    try:
        k, key = random.split(key)
        state = v14.step(state, inp, tgt, k, config)
        print("[OK] Step succeeded!")
        return True
    except Exception as e:
        print(f"[FAIL] Step failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_v14_simple()
