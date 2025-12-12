#!/usr/bin/env python3
"""Quick test of v14 on long_sequence task."""
import sys
import jax
import jax.numpy as jnp
from jax import random
import qspn_v14 as v14
import tasks

def test_v14_long_sequence():
    print("Testing v14 on long_sequence...")
    config = v14.Config()
    key = random.PRNGKey(42)
    state = v14.initialize_network(key, config)
    
    # Get task
    key, subkey = random.split(key)
    task = tasks.long_range_task(subkey, n_steps=50)
    
    try:
        for step_idx in range(min(10, len(task.inputs))):  # Just 10 steps
            inp = task.inputs[step_idx]
            tgt = task.targets[step_idx]
            k, key = random.split(key)
            state = v14.step(state, inp, tgt, k, config)
            print(f"  Step {step_idx+1}: OK")
        
        print("[OK] v14 long_sequence test passed!")
        return True
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_v14_long_sequence()
    sys.exit(0 if success else 1)
