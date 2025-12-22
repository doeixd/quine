
import jax
import jax.numpy as jnp
from jax import random
import qspn_v16 as v16
import qspn_v17 as v17
import qspn_v14c as v14c

def test_v16():
    print("Testing v16...")
    config = v16.Config(d_model=64, n_symbols=8)
    key = random.PRNGKey(0)
    state = v16.init(key, config)
    
    # Input: one-hot vector for symbol 0
    input_vec = jax.nn.one_hot(0, 8)
    
    # Predict
    pred = v16.predict(state, input_vec, config)
    
    print(f"v16 Prediction Max: {jnp.max(pred)}")
    print(f"v16 Prediction Mean: {jnp.mean(pred)}")
    print(f"v16 Prediction: {pred}")
    
    # Check if forced to zero (or very close)
    if jnp.max(jnp.abs(pred)) < 1e-3:
        print("FAIL: v16 output suppressed to zero.")
    else:
        print("PASS: v16 output not suppressed.")

def test_v17():
    print("\nTesting v17...")
    config = v17.Config(n_symbols=8, level_sizes=(64, 128), n_levels=2, n_experts=(64, 32))
    key = random.PRNGKey(0)
    state = v17.init(key, config)
    
    input_vec = jax.nn.one_hot(0, 8)
    
    # Predict
    pred = v17.predict(state, input_vec, config)
    
    print(f"v17 Prediction Max: {jnp.max(pred)}")
    print(f"v17 Prediction Mean: {jnp.mean(pred)}")
    print(f"v17 Prediction: {pred}")
    
    if jnp.max(jnp.abs(pred)) < 1e-3:
        print("FAIL: v17 output suppressed to zero.")
    else:
        print("PASS: v17 output not suppressed.")

def test_v14c():
    print("\nTesting v14c...")
    config = v14c.Config(d_model=256, n_symbols=8)
    key = random.PRNGKey(0)
    state = v14c.initialize_network(key, config)
    
    input_vec = jax.nn.one_hot(0, 8)
    
    # Settle with zero target (as in benchmark)
    new_vals = state.values.at[:8].set(input_vec)
    test_s = state._replace(values=new_vals, prev_values=state.values)
    # v14c settle signature: state, target_input, config
    test_s = v14c.settle(test_s, jnp.zeros(8), config, clamp_output=False)
    
    # Prediction is in values[8:16]
    pred = test_s.values[8:16]
    
    print(f"v14c Prediction Max: {jnp.max(pred)}")
    print(f"v14c Prediction Mean: {jnp.mean(pred)}")
    print(f"v14c Prediction: {pred}")
    
    if jnp.max(jnp.abs(pred)) < 1e-3:
        print("FAIL: v14c output suppressed to zero.")
    else:
        print("PASS: v14c output not suppressed.")

if __name__ == "__main__":
    test_v16()
    test_v17()
    test_v14c()
