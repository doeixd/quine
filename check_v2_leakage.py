
import jax
import jax.numpy as jnp
from jax import random
import qspn_v2 as v2
import benchmark_all

def check_leakage():
    print("CHECKING v2 LEAKAGE")
    # Mock task
    n_symbols = 8
    inp = jax.nn.one_hot(0, n_symbols)
    tgt = jax.nn.one_hot(1, n_symbols) # Predict 1 given 0
    
    config = v2.Config(max_nodes=64, n_symbols=n_symbols)
    key = random.PRNGKey(42)
    state = v2.initialize_network(key, config)
    
    # Run evaluation step WITH target (as in benchmark_all.py)
    print("\nWith Target Leakage:")
    # Set input
    new_vals = state.values.at[:n_symbols].set(inp)
    eval_state = state._replace(values=new_vals, prev_values=state.values)
    # Settle with target!
    eval_state = v2.settle(eval_state, tgt, config)
    pred_with = v2.get_output_predictions(eval_state, config)
    print(f"  Pred (logit for 1): {pred_with[1]:.4f}")
    print(f"  Pred (logit for 0): {pred_with[0]:.4f}")
    
    # Run evaluation step WITHOUT target (passing zeros)
    print("\nWithout Target Leakage:")
    # Reset state
    state = v2.initialize_network(key, config)
    new_vals = state.values.at[:n_symbols].set(inp)
    eval_state = state._replace(values=new_vals, prev_values=state.values)
    # Settle with zeros!
    dummy_tgt = jnp.zeros(n_symbols)
    eval_state = v2.settle(eval_state, dummy_tgt, config)
    pred_without = v2.get_output_predictions(eval_state, config)
    print(f"  Pred (logit for 1): {pred_without[1]:.4f}")
    print(f"  Pred (logit for 0): {pred_without[0]:.4f}")

    diff = jnp.abs(pred_with - pred_without)
    print(f"\nMax diff: {jnp.max(diff):.4f}")
    if jnp.max(diff) > 0.1:
        print("LEAKAGE CONFIRMED: Target influences prediction!")
    else:
        print("No leakage detected.")

if __name__ == "__main__":
    check_leakage()
