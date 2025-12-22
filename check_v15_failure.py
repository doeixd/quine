
import jax
import jax.numpy as jnp
from jax import random
import qspn_v15b as v15b
import harder_tasks

def debug_failure():
    print("debugging v15b failure...")
    
    # Recreate the task from verify_benchmark.py
    key = random.PRNGKey(42)
    # Note: verify_benchmark calls trivial_identity_task(key) directly
    # harder_tasks.trivial_identity_task splits the key internally
    task = harder_tasks.trivial_identity_task(key)
    
    train_inputs = task.inputs
    train_symbol_idx = jnp.argmax(train_inputs[0])
    print(f"Train Symbol: {train_symbol_idx}")
    
    # Init model
    config = v15b.Config(
        d_model=64,
        n_experts=256,
        n_keys=32,
        active_k=4,
        n_symbols=task.n_symbols
    )
    seed = 42
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v15b.init(init_key, config)
    
    # Run 1 epoch
    print("Running training step...")
    inp = task.inputs[0]
    tgt = task.targets[0]
    
    # Trace values inside step
    # We can't easily hook into jit, so we run non-jitted step if we modify v15b,
    # or just observe inputs/outputs here.
    
    k = random.PRNGKey(100)
    
    # Check pre-step prediction (should be ~0 or random)
    pred_0 = v15b.predict(state, inp, config)
    print(f"Pre-train Pred: {pred_0[:4]}... Argmax: {jnp.argmax(pred_0)}")
    
    # Run Step
    state_new, loss = v15b.step(state, inp, tgt, k, config)
    print(f"Step Loss: {loss}")
    
    # Check post-step prediction
    pred_1 = v15b.predict(state_new, inp, config)
    print(f"Post-train Pred: {pred_1[:4]}... Argmax: {jnp.argmax(pred_1)}")
    
    # Check weight update
    print(f"W_in change: {jnp.mean(jnp.abs(state_new.W_in - state.W_in))}")
    print(f"W_out change: {jnp.mean(jnp.abs(state_new.W_out - state.W_out))}")

if __name__ == "__main__":
    debug_failure()
