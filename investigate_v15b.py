
import jax
import jax.numpy as jnp
from jax import random
import qspn_v15b as v15b
import harder_tasks

def debug_v15b_identity():
    print("DEBUGGING v15b on Identity Task")
    key = random.PRNGKey(42)
    
    # Create simple identity task
    # Symbol 0 -> 0 repeated
    n_symbols = 8
    inp = jax.nn.one_hot(0, n_symbols)
    tgt = jax.nn.one_hot(0, n_symbols)
    
    config = v15b.Config(
        d_model=64,
        n_experts=256,
        n_keys=32,
        active_k=4,
        n_symbols=n_symbols,
        base_lr=0.5 # Boost LR to see if it learns
    )
    
    state = v15b.init(key, config)
    
    print(f"Initial Prediction: {v15b.predict(state, inp, config)[:4]}...")
    
    prev_loss = 100.0
    for i in range(50):
        key, k = random.split(key)
        state, loss = v15b.step(state, inp, tgt, k, config)
        if i % 10 == 0:
            pred = v15b.predict(state, inp, config)
            err = jnp.mean((pred - tgt)**2)
            print(f"Step {i}: Loss={loss:.4f}, EvalErr={err:.4f}, Arousal={state.arousal:.4f}")
            print(f"  Pred[0]: {pred[0]:.4f}")

    final_pred = v15b.predict(state, inp, config)
    print(f"Final Prediction: {final_pred[:4]}...")
    print(f"Argmax: {jnp.argmax(final_pred)}")

if __name__ == "__main__":
    debug_v15b_identity()
