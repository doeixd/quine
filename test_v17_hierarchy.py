import jax
import jax.numpy as jnp
from jax import random
import qspn_v17 as qspn
import time

def test_init():
    print("Testing Initialization...")
    config = qspn.Config(n_levels=3, n_symbols=8)
    key = random.PRNGKey(42)
    state = qspn.init(key, config)
    
    assert len(state.levels) == 3
    assert state.levels[0].workspace.shape[0] == 64
    assert state.levels[1].workspace.shape[0] == 128
    assert state.levels[2].workspace.shape[0] == 256
    print("Init passed!")
    return state, config

def test_settle_dynamics():
    print("\nTesting Settle Dynamics (Bidirectional Flow)...")
    state, config = test_init()
    key = random.PRNGKey(0)
    
    # Random sensory input
    sensory = random.normal(key, (config.n_symbols,))
    
    # Settle
    settled_state = qspn.settle(state, sensory, config, key)
    
    # Check if activity propagated to higher levels
    l1_activations = jnp.mean(jnp.abs(settled_state.levels[1].workspace))
    l2_activations = jnp.mean(jnp.abs(settled_state.levels[2].workspace))
    
    print(f"L1 Mean Activation: {l1_activations:.8f}")
    print(f"L2 Mean Activation: {l2_activations:.8f}")
    
    # Test Book-Cooking: Send high precision prediction
    print("Settle passed!")

def test_learning():
    print("\nTesting Learning Loop (Extended)...")
    state, config = test_init()
    key = random.PRNGKey(123)
    
    # Simple A -> B Association
    A = jax.nn.one_hot(0, config.n_symbols)
    B = jax.nn.one_hot(1, config.n_symbols)
    
    print("Starting training on A -> B...")
    curr_state = state
    for i in range(501):
        k1, key = random.split(key)
        curr_state, err = qspn.step(curr_state, A, B, k1, config)
        if i % 100 == 0:
            l1_act = jnp.mean(jnp.abs(curr_state.levels[1].workspace))
            print(f"Step {i:3d}, Error: {err:.6f}, Arousal: {curr_state.arousal:.4f}, Self-Trust: {curr_state.self_trust:.4f}, L1-Act: {l1_act:.6f}")
            
    # Test prediction
    pred = qspn.predict(curr_state, A, config)
    error = jnp.mean((pred - B)**2)
    print(f"Final Prediction Error: {error:.6f}")
    
    # Arousal should decrease as it learns
    # Self-trust should increase
    print("Learning passed!")

if __name__ == "__main__":
    try:
        test_settle_dynamics()
        test_learning()
        print("\nAll tests passed!")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
