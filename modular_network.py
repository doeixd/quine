"""
Final Fix: Modular Internal Representations
============================================

The problem: All internal nodes activate for all inputs.
The fix: Create dedicated internal "modules" for different input domains.
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import NamedTuple
from functools import partial


class ModularState(NamedTuple):
    values: jnp.ndarray
    W: jnp.ndarray  # Combined weight matrix
    active: jnp.ndarray


def create_modular_network(key, n_symbols=8, internals_per_domain=4):
    """
    Create a modular network where:
    - Inputs 0-3 connect to internal module A (distinct nodes)
    - Inputs 4-7 connect to internal module B (different nodes)
    """
    # Layout:
    # 0-7: inputs
    # 8-15: outputs
    # 16-17: homeostatic (unused)
    # 18-21: module A internals (for inputs 0-3)
    # 22-25: module B internals (for inputs 4-7)
    
    max_nodes = 26
    
    key, k1, k2, k3, k4 = random.split(key, 5)
    
    W = jnp.zeros((max_nodes, max_nodes))
    
    # Module A: Input 0-3 -> Internal 18-21
    for i in range(4):
        W = W.at[i, 18 + i].set(random.normal(k1, ()) * 0.5 + 0.3)
    
    # Module A: Internal 18-21 -> Output 8-11 (dense within module)
    for intern in range(18, 22):
        for out in range(8, 12):
            W = W.at[intern, out].set(random.normal(k2, ()) * 0.2)
    
    # Module B: Input 4-7 -> Internal 22-25
    for i in range(4):
        W = W.at[4 + i, 22 + i].set(random.normal(k3, ()) * 0.5 + 0.3)
    
    # Module B: Internal 22-25 -> Output 12-15 (dense within module)
    for intern in range(22, 26):
        for out in range(12, 16):
            W = W.at[intern, out].set(random.normal(k4, ()) * 0.2)
    
    values = jnp.zeros(max_nodes)
    active = jnp.ones(max_nodes, dtype=bool)
    
    return ModularState(values=values, W=W, active=active)


def forward(state: ModularState, input_vec: jnp.ndarray):
    """Forward pass through modular network."""
    # Clamp input
    values = state.values.at[:8].set(input_vec)
    
    # Propagate through network (simple single step)
    raw = jnp.dot(values, state.W)
    new_values = jax.nn.sigmoid(raw) * state.active
    
    # Keep input clamped
    new_values = new_values.at[:8].set(input_vec)
    
    return state._replace(values=new_values)


def train_step(state: ModularState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, lr=0.1):
    """Train: update weights based on prediction error."""
    # Forward
    state = forward(state, input_vec)
    
    # Compute output predictions and error
    output_preds = state.values[8:16]
    error = target_vec - output_preds
    
    # Simple Hebbian update: dW = input * error * lr
    # Only update weights TO output layer
    values_expanded = state.values[:, None]
    error_at_outputs = jnp.zeros(26).at[8:16].set(error)
    
    delta_W = values_expanded * error_at_outputs[None, :] * lr
    new_W = state.W + delta_W
    
    return state._replace(W=new_W)


def test_accuracy(state: ModularState, pattern: list) -> float:
    correct = 0
    n_sym = 8
    for i in range(len(pattern)):
        input_vec = jnp.zeros(n_sym).at[pattern[i]].set(1.0)
        target_idx = pattern[(i + 1) % len(pattern)]
        
        state_test = forward(state, input_vec)
        output_preds = state_test.values[8:16]
        pred_idx = int(jnp.argmax(output_preds))
        
        if pred_idx == target_idx:
            correct += 1
    return correct / len(pattern)


def run_experiment():
    print("=" * 60)
    print("MODULAR NETWORK: Separate Internals for Each Domain")
    print("=" * 60)
    
    key = random.PRNGKey(42)
    state = create_modular_network(key)
    
    pattern_a = [0, 1, 2, 3]  # Uses outputs 8-11
    pattern_b = [4, 5, 6, 7]  # Uses outputs 12-15
    
    n_sym = 8
    
    # Phase A
    print("\nPhase A: Training on [0,1,2,3]...")
    for _ in range(500):
        for i in range(4):
            inp = jnp.zeros(n_sym).at[pattern_a[i]].set(1.0)
            tgt = jnp.zeros(n_sym).at[pattern_a[(i+1) % 4]].set(1.0)
            state = train_step(state, inp, tgt, lr=0.2)
    
    acc_a = test_accuracy(state, pattern_a)
    print(f"  Pattern A accuracy: {acc_a:.0%}")
    
    # Check module activation
    print("\n  Module check:")
    for inp in [0, 4]:
        input_vec = jnp.zeros(n_sym).at[inp].set(1.0)
        state_test = forward(state, input_vec)
        
        module_a = state_test.values[18:22]
        module_b = state_test.values[22:26]
        
        a_active = int(jnp.sum(module_a > 0.1))
        b_active = int(jnp.sum(module_b > 0.1))
        
        print(f"    Input {inp}: Module A active={a_active}, Module B active={b_active}")
    
    # Phase B
    print("\nPhase B: Training on [4,5,6,7]...")
    for _ in range(500):
        for i in range(4):
            inp = jnp.zeros(n_sym).at[pattern_b[i]].set(1.0)
            tgt = jnp.zeros(n_sym).at[pattern_b[(i+1) % 4]].set(1.0)
            state = train_step(state, inp, tgt, lr=0.2)
    
    acc_a_after = test_accuracy(state, pattern_a)
    acc_b = test_accuracy(state, pattern_b)
    
    print(f"\n  Pattern A: {acc_a_after:.0%} (was {acc_a:.0%}, retained {acc_a_after/acc_a*100 if acc_a > 0 else 0:.0f}%)")
    print(f"  Pattern B: {acc_b:.0%}")
    print(f"  Average: {(acc_a_after + acc_b) / 2:.0%}")
    
    # Baseline: Dense network
    print("\n" + "-" * 60)
    print("BASELINE: Dense (non-modular) network")
    print("-" * 60)
    
    # Dense network - all inputs connect to all internals
    key, k1, k2 = random.split(key, 3)
    W_dense = jnp.zeros((26, 26))
    
    # All inputs -> all internals
    for i in range(8):
        for intern in range(18, 26):
            W_dense = W_dense.at[i, intern].set(random.normal(k1, ()) * 0.3)
    
    # All internals -> all outputs
    for intern in range(18, 26):
        for out in range(8, 16):
            W_dense = W_dense.at[intern, out].set(random.normal(k2, ()) * 0.1)
    
    dense_state = ModularState(values=jnp.zeros(26), W=W_dense, active=jnp.ones(26, dtype=bool))
    
    # Train A
    for _ in range(500):
        for i in range(4):
            inp = jnp.zeros(n_sym).at[pattern_a[i]].set(1.0)
            tgt = jnp.zeros(n_sym).at[pattern_a[(i+1) % 4]].set(1.0)
            dense_state = train_step(dense_state, inp, tgt, lr=0.2)
    
    dense_acc_a = test_accuracy(dense_state, pattern_a)
    print(f"\n  After A: Pattern A = {dense_acc_a:.0%}")
    
    # Train B
    for _ in range(500):
        for i in range(4):
            inp = jnp.zeros(n_sym).at[pattern_b[i]].set(1.0)
            tgt = jnp.zeros(n_sym).at[pattern_b[(i+1) % 4]].set(1.0)
            dense_state = train_step(dense_state, inp, tgt, lr=0.2)
    
    dense_acc_a_after = test_accuracy(dense_state, pattern_a)
    dense_acc_b = test_accuracy(dense_state, pattern_b)
    
    print(f"  After B: Pattern A = {dense_acc_a_after:.0%}")
    print(f"           Pattern B = {dense_acc_b:.0%}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Network Type':<25} {'A Retained':>12} {'B Learned':>12} {'Average':>10}")
    print("-" * 60)
    print(f"{'Modular (separate)':<25} {acc_a_after:>11.0%} {acc_b:>11.0%} {(acc_a_after+acc_b)/2:>9.0%}")
    print(f"{'Dense (shared)':<25} {dense_acc_a_after:>11.0%} {dense_acc_b:>11.0%} {(dense_acc_a_after+dense_acc_b)/2:>9.0%}")


if __name__ == "__main__":
    run_experiment()
