"""
QSPN v3b: Stable Learned Plasticity
====================================

A more stable approach to learning centrality-based plasticity:
1. Learn a small neural network that maps centrality → learning rate
2. Use Hebbian-style local learning rules that adapt per-node
3. More gradual meta-updates
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple, Tuple
from functools import partial
import matplotlib.pyplot as plt

from qspn_v2 import (
    Config, NetworkState, initialize_network, settle, update_tracking,
    genesis, decay, get_output_predictions
)


# ============================================================================
# LEARNED PLASTICITY VIA SMALL MLP
# ============================================================================

class PlasticityNetwork(NamedTuple):
    """Small network that maps [centrality, error, activity] → learning rate."""
    W1: jnp.ndarray    # [3, hidden]
    b1: jnp.ndarray    # [hidden]
    W2: jnp.ndarray    # [hidden, 1]
    b2: jnp.ndarray    # [1]


def init_plasticity_network(key: jnp.ndarray, hidden: int = 8) -> PlasticityNetwork:
    """Initialize small MLP for plasticity prediction."""
    k1, k2 = random.split(key)
    
    return PlasticityNetwork(
        W1=random.normal(k1, (3, hidden)) * 0.5,
        b1=jnp.zeros(hidden),
        W2=random.normal(k2, (hidden, 1)) * 0.5,
        b2=jnp.array([0.0]),  # Start with base LR
    )


@jit
def predict_learning_rate(
    net: PlasticityNetwork,
    centrality: jnp.ndarray,
    error: jnp.ndarray, 
    activity: jnp.ndarray,
    base_lr: float
) -> jnp.ndarray:
    """
    Use learned MLP to predict per-node learning rate.
    
    Input features:
    - centrality: How central is this node? (normalized)
    - error: How wrong is this node currently?
    - activity: How active has this node been?
    
    Output: Learning rate multiplier for each node
    """
    # Normalize inputs
    centrality_norm = jnp.clip(centrality / (centrality.max() + 1e-6), 0, 1)
    error_norm = jnp.clip(error, -1, 1)
    activity_norm = jnp.clip(activity, 0, 1)
    
    # Stack features: [n_nodes, 3]
    features = jnp.stack([centrality_norm, error_norm, activity_norm], axis=-1)
    
    # MLP forward
    h = jax.nn.relu(jnp.dot(features, net.W1) + net.b1)
    lr_multiplier = jax.nn.sigmoid(jnp.dot(h, net.W2) + net.b2).squeeze(-1)
    
    # Scale to [0.1, 2.0] range
    lr_multiplier = 0.1 + lr_multiplier * 1.9
    
    return base_lr * lr_multiplier


# ============================================================================
# EVOLUTION STRATEGY FOR LEARNING PLASTICITY
# ============================================================================

def evolve_plasticity(
    key: jnp.ndarray,
    plasticity_net: PlasticityNetwork,
    inputs_batch: jnp.ndarray,
    targets_batch: jnp.ndarray,
    config: Config,
    n_samples: int = 10,
    sigma: float = 0.1
) -> Tuple[PlasticityNetwork, float]:
    """
    Use evolution strategy to find better plasticity parameters.
    
    This is more stable than gradient-based meta-learning for this problem.
    """
    # Generate perturbations
    keys = random.split(key, n_samples + 1)
    
    base_fitness = evaluate_plasticity_fitness(
        plasticity_net, inputs_batch, targets_batch, config, keys[0]
    )
    
    # Perturb each parameter
    perturbations = []
    fitnesses = []
    
    for i in range(n_samples):
        perturbed = PlasticityNetwork(
            W1=plasticity_net.W1 + random.normal(keys[i+1], plasticity_net.W1.shape) * sigma,
            b1=plasticity_net.b1 + random.normal(keys[i+1], plasticity_net.b1.shape) * sigma,
            W2=plasticity_net.W2 + random.normal(keys[i+1], plasticity_net.W2.shape) * sigma,
            b2=plasticity_net.b2 + random.normal(keys[i+1], plasticity_net.b2.shape) * sigma,
        )
        
        fitness = evaluate_plasticity_fitness(
            perturbed, inputs_batch, targets_batch, config, keys[i+1]
        )
        
        perturbations.append(perturbed)
        fitnesses.append(fitness)
    
    # Select best
    best_idx = int(jnp.argmax(jnp.array(fitnesses)))
    
    if fitnesses[best_idx] > base_fitness:
        return perturbations[best_idx], fitnesses[best_idx]
    else:
        return plasticity_net, base_fitness


def evaluate_plasticity_fitness(
    plasticity_net: PlasticityNetwork,
    inputs: jnp.ndarray,
    targets: jnp.ndarray,
    config: Config,
    key: jnp.ndarray
) -> float:
    """Evaluate how well a plasticity network performs."""
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    
    correct = 0
    total = 0
    
    for i in range(min(50, len(inputs))):
        key, step_key = random.split(key)
        
        current = inputs[i]
        target = targets[i]
        
        # Clamp inputs
        n_sym = config.n_symbols
        new_values = state.values.at[:n_sym].set(current)
        homeo_start = 2 * n_sym
        new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
        state = state._replace(values=new_values, prev_values=state.values)
        
        # Settle
        state = settle(state, target, config)
        
        # Get learned LRs
        lr = predict_learning_rate(
            plasticity_net,
            state.centrality,
            state.errors,
            state.values,
            config.base_learning_rate
        )
        
        # Zero LR for input/homeostatic
        lr = jnp.where(state.is_input, 0.0, lr)
        lr = jnp.where(state.is_homeostatic, 0.0, lr)
        lr = lr * state.active
        
        # Update weights
        delta_W_td = jnp.outer(state.values, state.errors * lr)
        delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
        
        new_W_td = state.W_td * config.weight_decay + delta_W_td
        new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
        
        active_mask = state.active[:, None] & state.active[None, :]
        new_W_td = jnp.where(active_mask, new_W_td, 0.0)
        new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
        
        diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
        new_W_td = new_W_td * diag_mask
        new_W_bu = new_W_bu * diag_mask
        
        state = state._replace(W_td=new_W_td, W_bu=new_W_bu)
        
        # Check accuracy
        output_preds = get_output_predictions(state, config)
        if jnp.argmax(output_preds) == jnp.argmax(target):
            correct += 1
        total += 1
    
    return correct / total if total > 0 else 0.0


# ============================================================================
# SIMPLER APPROACH: ADAPTIVE SCALING
# ============================================================================

class AdaptivePlasticity(NamedTuple):
    """Simpler adaptive approach: one scale parameter per node that evolves."""
    node_scales: jnp.ndarray      # Per-node LR multiplier
    centrality_power: float       # What power of centrality to use


def init_adaptive_plasticity(max_nodes: int) -> AdaptivePlasticity:
    """Initialize with uniform scales."""
    return AdaptivePlasticity(
        node_scales=jnp.ones(max_nodes),
        centrality_power=1.0,
    )


@jit 
def compute_adaptive_lr(
    plasticity: AdaptivePlasticity,
    state: NetworkState,
    config: Config
) -> jnp.ndarray:
    """Compute LR using adaptive per-node scales."""
    # Base Quinean formula with learned power
    power = jnp.clip(plasticity.centrality_power, 0.5, 2.0)
    centrality_factor = 1.0 / (1.0 + (state.centrality ** power) * 0.5)
    
    # Per-node learned adjustment
    node_mult = jnp.clip(plasticity.node_scales, 0.2, 3.0)
    
    lr = config.base_learning_rate * node_mult * centrality_factor
    
    # Zero for input/homeostatic/inactive
    lr = jnp.where(state.is_input, 0.0, lr)
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    lr = lr * state.active
    
    return lr


@jit
def update_adaptive_plasticity(
    plasticity: AdaptivePlasticity,
    state: NetworkState,
    config: Config
) -> AdaptivePlasticity:
    """
    Update plasticity based on performance.
    
    Key insight: Nodes that have high persistent error should have HIGHER plasticity
    (need to learn faster). Nodes with low error can reduce plasticity (preserve).
    """
    # Error signal suggests needed learning capacity
    error_signal = state.persistent_error
    
    # Adjust: high error → increase scale, low error → decrease
    adjustment = (error_signal - 0.05) * 0.05
    
    new_scales = plasticity.node_scales + adjustment
    new_scales = jnp.clip(new_scales, 0.2, 3.0)
    
    # Only adjust internal nodes
    internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
    new_scales = jnp.where(internal_mask, new_scales, plasticity.node_scales)
    
    return AdaptivePlasticity(
        node_scales=new_scales,
        centrality_power=plasticity.centrality_power,
    )


# ============================================================================
# COMPARATIVE EXPERIMENT
# ============================================================================

def run_plasticity_comparison():
    """Compare different plasticity approaches."""
    
    print("=" * 70)
    print("COMPARING PLASTICITY APPROACHES")
    print("=" * 70)
    
    key = random.PRNGKey(42)
    
    # Config
    config = Config(
        max_nodes=64,
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.12,
        error_threshold=0.06,
        genesis_prob=0.25,
    )
    
    # Create challenging task: multi-pattern with switching
    pattern_a = jnp.array([0, 1, 2, 3, 2, 1])
    pattern_b = jnp.array([4, 5, 6, 7, 6, 5])
    n_symbols = config.n_symbols
    
    # Train on A, then B, test on both
    def create_data(pattern, n_steps):
        inputs = []
        targets = []
        for i in range(n_steps):
            pos = i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            inputs.append(jax.nn.one_hot(pattern[pos], n_symbols))
            targets.append(jax.nn.one_hot(pattern[next_pos], n_symbols))
        return jnp.stack(inputs), jnp.stack(targets)
    
    data_a_inputs, data_a_targets = create_data(pattern_a, 100)
    data_b_inputs, data_b_targets = create_data(pattern_b, 100)
    
    approaches = [
        ("Fixed Quinean (v2)", "fixed"),
        ("Uniform LR", "uniform"),
        ("Adaptive Plasticity", "adaptive"),
    ]
    
    results = {}
    
    for approach_name, approach_type in approaches:
        print(f"\n  Testing: {approach_name}")
        
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        if approach_type == "adaptive":
            plasticity = init_adaptive_plasticity(config.max_nodes)
        
        # Phase 1: Learn pattern A
        print("    Phase 1: Learning Pattern A...")
        for i in range(100):
            key, step_key = random.split(key)
            current = data_a_inputs[i % len(data_a_inputs)]
            target = data_a_targets[i % len(data_a_targets)]
            
            # Clamp
            new_values = state.values.at[:n_symbols].set(current)
            homeo_start = 2 * n_symbols
            new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
            state = state._replace(values=new_values, prev_values=state.values)
            
            # Settle
            state = settle(state, target, config)
            
            # Compute LR based on approach
            if approach_type == "fixed":
                # Standard Quinean
                lr = config.base_learning_rate / (1.0 + state.centrality * 0.8)
                lr = jnp.where(state.is_input, 0.0, lr)
                lr = jnp.where(state.is_homeostatic, 0.0, lr)
                lr = lr * state.active
            elif approach_type == "uniform":
                lr = jnp.ones(config.max_nodes) * config.base_learning_rate
                lr = jnp.where(state.is_input, 0.0, lr)
                lr = jnp.where(state.is_homeostatic, 0.0, lr)
                lr = lr * state.active
            elif approach_type == "adaptive":
                lr = compute_adaptive_lr(plasticity, state, config)
                plasticity = update_adaptive_plasticity(plasticity, state, config)
            
            # Update weights
            delta_W_td = jnp.outer(state.values, state.errors * lr)
            new_W_td = state.W_td * config.weight_decay + delta_W_td
            active_mask = state.active[:, None] & state.active[None, :]
            new_W_td = jnp.where(active_mask, new_W_td, 0.0)
            new_W_td = new_W_td * (~jnp.eye(config.max_nodes, dtype=bool))
            state = state._replace(W_td=new_W_td)
            
            # Update tracking
            new_persistent = config.persistence_decay * state.persistent_error + (1 - config.persistence_decay) * (state.errors ** 2)
            state = state._replace(persistent_error=new_persistent)
        
        # Test A after phase 1
        correct_a_p1 = 0
        for i in range(len(pattern_a)):
            current = data_a_inputs[i]
            target = data_a_targets[i]
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern_a[(i+1) % len(pattern_a)]:
                correct_a_p1 += 1
        acc_a_p1 = correct_a_p1 / len(pattern_a)
        print(f"      Pattern A accuracy: {acc_a_p1:.1%}")
        
        # Phase 2: Learn pattern B  
        print("    Phase 2: Learning Pattern B...")
        for i in range(100):
            key, step_key = random.split(key)
            current = data_b_inputs[i % len(data_b_inputs)]
            target = data_b_targets[i % len(data_b_targets)]
            
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            state = state._replace(values=new_values, prev_values=state.values)
            state = settle(state, target, config)
            
            if approach_type == "fixed":
                lr = config.base_learning_rate / (1.0 + state.centrality * 0.8)
                lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr) * state.active
            elif approach_type == "uniform":
                lr = jnp.ones(config.max_nodes) * config.base_learning_rate
                lr = jnp.where(state.is_input | state.is_homeostatic, 0.0, lr) * state.active
            elif approach_type == "adaptive":
                lr = compute_adaptive_lr(plasticity, state, config)
                plasticity = update_adaptive_plasticity(plasticity, state, config)
            
            delta_W_td = jnp.outer(state.values, state.errors * lr)
            new_W_td = state.W_td * config.weight_decay + delta_W_td
            active_mask = state.active[:, None] & state.active[None, :]
            new_W_td = jnp.where(active_mask, new_W_td, 0.0)
            new_W_td = new_W_td * (~jnp.eye(config.max_nodes, dtype=bool))
            state = state._replace(W_td=new_W_td)
            
            new_persistent = config.persistence_decay * state.persistent_error + (1 - config.persistence_decay) * (state.errors ** 2)
            state = state._replace(persistent_error=new_persistent)
        
        # Test both patterns
        print("    Phase 3: Testing both patterns...")
        
        correct_a = 0
        for i in range(len(pattern_a)):
            current = data_a_inputs[i]
            target = data_a_targets[i]
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern_a[(i+1) % len(pattern_a)]:
                correct_a += 1
        
        correct_b = 0
        for i in range(len(pattern_b)):
            current = data_b_inputs[i]
            target = data_b_targets[i]
            new_values = state.values.at[:n_symbols].set(current)
            new_values = new_values.at[2*n_symbols:2*n_symbols+2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern_b[(i+1) % len(pattern_b)]:
                correct_b += 1
        
        acc_a = correct_a / len(pattern_a)
        acc_b = correct_b / len(pattern_b)
        forgetting = acc_a_p1 - acc_a
        
        results[approach_name] = {
            'pattern_a_phase1': acc_a_p1,
            'pattern_a_final': acc_a,
            'pattern_b_final': acc_b,
            'forgetting': forgetting,
        }
        
        print(f"      Pattern A: {acc_a:.1%} (forgot {forgetting:.1%})")
        print(f"      Pattern B: {acc_b:.1%}")
        
        if approach_type == "adaptive":
            # Show learned plasticity distribution
            internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
            internal_scales = plasticity.node_scales[internal_mask]
            print(f"      Learned scales: mean={float(jnp.mean(internal_scales)):.2f}, "
                  f"std={float(jnp.std(internal_scales)):.2f}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: PLASTICITY COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Approach':<25} {'A Retained':>12} {'B Learned':>12} {'Forgetting':>12}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<25} {r['pattern_a_final']:>11.1%} {r['pattern_b_final']:>11.1%} {r['forgetting']:>11.1%}")
    
    return results


if __name__ == "__main__":
    results = run_plasticity_comparison()
