"""
QSPN v4: Addressing Catastrophic Forgetting
============================================

The core insight: Standard weight updates always overwrite.
Even with centrality-based LR, if ALL nodes can update, old patterns are forgotten.

Solution approaches:
1. EWC-style: Penalize changes to "important" weights
2. Replay: Occasionally practice old patterns  
3. Structural: Use DIFFERENT nodes for different patterns (modular)

This implements #1 and #3 as they're most aligned with Quinean philosophy.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple, Tuple
from functools import partial
import matplotlib.pyplot as plt

from qspn_v2 import (
    Config, NetworkState, initialize_network, settle, 
    get_output_predictions, compute_errors
)


# ============================================================================
# EWC-STYLE IMPORTANCE WEIGHTING
# ============================================================================

class ImportanceWeights(NamedTuple):
    """Track which weights are important for previously learned tasks."""
    W_td_importance: jnp.ndarray   # Fisher information for W_td
    W_bu_importance: jnp.ndarray   # Fisher information for W_bu
    W_td_snapshot: jnp.ndarray     # Weights when task was learned
    W_bu_snapshot: jnp.ndarray


def init_importance_weights(max_nodes: int) -> ImportanceWeights:
    """Initialize with zero importance (nothing learned yet)."""
    return ImportanceWeights(
        W_td_importance=jnp.zeros((max_nodes, max_nodes)),
        W_bu_importance=jnp.zeros((max_nodes, max_nodes)),
        W_td_snapshot=jnp.zeros((max_nodes, max_nodes)),
        W_bu_snapshot=jnp.zeros((max_nodes, max_nodes)),
    )


@jit
def consolidate_task(
    state: NetworkState,
    importance: ImportanceWeights,
    consolidation_strength: float = 1.0
) -> ImportanceWeights:
    """
    After learning a task, consolidate it by marking important weights.
    
    Uses a simple heuristic: weights connected to high-centrality nodes
    and weights that changed a lot are important.
    """
    # Importance ~ centrality of connected nodes * weight magnitude
    centrality_matrix = state.centrality[:, None] + state.centrality[None, :]
    weight_magnitude = jnp.abs(state.W_td) + jnp.abs(state.W_bu)
    
    new_importance = centrality_matrix * weight_magnitude * consolidation_strength
    
    # Accumulate importance (don't reset)
    total_importance = importance.W_td_importance + new_importance
    
    return ImportanceWeights(
        W_td_importance=total_importance,
        W_bu_importance=total_importance,
        W_td_snapshot=state.W_td,
        W_bu_snapshot=state.W_bu,
    )


@jit
def ewc_penalty(
    state: NetworkState,
    importance: ImportanceWeights,
    lambda_ewc: float = 10.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute EWC penalty term that pulls weights toward consolidated snapshot.
    
    Returns penalty to subtract from weight updates.
    """
    # Penalty proportional to: importance * (current - snapshot)^2
    diff_td = state.W_td - importance.W_td_snapshot
    diff_bu = state.W_bu - importance.W_bu_snapshot
    
    penalty_td = lambda_ewc * importance.W_td_importance * diff_td
    penalty_bu = lambda_ewc * importance.W_bu_importance * diff_bu
    
    return penalty_td, penalty_bu


# ============================================================================
# MODULAR APPROACH: SPAWN NEW NODES FOR NEW TASKS
# ============================================================================

@partial(jit, static_argnums=(1,))
def spawn_task_module(
    state: NetworkState,
    config: Config,
    key: jnp.ndarray,
    n_nodes: int = 4
) -> NetworkState:
    """
    Spawn a new "module" of nodes for a new task.
    
    These nodes will be dedicated to the new task, leaving old nodes
    (and their weights) intact.
    """
    # Find first inactive nodes
    inactive_indices = jnp.where(~state.active, size=n_nodes, fill_value=-1)[0]
    
    # Activate them
    new_active = state.active.copy()
    for idx in inactive_indices:
        if idx >= 0:
            new_active = new_active.at[idx].set(True)
    
    # Initialize their weights
    keys = random.split(key, 3)
    
    # Connect new nodes to inputs and outputs
    input_mask = state.is_input
    output_mask = state.is_output
    new_node_mask = new_active & ~state.active  # Newly activated
    
    # Initialize weights for new nodes
    new_W_td = state.W_td
    new_W_bu = state.W_bu
    
    # Random connections from inputs to new nodes
    new_connections = random.normal(keys[0], shape=state.W_td.shape) * 0.3
    new_connections = jnp.where(
        input_mask[:, None] & new_node_mask[None, :],
        new_connections,
        0.0
    )
    new_W_td = new_W_td + new_connections
    
    # Random connections from new nodes to outputs
    new_connections = random.normal(keys[1], shape=state.W_td.shape) * 0.3
    new_connections = jnp.where(
        new_node_mask[:, None] & output_mask[None, :],
        new_connections,
        0.0
    )
    new_W_td = new_W_td + new_connections
    
    return state._replace(active=new_active, W_td=new_W_td, W_bu=new_W_bu)


# ============================================================================
# CENTRALITY-GATED UPDATES
# ============================================================================

@jit
def compute_centrality_gated_lr(
    state: NetworkState,
    base_lr: float,
    gate_threshold: float = 0.5
) -> jnp.ndarray:
    """
    Hard gating: nodes above centrality threshold have ZERO learning rate.
    
    This is more extreme than soft scaling, but might actually protect.
    """
    max_centrality = jnp.maximum(state.centrality.max(), 1.0)
    normalized_centrality = state.centrality / max_centrality
    
    # Hard gate: above threshold = no learning
    gate = (normalized_centrality < gate_threshold).astype(jnp.float32)
    
    # Soft part for nodes below threshold
    soft_lr = base_lr / (1.0 + normalized_centrality * 2.0)
    
    lr = soft_lr * gate
    
    # Zero for special nodes
    lr = jnp.where(state.is_input, 0.0, lr)
    lr = jnp.where(state.is_homeostatic, 0.0, lr)
    lr = lr * state.active
    
    return lr


# ============================================================================
# EXPERIMENT: COMPARE APPROACHES TO CATASTROPHIC FORGETTING
# ============================================================================

def continual_learning_experiment():
    """Test different approaches to preventing catastrophic forgetting."""
    
    print("=" * 70)
    print("CONTINUAL LEARNING: COMPARING ANTI-FORGETTING APPROACHES")
    print("=" * 70)
    
    key = random.PRNGKey(42)
    
    config = Config(
        max_nodes=96,  # More room for modular approach
        n_symbols=8,
        n_homeostatic=2,
        n_initial_core=16,
        settling_steps=15,
        base_learning_rate=0.12,
        weight_decay=0.9999,  # Very slow decay
    )
    
    # Two patterns using completely different symbols
    pattern_a = jnp.array([0, 1, 2, 3])
    pattern_b = jnp.array([4, 5, 6, 7])
    n_symbols = config.n_symbols
    
    def train_phase(state, pattern, n_steps, lr_fn, importance=None, ewc_lambda=0.0):
        """Train on a pattern with given learning rate function."""
        for i in range(n_steps):
            pos = i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            # Clamp
            new_values = state.values.at[:n_symbols].set(current)
            homeo_start = 2 * n_symbols
            new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
            state = state._replace(values=new_values, prev_values=state.values)
            
            # Settle
            state = settle(state, target, config)
            
            # Compute LR
            lr = lr_fn(state)
            
            # Weight update
            delta_W_td = jnp.outer(state.values, state.errors * lr)
            delta_W_bu = jnp.outer(state.errors * lr, state.values) * 0.5
            
            # EWC penalty if applicable
            if importance is not None and ewc_lambda > 0:
                penalty_td, penalty_bu = ewc_penalty(state, importance, ewc_lambda)
                delta_W_td = delta_W_td - penalty_td * 0.01
                delta_W_bu = delta_W_bu - penalty_bu * 0.01
            
            new_W_td = state.W_td * config.weight_decay + delta_W_td
            new_W_bu = state.W_bu * config.weight_decay + delta_W_bu
            
            active_mask = state.active[:, None] & state.active[None, :]
            new_W_td = jnp.where(active_mask, new_W_td, 0.0)
            new_W_bu = jnp.where(active_mask, new_W_bu, 0.0)
            
            diag_mask = ~jnp.eye(config.max_nodes, dtype=bool)
            new_W_td = new_W_td * diag_mask
            new_W_bu = new_W_bu * diag_mask
            
            # Update centrality
            internal_mask = state.active & ~state.is_input & ~state.is_output & ~state.is_homeostatic
            internal_weights = new_W_td * internal_mask[:, None]
            new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
            new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)
            
            state = state._replace(W_td=new_W_td, W_bu=new_W_bu, centrality=new_centrality)
        
        return state
    
    def test_pattern(state, pattern):
        """Test accuracy on a pattern."""
        correct = 0
        for i in range(len(pattern)):
            pos = i
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            new_values = state.values.at[:n_symbols].set(current)
            homeo_start = 2 * n_symbols
            new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern[next_pos]:
                correct += 1
        return correct / len(pattern)
    
    # Define approaches
    approaches = {
        "Uniform LR": lambda s: jnp.where(s.is_input | s.is_homeostatic, 0.0, config.base_learning_rate * s.active),
        "Soft Quinean": lambda s: config.base_learning_rate / (1.0 + s.centrality * 0.8) * s.active * (~s.is_input & ~s.is_homeostatic),
        "Hard Gated (50%)": lambda s: compute_centrality_gated_lr(s, config.base_learning_rate, 0.5),
        "Hard Gated (30%)": lambda s: compute_centrality_gated_lr(s, config.base_learning_rate, 0.3),
    }
    
    results = {}
    
    for approach_name, lr_fn in approaches.items():
        print(f"\n  {approach_name}")
        
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        # Phase 1: Train A
        state = train_phase(state, pattern_a, 200, lr_fn)
        acc_a_p1 = test_pattern(state, pattern_a)
        print(f"    After A: acc_A = {acc_a_p1:.1%}")
        
        # Phase 2: Train B
        state = train_phase(state, pattern_b, 200, lr_fn)
        acc_a_p2 = test_pattern(state, pattern_a)
        acc_b_p2 = test_pattern(state, pattern_b)
        print(f"    After B: acc_A = {acc_a_p2:.1%}, acc_B = {acc_b_p2:.1%}")
        
        results[approach_name] = {
            'a_after_a': acc_a_p1,
            'a_after_b': acc_a_p2,
            'b_after_b': acc_b_p2,
            'forgetting': acc_a_p1 - acc_a_p2,
        }
    
    # Test EWC approach
    print(f"\n  EWC (Elastic Weight Consolidation)")
    key, init_key = random.split(key)
    state = initialize_network(init_key, config)
    importance = init_importance_weights(config.max_nodes)
    
    # Phase 1: Train A
    lr_fn = lambda s: config.base_learning_rate / (1.0 + s.centrality * 0.5) * s.active * (~s.is_input & ~s.is_homeostatic)
    state = train_phase(state, pattern_a, 200, lr_fn)
    acc_a_p1 = test_pattern(state, pattern_a)
    print(f"    After A: acc_A = {acc_a_p1:.1%}")
    
    # Consolidate task A
    importance = consolidate_task(state, importance, consolidation_strength=1.0)
    print(f"    Consolidated. Max importance: {float(importance.W_td_importance.max()):.3f}")
    
    # Phase 2: Train B with EWC
    state = train_phase(state, pattern_b, 200, lr_fn, importance, ewc_lambda=50.0)
    acc_a_p2 = test_pattern(state, pattern_a)
    acc_b_p2 = test_pattern(state, pattern_b)
    print(f"    After B (with EWC): acc_A = {acc_a_p2:.1%}, acc_B = {acc_b_p2:.1%}")
    
    results["EWC"] = {
        'a_after_a': acc_a_p1,
        'a_after_b': acc_a_p2,
        'b_after_b': acc_b_p2,
        'forgetting': acc_a_p1 - acc_a_p2,
    }
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: CATASTROPHIC FORGETTING PREVENTION")
    print("=" * 70)
    print(f"\n{'Approach':<25} {'A after A':>12} {'A after B':>12} {'B after B':>12} {'Forgot':>10}")
    print("-" * 75)
    for name, r in results.items():
        print(f"{name:<25} {r['a_after_a']:>11.1%} {r['a_after_b']:>11.1%} {r['b_after_b']:>11.1%} {r['forgetting']:>9.1%}")
    
    return results


if __name__ == "__main__":
    results = continual_learning_experiment()
