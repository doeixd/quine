"""
SYSTEMATIC GENERALIZATION Benchmark: QSPN Evolution vs Transformer
==================================================================

Tests whether networks learn ALGORITHMS vs MEMORIZE PATTERNS.

QSPN Versions:
1. QSPN v1 (Baseline)
2. QSPN v2 (Temporal Memory, I/O Split)
3. QSPN v3 (Meta-Learned Plasticity)
4. QSPN v6 (Sparse Routing)
5. QSPN v9 (Targeted Updates, Diamond Core)
6. QSPN v10 (Hippocampal Replay, Apoptosis)
7. QSPN v12 (Bitter Lesson: Massive Sparse Core)
8. QSPN v12b (Neuro-Modulated Sparse Core)
9. QSPN v13 (Dynamic Sparse Routing)
10. QSPN v13b (Columnar Architecture)
11. QSPN v14 (Holographic Resonance)
12. Transformer (Parameter-Matched Baseline)

SYSTEMATIC GENERALIZATION Tasks:
---------------------------------
These require learning abstract algorithms that generalize OUT OF DISTRIBUTION.
Powerful memorization will FAIL.

1. Length Extrapolation: Train on short (3-6), test on long (10-20)
   - Tests: True algorithmic learning vs length-specific memorization

2. Algebraic Manipulation: Learn symbolic algebra rules
   - Tests: Abstract symbolic reasoning (identity, commutativity, associativity)

3. Recursive Fibonacci: Compute fib(n), train on small n, test on large n
   - Tests: Recursive reasoning and extrapolation

4. Hierarchical Sorting: Sort within groups, then sort groups
   - Tests: Compositional hierarchical structure

5. Noisy Parity Chain: XOR over 20 bits with 40% random noise
   - Tests: Robust structured computation under heavy interference

These are designed to expose the difference between:
- Learning the ALGORITHM (systematic generalization)
- Memorizing PATTERNS (will fail on OOD test cases)

"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import time
import json
import traceback
import os
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

# Import Task Definitions
import harder_tasks

# Import Versions
import qspn as v1
import qspn_v2 as v2
import qspn_v3_learned_plasticity as v3
import qspn_v6_sparse_routing as v6
import qspn_v9_refined as v9
import qspn_v10 as v10
import qspn_v12 as v12
import qspn_v12b as v12b
import qspn_v13 as v13
import qspn_v13b as v13b
import qspn_v14 as v14
from transformer_baseline import (
    train_transformer, count_transformer_parameters, 
    match_transformer_to_qspn, TransformerConfig
)

@dataclass
class BenchmarkResult:
    version: str
    task: str
    difficulty: str
    final_accuracy: float
    final_error: float
    node_count: int
    param_count: int
    training_time: float
    epochs: int

def get_param_count(state, version_name):
    """Estimate parameter count based on active connections."""
    if version_name in ["v12", "v12b", "v13", "v13b"]:
        # v12/v12b/v13/v13b use dense matrices but sparse updates
        # We'll count the whole matrix size as per "Bitter Lesson" philosophy
        # W_td + W_bu (approx)
        return state.W_td.size + state.W_bu.size
    
    if version_name == "v14":
        # v14 uses W_receptive + W_action + dendrites
        return state.W_receptive.size + state.W_action.size + \
               state.dendrite_A.size + state.dendrite_B.size 
    
    # For others, count ACTIVE connections
    if hasattr(state, 'active'):
        active_mask = state.active[:, None] & state.active[None, :]
        n_conn = int(jnp.sum(active_mask))
        # W_td, W_bu. Some have W_temporal.
        multiplier = 2
        if hasattr(state, 'W_temporal'):
            multiplier += 1
        return n_conn * multiplier
    return 0

# ============================================================================
# ADAPTERS
# ============================================================================

def run_v1(task, n_epochs=10, seed=42):
    """Adapter for QSPN v1"""
    config = v1.Config(max_nodes=128, n_peripheral=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v1.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            # v1 uses homeostatic [0.5, 0.5] usually
            homeo = jnp.array([0.5, 0.5])
            
            # v1 doesn't explicitly separate input/output arrays in step sig
            # It clamps peripheral nodes.
            # v1 step: step(state, external_input, homeostatic_state, key, config)
            state = v1.step(state, inp, homeo, k, config)
            
            # Prediction check (v1 output is just peripheral nodes?)
            # v1 documentation: "Peripheral nodes (sensory/motor interface)"
            # Task target is next symbol.
            # v1 predictions are on the *same* peripheral nodes for next step?
            # Actually v1 is simpler, let's assume it tries to predict input.
            # But task targets are next step.
            # v1 might be ill-suited for sequence prediction without separate I/O.
            # We'll do our best: check prediction on peripheral nodes.
            preds = v1.compute_predictions(state)[:task.n_symbols]
            target = task.targets[pos]
            
            if jnp.argmax(preds) == jnp.argmax(target):
                correct += 1
            epoch_err += jnp.mean(state.errors[:task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v1", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v1"),
        time.time() - start_time, n_epochs
    )

def run_v2(task, n_epochs=15, seed=42):
    """Adapter for QSPN v2 - with PROPER train/test split"""
    config = v2.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v2.initialize_network(init_key, config)

    start_time = time.time()
    n_train = len(task.inputs)  # TRAIN data only
    steps_per_epoch = min(200, n_train)

    # TRAINING PHASE - train on task.inputs/task.targets ONLY
    for epoch in range(n_epochs):
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])

            state = v2.step(state, inp, tgt, homeo, config, k)

    # EVALUATION PHASE - test on task.test_inputs/task.test_targets
    # CRITICAL: Do NOT train during evaluation (no weight updates)
    test_correct = 0
    test_total = 0
    test_err = 0.0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)

    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]

        # Set input and settle WITHOUT weight updates
        new_vals = state.values.at[:task.n_symbols].set(inp)
        eval_state = state._replace(values=new_vals, prev_values=state.values)
        eval_state = v2.settle(eval_state, tgt, config)

        # Get prediction (no training!)
        preds = v2.get_output_predictions(eval_state, config)
        if jnp.argmax(preds) == jnp.argmax(tgt):
            test_correct += 1
        test_err += jnp.mean(eval_state.errors[task.n_symbols:2*task.n_symbols]**2)
        test_total += 1

        # Continue from this settled state for temporal continuity
        state = eval_state

    final_acc = test_correct / test_total
    final_err = float(test_err / test_total)

    return BenchmarkResult(
        "v2", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v2"),
        time.time() - start_time, n_epochs
    )

def run_v1_FIXED(task, n_epochs=15, seed=42):
    """Adapter for QSPN v1 - with PROPER train/test split"""
    config = v1.Config(max_nodes=128, n_peripheral=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v1.initialize_network(init_key, config)

    start_time = time.time()
    n_train = len(task.inputs)  # TRAIN data only
    steps_per_epoch = min(200, n_train)

    # TRAINING PHASE - train on task.inputs/task.targets ONLY
    for epoch in range(n_epochs):
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            homeo = jnp.array([0.5, 0.5])

            state = v1.step(state, inp, homeo, k, config)

    # EVALUATION PHASE - test on task.test_inputs/task.test_targets
    # CRITICAL: Do NOT train during evaluation (no weight updates)
    test_correct = 0
    test_total = 0
    test_err = 0.0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)

    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]

        # Set input and settle WITHOUT weight updates
        new_values = state.values.at[:task.n_symbols].set(inp)
        eval_state = state._replace(values=new_values)
        eval_state = v1.settle(eval_state, inp, config)

        # Get prediction (no training!)
        preds = v1.compute_predictions(eval_state)[:task.n_symbols]
        if jnp.argmax(preds) == jnp.argmax(tgt):
            test_correct += 1
        test_err += jnp.mean(eval_state.errors[:task.n_symbols]**2)
        test_total += 1

        # Continue from this settled state for temporal continuity
        state = eval_state

    final_acc = test_correct / test_total
    final_err = float(test_err / test_total)

    return BenchmarkResult(
        "v1", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v1"),
        time.time() - start_time, n_epochs
    )

def run_v6_FIXED(task, n_epochs=15, seed=42):
    """Adapter for QSPN v6 (Sparse Routing) - with PROPER train/test split"""
    config = v6.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v6.initialize_sparse_network(init_key, config)

    start_time = time.time()
    n_train = len(task.inputs)  # TRAIN data only
    steps_per_epoch = min(200, n_train)

    # TRAINING PHASE - train on task.inputs/task.targets ONLY
    for epoch in range(n_epochs):
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])

            state = v2.step(state, inp, tgt, homeo, config, k)

    # EVALUATION PHASE - test on task.test_inputs/task.test_targets
    # CRITICAL: Do NOT train during evaluation (no weight updates)
    test_correct = 0
    test_total = 0
    test_err = 0.0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)

    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]

        # Set input and settle WITHOUT weight updates
        new_vals = state.values.at[:task.n_symbols].set(inp)
        eval_state = state._replace(values=new_vals, prev_values=state.values)
        eval_state = v2.settle(eval_state, tgt, config)

        # Get prediction (no training!)
        preds = v2.get_output_predictions(eval_state, config)
        if jnp.argmax(preds) == jnp.argmax(tgt):
            test_correct += 1
        test_err += jnp.mean(eval_state.errors[task.n_symbols:2*task.n_symbols]**2)
        test_total += 1

        # Continue from this settled state for temporal continuity
        state = eval_state

    final_acc = test_correct / test_total
    final_err = float(test_err / test_total)

    return BenchmarkResult(
        "v6", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v6"),
        time.time() - start_time, n_epochs
    )

def run_v9_FIXED(task, n_epochs=15, seed=42):
    """Adapter for QSPN v9 (Refined/Targeted) - with PROPER train/test split"""
    config = v9.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v9.initialize_network(init_key, config)

    start_time = time.time()
    n_train = len(task.inputs)  # TRAIN data only
    steps_per_epoch = min(200, n_train)

    # TRAINING PHASE - train on task.inputs/task.targets ONLY
    for epoch in range(n_epochs):
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])

            # v9 Step includes task_id and target_indices
            out_indices = jnp.arange(task.n_symbols, 2*task.n_symbols)
            state = v9.step(state, inp, tgt, homeo, 1, config, k, out_indices)

    # EVALUATION PHASE - test on task.test_inputs/task.test_targets
    # CRITICAL: Do NOT train during evaluation (no weight updates)
    test_correct = 0
    test_total = 0
    test_err = 0.0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)

    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]

        # Set input and settle WITHOUT weight updates
        new_vals = state.values.at[:task.n_symbols].set(inp)
        eval_state = state._replace(values=new_vals, prev_values=state.values)

        # v9.settle needs target_mask
        target_mask = jnp.zeros(config.max_nodes, dtype=bool)
        target_mask = target_mask.at[task.n_symbols:2*task.n_symbols].set(True)
        eval_state = v9.settle(eval_state, tgt, config, target_mask)

        # Get prediction (no training!)
        preds = v9.get_output_predictions(eval_state, config)
        if jnp.argmax(preds) == jnp.argmax(tgt):
            test_correct += 1
        test_err += jnp.mean(eval_state.errors[task.n_symbols:2*task.n_symbols]**2)
        test_total += 1

        # Continue from this settled state for temporal continuity
        state = eval_state

    final_acc = test_correct / test_total
    final_err = float(test_err / test_total)

    return BenchmarkResult(
        "v9", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v9"),
        time.time() - start_time, n_epochs
    )

def run_v3(task, n_epochs=15, seed=42):
    """Adapter for QSPN v3 (Meta-Learned)"""
    config = v3.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key, p_key = random.split(key, 3)
    state = v3.initialize_network(init_key, config)
    p_params = v3.initialize_plasticity_params(p_key)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])
            
            state = v3.step_v3(state, p_params, inp, tgt, homeo, config, k)
            
            # Meta update every 20 steps
            if i % 20 == 0 and i > 5:
                # Small batch
                idx = jnp.arange(pos, pos+5) % n_steps
                b_in = task.inputs[idx]
                b_tgt = task.targets[idx]
                p_params, _ = v3.meta_update_plasticity(p_params, state, b_in, b_tgt, config)

            preds = v3.get_output_predictions(state, config)
            if jnp.argmax(preds) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v3", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v3"),
        time.time() - start_time, n_epochs
    )

def run_v6(task, n_epochs=15, seed=42):
    """Adapter for QSPN v6 (Sparse Routing)"""
    # Uses v6 init, but v2 step/config mostly
    # v6.initialize_sparse_network
    config = v6.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v6.initialize_sparse_network(init_key, config)
    
    # v6 uses v2 step essentially, but we need to ensure right import
    # The file qspn_v6_sparse_routing.py imports qspn_v2 classes.
    # But it doesn't redefine 'step' globally, it defines 'train_phase'.
    # We can just use v2.step, as the structure is compatible (same NamedTuple layout).
    # Wait, v6 init returns v2.NetworkState.
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])
            
            state = v2.step(state, inp, tgt, homeo, config, k)
            
            preds = v2.get_output_predictions(state, config)
            if jnp.argmax(preds) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v6", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v6"),
        time.time() - start_time, n_epochs
    )

def run_v9(task, n_epochs=15, seed=42):
    """Adapter for QSPN v9 (Refined/Targeted)"""
    config = v9.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v9.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            homeo = jnp.array([0.5, 0.5])
            
            # v9 Step includes task_id and target_indices
            # step(state, current, target, homeostatic, task_id, config, key, target_output_indices=None)
            # For general benchmark, we treat it as Task 1 and target indices as ALL outputs
            out_indices = jnp.arange(task.n_symbols, 2*task.n_symbols) # Output nodes
            state = v9.step(state, inp, tgt, homeo, 1, config, k, out_indices)
            
            preds = v9.get_output_predictions(state, config)
            if jnp.argmax(preds) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v9", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v9"),
        time.time() - start_time, n_epochs
    )

def run_v10(task, n_epochs=15, seed=42):
    """Adapter for QSPN v10 (Hippocampal)"""
    config = v10.Config(max_nodes=128, n_symbols=task.n_symbols)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v10.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            
            state = v10.step(state, inp, tgt, k, config)
            
            preds = v10.get_prediction(state, config)
            if jnp.argmax(preds) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v10", task.name, task.difficulty, final_acc, final_err,
        int(jnp.sum(state.active)), get_param_count(state, "v10"),
        time.time() - start_time, n_epochs
    )

def run_v12(task, n_epochs=15, seed=42):
    """Adapter for QSPN v12 (Bitter Lesson)"""
    config = v12.Config(total_nodes=128, n_symbols=task.n_symbols, active_k=32)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v12.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            
            state = v12.step(state, inp, tgt, k, config)
            
            # v12 pred: dot(values, W_td)
            pred = jnp.dot(state.values, state.W_td)[task.n_symbols:2*task.n_symbols]
            
            if jnp.argmax(pred) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v12", task.name, task.difficulty, final_acc, final_err,
        config.active_k, get_param_count(state, "v12"),
        time.time() - start_time, n_epochs
    )

def run_v12b(task, n_epochs=15, seed=42):
    """Adapter for QSPN v12b (Neuro-Modulated Sparse Core)"""
    config = v12b.Config(total_nodes=128, n_symbols=task.n_symbols, base_k=32)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v12b.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            
            state = v12b.step(state, inp, tgt, k, config)
            
            # v12b pred
            pred = jnp.dot(state.values, state.W_td)[task.n_symbols:2*task.n_symbols]
            
            if jnp.argmax(pred) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v12b", task.name, task.difficulty, final_acc, final_err,
        config.base_k, get_param_count(state, "v12b"),
        time.time() - start_time, n_epochs
    )

def run_v13(task, n_epochs=15, seed=42):
    """Adapter for QSPN v13 (Sparse Core with Dynamic K)"""
    config = v13.Config(total_nodes=128, n_symbols=task.n_symbols, active_k=32)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v13.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            
            state = v13.step(state, inp, tgt, k, config)
            
            # v13 pred
            pred = jnp.dot(state.values, state.W_td)[task.n_symbols:2*task.n_symbols]
            
            if jnp.argmax(pred) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v13", task.name, task.difficulty, final_acc, final_err,
        config.active_k, get_param_count(state, "v13"),
        time.time() - start_time, n_epochs
    )

def run_v13b(task, n_epochs=15, seed=42):
    """Adapter for QSPN v13b (Sparse Core with Dynamic K and Context)"""
    # nodes_per_col must be at least 2*n_symbols to accommodate input+output I/O
    nodes_per_col = max(32, task.n_symbols * 2 + 16)
    config = v13b.Config(n_columns=8, nodes_per_col=nodes_per_col, n_symbols=task.n_symbols, active_k_per_col=4)
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v13b.initialize_network(init_key, config)
    
    start_time = time.time()
    n_steps = len(task.inputs)
    steps_per_epoch = min(200, n_steps)
    
    final_acc = 0.0
    final_err = 0.0
    
    for epoch in range(n_epochs):
        epoch_err = 0.0
        correct = 0
        total = 0
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_steps
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            
            state = v13b.step(state, inp, tgt, k, config)
            
            # v13b pred (Consensus)
            try:
                pred = v13b.get_consensus_prediction(state, config)
            except Exception as e:
                print(f"DEBUG v13b: state.values.shape={state.values.shape}, config.n_symbols={config.n_symbols}")
                raise e
            
            if jnp.argmax(pred) == jnp.argmax(tgt):
                correct += 1
            epoch_err += jnp.mean(state.errors[task.n_symbols:2*task.n_symbols]**2)
            total += 1
            
        final_acc = correct / total
        final_err = float(epoch_err / total)
        
    return BenchmarkResult(
        "v13b", task.name, task.difficulty, final_acc, final_err,
        config.active_k_per_col * config.n_columns, get_param_count(state, "v13b"),
        time.time() - start_time, n_epochs
    )

def run_v14(task, n_epochs=15, seed=42):
    """Adapter for QSPN v14 (Holographic Resonance) - with PROPER train/test split"""
    config = v14.Config(
        d_model=128,
        n_dendrites=8,      # 8x8 = 64 neurons per head
        n_heads=2,          # 2 heads * 64 = 128 total neurons
        active_k=16,        # 16 * 2 heads = 32 total active neurons
        n_symbols=task.n_symbols
    )
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)
    state = v14.initialize_network(init_key, config)

    start_time = time.time()
    n_train = len(task.inputs)  # TRAIN data only
    steps_per_epoch = min(200, n_train)

    # TRAINING PHASE - train on task.inputs/task.targets ONLY
    for epoch in range(n_epochs):
        for i in range(steps_per_epoch):
            key, k = random.split(key)
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            tgt = task.targets[pos]

            state = v14.step(state, inp, tgt, k, config)

    # EVALUATION PHASE - test on task.test_inputs/task.test_targets
    # CRITICAL: Do NOT train during evaluation (no weight updates)
    test_correct = 0
    test_total = 0
    test_err = 0.0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)

    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]

        # Set input and settle WITHOUT weight updates
        new_prev = state.values
        new_vals = state.values.at[:task.n_symbols].set(inp)
        eval_state = state._replace(values=new_vals, prev_values=new_prev)
        eval_state = v14.settle(eval_state, tgt, config)

        # Get prediction (no training!)
        pred = eval_state.values[task.n_symbols:2*task.n_symbols]

        if jnp.argmax(pred) == jnp.argmax(tgt):
            test_correct += 1
        test_err += jnp.mean(eval_state.errors[task.n_symbols:2*task.n_symbols]**2)
        test_total += 1

        # Continue from this settled state for temporal continuity
        state = eval_state

    final_acc = test_correct / test_total
    final_err = float(test_err / test_total)

    return BenchmarkResult(
        "v14", task.name, task.difficulty, final_acc, final_err,
        config.active_k, get_param_count(state, "v14"),
        time.time() - start_time, n_epochs
    )

def run_transformer(task, n_epochs=15, seed=42):
    """Adapter for Transformer Baseline - with PROPER train/test split"""
    target_params = 32000
    config = match_transformer_to_qspn(target_params, task.n_symbols, 64)

    # Train on TRAIN data only
    params, history = train_transformer(
        random.PRNGKey(seed), task.inputs, task.targets, config, n_epochs
    )

    # Now evaluate on TEST data
    from transformer_baseline import evaluate_transformer
    test_acc, test_loss = evaluate_transformer(
        params, task.test_inputs, task.test_targets, config
    )

    return BenchmarkResult(
        "Transformer", task.name, task.difficulty,
        test_acc, test_loss,  # Use TEST accuracy/loss, not train!
        0, count_transformer_parameters(params),
        0.0, n_epochs
    )

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80)
    print("RUNNING QSPN EVOLUTION BENCHMARK")
    print("=" * 80)

    # 1. Setup Tasks
    key = random.PRNGKey(123)
    key, sysgen_key = random.split(key)

    # Get SYSTEMATIC GENERALIZATION tasks - require learning algorithms, not memorizing
    sysgen_tasks = harder_tasks.create_systematic_generalization_tasks(sysgen_key)

    selected_tasks = sysgen_tasks

    print(f"\nSYSTEMATIC GENERALIZATION Tasks:")
    for t in sysgen_tasks:
        print(f"  - {t.name}: {t.description}")

    results = []

    # TEMPORARY: Only test FIXED versions (proper evaluation)
    # v1, v2, v6, v9, and v14 have been fixed to evaluate AFTER training
    # Others still measure accuracy while training (inflated scores)
    versions = [
        ("v1_FIXED", run_v1_FIXED),
        ("v2_FIXED", run_v2),
        ("v6_FIXED", run_v6_FIXED),
        ("v9_FIXED", run_v9_FIXED),
        ("v14_FIXED", run_v14),
        ("Transformer", run_transformer)
    ]

    print("\n*** Testing v1, v2, v6, v9, v14 (FIXED evaluation) and Transformer ***\n")
    
    # Create results dir
    os.makedirs("results_benchmark", exist_ok=True)
    
    for task in selected_tasks:
        print(f"\n--- Task: {task.name} ---")
        for v_name, v_func in versions:
            print(f"Running {v_name}...", end="", flush=True)
            try:
                res = v_func(task)
                results.append(asdict(res))
                print(f" Done. Acc: {res.final_accuracy:.1%}, Time: {res.training_time:.2f}s")
            except Exception as e:
                print(f" FAILED!")
                print("="*40)
                print(f"Error running {v_name} on {task.name}:")
                traceback.print_exc()
                print("="*40)
            
            # Save incrementally
            with open("results_benchmark/all_versions.json", "w") as f:
                json.dump(results, f, indent=2)
    
    print("\nBenchmark complete. Results saved.")

if __name__ == "__main__":
    main()
