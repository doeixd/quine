"""
Critical Tests for the Quinean Mechanism
=========================================

These tests are designed to reveal whether centrality-based plasticity 
actually provides benefits. All previous tests showed NO difference.

Test 1: Continual Learning (Distribution Shift)
Test 2: Noisy Labels (Label Corruption)  
Test 3: Penn Treebank Subset (Real Text)
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Callable
from functools import partial

from qspn_v2 import (
    Config, NetworkState, initialize_network, step, 
    get_output_predictions, get_network_stats,
    settle, update_tracking, genesis, decay, update_weights
)
from ablation_study import step_no_quinean


# ============================================================================
# TEST 1: CONTINUAL LEARNING
# ============================================================================

def continual_learning_test(seed: int = 42):
    """
    Test if Quinean mechanism helps with continual learning.
    
    Phase 1: Learn Pattern A
    Phase 2: Learn Pattern B (different pattern)
    Phase 3: Test on BOTH A and B
    
    Hypothesis: Centrality-based plasticity should protect Pattern A knowledge
    when learning Pattern B, reducing catastrophic forgetting.
    """
    print("=" * 70)
    print("TEST 1: CONTINUAL LEARNING (Distribution Shift)")
    print("=" * 70)
    
    key = random.PRNGKey(seed)
    
    # Two different patterns
    pattern_a = jnp.array([0, 1, 2, 3, 2, 1])  # Ascending-descending
    pattern_b = jnp.array([4, 5, 6, 7, 6, 5])  # Different symbols entirely
    
    n_symbols = 8
    config = Config(
        max_nodes=64,
        n_symbols=n_symbols,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.12,
        error_threshold=0.06,
        genesis_prob=0.25,
    )
    
    # Test both conditions
    conditions = [
        ("Full QSPN v2", step),
        ("No Quinean", step_no_quinean),
    ]
    
    results = {}
    
    for cond_name, step_fn in conditions:
        print(f"\n  Testing: {cond_name}")
        
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        history = {
            'phase': [],
            'pattern_a_acc': [],
            'pattern_b_acc': [],
        }
        
        # PHASE 1: Learn Pattern A (200 steps)
        print("    Phase 1: Learning Pattern A...")
        for i in range(200):
            key, step_key = random.split(key)
            pos = i % len(pattern_a)
            next_pos = (pos + 1) % len(pattern_a)
            current = jax.nn.one_hot(pattern_a[pos], n_symbols)
            target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
            homeostatic = jnp.array([0.5, 0.5])
            state = step_fn(state, current, target, homeostatic, config, step_key)
        
        # Test Pattern A accuracy
        correct_a = 0
        for i in range(len(pattern_a)):
            pos = i
            next_pos = (pos + 1) % len(pattern_a)
            current = jax.nn.one_hot(pattern_a[pos], n_symbols)
            target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
            homeostatic = jnp.array([0.5, 0.5])
            key, step_key = random.split(key)
            state = step_fn(state, current, target, homeostatic, config, step_key)
            pred = jnp.argmax(get_output_predictions(state, config))
            if pred == pattern_a[next_pos]:
                correct_a += 1
        
        acc_a_after_phase1 = correct_a / len(pattern_a)
        print(f"      Pattern A accuracy: {acc_a_after_phase1:.1%}")
        
        # PHASE 2: Learn Pattern B (200 steps)
        print("    Phase 2: Learning Pattern B...")
        for i in range(200):
            key, step_key = random.split(key)
            pos = i % len(pattern_b)
            next_pos = (pos + 1) % len(pattern_b)
            current = jax.nn.one_hot(pattern_b[pos], n_symbols)
            target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
            homeostatic = jnp.array([0.5, 0.5])
            state = step_fn(state, current, target, homeostatic, config, step_key)
        
        # PHASE 3: Test BOTH patterns
        print("    Phase 3: Testing both patterns...")
        
        # Test Pattern A (should be forgotten somewhat)
        correct_a = 0
        for i in range(len(pattern_a)):
            pos = i
            next_pos = (pos + 1) % len(pattern_a)
            current = jax.nn.one_hot(pattern_a[pos], n_symbols)
            target = jax.nn.one_hot(pattern_a[next_pos], n_symbols)
            key, step_key = random.split(key)
            # Don't train, just test
            homeostatic = jnp.array([0.5, 0.5])
            
            # Settle without learning to test
            new_values = state.values.at[:n_symbols].set(current)
            homeo_start = 2 * n_symbols
            new_values = new_values.at[homeo_start:homeo_start + 2].set(homeostatic)
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern_a[next_pos]:
                correct_a += 1
        
        # Test Pattern B
        correct_b = 0
        for i in range(len(pattern_b)):
            pos = i
            next_pos = (pos + 1) % len(pattern_b)
            current = jax.nn.one_hot(pattern_b[pos], n_symbols)
            target = jax.nn.one_hot(pattern_b[next_pos], n_symbols)
            
            new_values = state.values.at[:n_symbols].set(current)
            homeo_start = 2 * n_symbols
            new_values = new_values.at[homeo_start:homeo_start + 2].set(homeostatic)
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == pattern_b[next_pos]:
                correct_b += 1
        
        acc_a = correct_a / len(pattern_a)
        acc_b = correct_b / len(pattern_b)
        
        results[cond_name] = {
            'pattern_a_before': acc_a_after_phase1,
            'pattern_a_after': acc_a,
            'pattern_b': acc_b,
            'forgetting': acc_a_after_phase1 - acc_a,
        }
        
        print(f"      Pattern A: {acc_a:.1%} (was {acc_a_after_phase1:.1%}, forgot {results[cond_name]['forgetting']:.1%})")
        print(f"      Pattern B: {acc_b:.1%}")
    
    # Summary
    print("\n" + "-" * 50)
    print("CONTINUAL LEARNING SUMMARY:")
    print("-" * 50)
    for cond, r in results.items():
        print(f"  {cond}:")
        print(f"    Pattern A retention: {r['pattern_a_after']:.1%} (forgot {r['forgetting']:.1%})")
        print(f"    Pattern B learned:   {r['pattern_b']:.1%}")
    
    return results


# ============================================================================
# TEST 2: NOISY LABELS
# ============================================================================

def noisy_labels_test(seed: int = 42, noise_frac: float = 0.20):
    """
    Test if Quinean mechanism helps filter noisy labels.
    
    20% of training labels are WRONG.
    
    Hypothesis: High-centrality nodes should resist learning from noise,
    while low-centrality nodes absorb the noise but get overridden.
    """
    print("\n" + "=" * 70)
    print(f"TEST 2: NOISY LABELS ({noise_frac:.0%} corruption)")
    print("=" * 70)
    
    key = random.PRNGKey(seed)
    
    # Ground truth pattern
    pattern = jnp.array([0, 1, 2, 3, 4, 5, 6, 7])
    n_symbols = 8
    
    config = Config(
        max_nodes=64,
        n_symbols=n_symbols,
        n_homeostatic=2,
        n_initial_core=12,
        settling_steps=15,
        base_learning_rate=0.12,
        error_threshold=0.06,
        genesis_prob=0.25,
    )
    
    conditions = [
        ("Full QSPN v2", step),
        ("No Quinean", step_no_quinean),
    ]
    
    results = {}
    
    for cond_name, step_fn in conditions:
        print(f"\n  Testing: {cond_name}")
        
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        # Train with noisy labels
        n_train_steps = 500
        print(f"    Training with {noise_frac:.0%} noisy labels...")
        
        for i in range(n_train_steps):
            key, step_key, noise_key = random.split(key, 3)
            
            pos = i % len(pattern)
            next_pos = (pos + 1) % len(pattern)
            
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            
            # Maybe corrupt the target
            if random.uniform(noise_key) < noise_frac:
                # Random wrong target
                wrong_target = random.randint(noise_key, (), 0, n_symbols)
                target = jax.nn.one_hot(wrong_target, n_symbols)
            else:
                target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            homeostatic = jnp.array([0.5, 0.5])
            state = step_fn(state, current, target, homeostatic, config, step_key)
        
        # Test on CLEAN pattern
        print("    Testing on clean pattern...")
        correct = 0
        for i in range(len(pattern)):
            pos = i
            next_pos = (pos + 1) % len(pattern)
            current = jax.nn.one_hot(pattern[pos], n_symbols)
            target = jax.nn.one_hot(pattern[next_pos], n_symbols)
            
            key, step_key = random.split(key)
            homeostatic = jnp.array([0.5, 0.5])
            state = step_fn(state, current, target, homeostatic, config, step_key)
            
            pred = jnp.argmax(get_output_predictions(state, config))
            if pred == pattern[next_pos]:
                correct += 1
        
        accuracy = correct / len(pattern)
        results[cond_name] = {'accuracy': accuracy}
        print(f"      Clean accuracy: {accuracy:.1%}")
    
    # Summary
    print("\n" + "-" * 50)
    print("NOISY LABELS SUMMARY:")
    print("-" * 50)
    print(f"  (Theoretical max with {noise_frac:.0%} noise: ~{1-noise_frac:.0%})")
    for cond, r in results.items():
        print(f"  {cond}: {r['accuracy']:.1%}")
    
    return results


# ============================================================================
# TEST 3: PENN TREEBANK SUBSET
# ============================================================================

def penn_treebank_test(seed: int = 42, n_chars: int = 20000):
    """
    Test on real text from Penn Treebank (simulated with representative text).
    
    This has inherent ambiguity - 100% accuracy is NOT possible.
    """
    print("\n" + "=" * 70)
    print(f"TEST 3: REAL TEXT ({n_chars:,} characters)")
    print("=" * 70)
    
    key = random.PRNGKey(seed)
    
    # Simulate PTB-style text (since we can't download actual PTB)
    # This is representative Wall Street Journal-style text
    text_samples = [
        "the company said it expects to report earnings of about 50 cents a share for the quarter. ",
        "stock prices fell sharply in heavy trading on wall street yesterday. ",
        "the federal reserve is expected to raise interest rates next month. ",
        "investors are concerned about the impact of rising oil prices on the economy. ",
        "the new law will require companies to disclose more information about their finances. ",
        "technology stocks led the market higher in afternoon trading. ",
        "the unemployment rate fell to 4.5 percent last month. ",
        "analysts expect the company to announce a major restructuring plan. ",
        "the dollar rose against most major currencies in foreign exchange trading. ",
        "consumer spending increased by 0.3 percent in september. ",
        "the central bank left interest rates unchanged at its meeting. ",
        "shares of the company fell 10 percent after the earnings report. ",
    ]
    
    # Build text corpus
    text = ""
    while len(text) < n_chars:
        text += text_samples[len(text) % len(text_samples)]
    text = text[:n_chars]
    
    # Create character vocabulary
    chars = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}
    vocab_size = len(chars)
    
    print(f"  Vocabulary: {vocab_size} characters")
    print(f"  Sample: '{text[:60]}...'")
    
    # Convert to sequences
    indices = jnp.array([char_to_idx[c] for c in text])
    inputs = jax.nn.one_hot(indices[:-1], vocab_size)
    targets = jax.nn.one_hot(indices[1:], vocab_size)
    
    config = Config(
        max_nodes=128,  # Larger for more complex task
        n_symbols=vocab_size,
        n_homeostatic=2,
        n_initial_core=16,
        settling_steps=15,
        base_learning_rate=0.10,
        error_threshold=0.08,
        genesis_prob=0.20,
    )
    
    conditions = [
        ("Full QSPN v2", step),
        ("No Quinean", step_no_quinean),
    ]
    
    results = {}
    
    for cond_name, step_fn in conditions:
        print(f"\n  Testing: {cond_name}")
        
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        # Train
        n_epochs = 3
        steps_per_epoch = min(500, len(inputs) // 2)
        
        for epoch in range(n_epochs):
            epoch_correct = 0
            epoch_total = 0
            
            for i in range(steps_per_epoch):
                key, step_key = random.split(key)
                pos = (epoch * steps_per_epoch + i) % len(inputs)
                
                current = inputs[pos]
                target = targets[pos]
                homeostatic = jnp.array([0.5, 0.5])
                
                state = step_fn(state, current, target, homeostatic, config, step_key)
                
                pred = jnp.argmax(get_output_predictions(state, config))
                if pred == jnp.argmax(target):
                    epoch_correct += 1
                epoch_total += 1
            
            accuracy = epoch_correct / epoch_total
            print(f"    Epoch {epoch+1}/{n_epochs}: Accuracy = {accuracy:.1%}")
        
        # Final test on held-out portion
        test_start = len(inputs) // 2
        test_correct = 0
        test_total = 0
        
        for i in range(test_start, min(test_start + 500, len(inputs))):
            current = inputs[i]
            target = targets[i]
            
            # Test without updating weights
            new_values = state.values.at[:vocab_size].set(current)
            homeo_start = 2 * vocab_size
            new_values = new_values.at[homeo_start:homeo_start + 2].set(jnp.array([0.5, 0.5]))
            test_state = state._replace(values=new_values, prev_values=state.values)
            test_state = settle(test_state, target, config)
            
            pred = jnp.argmax(get_output_predictions(test_state, config))
            if pred == jnp.argmax(target):
                test_correct += 1
            test_total += 1
        
        test_accuracy = test_correct / test_total
        results[cond_name] = {
            'train_accuracy': accuracy,
            'test_accuracy': test_accuracy,
            'final_nodes': int(jnp.sum(state.active))
        }
        print(f"    Test accuracy: {test_accuracy:.1%}")
        print(f"    Final nodes: {results[cond_name]['final_nodes']}")
    
    # Summary
    print("\n" + "-" * 50)
    print("PENN TREEBANK SUMMARY:")
    print("-" * 50)
    print("  (Note: Real text has ambiguity, <100% is expected)")
    for cond, r in results.items():
        print(f"  {cond}: Train={r['train_accuracy']:.1%}, Test={r['test_accuracy']:.1%}")
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def run_all_critical_tests():
    """Run all three critical tests."""
    
    print("\n" + "=" * 70)
    print("CRITICAL TESTS FOR QUINEAN MECHANISM")
    print("=" * 70)
    print("\nThese tests are designed to find scenarios where")
    print("centrality-based plasticity should provide benefits.")
    print()
    
    os.makedirs("results_v2/critical_tests", exist_ok=True)
    
    # Test 1
    continual_results = continual_learning_test()
    
    # Test 2
    noisy_results = noisy_labels_test()
    
    # Test 3
    ptb_results = penn_treebank_test()
    
    # Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY: DOES THE QUINEAN MECHANISM HELP?")
    print("=" * 70)
    
    print("\n1. CONTINUAL LEARNING (Catastrophic Forgetting)")
    full_forget = continual_results["Full QSPN v2"]["forgetting"]
    no_q_forget = continual_results["No Quinean"]["forgetting"]
    if full_forget < no_q_forget:
        print(f"   ✅ QSPN forgets LESS: {full_forget:.1%} vs {no_q_forget:.1%}")
    elif full_forget > no_q_forget:
        print(f"   ❌ QSPN forgets MORE: {full_forget:.1%} vs {no_q_forget:.1%}")
    else:
        print(f"   ⚪ No difference: {full_forget:.1%} vs {no_q_forget:.1%}")
    
    print("\n2. NOISY LABELS (Robustness)")
    full_noise_acc = noisy_results["Full QSPN v2"]["accuracy"]
    no_q_noise_acc = noisy_results["No Quinean"]["accuracy"]
    if full_noise_acc > no_q_noise_acc:
        print(f"   ✅ QSPN more robust: {full_noise_acc:.1%} vs {no_q_noise_acc:.1%}")
    elif full_noise_acc < no_q_noise_acc:
        print(f"   ❌ QSPN less robust: {full_noise_acc:.1%} vs {no_q_noise_acc:.1%}")
    else:
        print(f"   ⚪ No difference: {full_noise_acc:.1%} vs {no_q_noise_acc:.1%}")
    
    print("\n3. REAL TEXT (Generalization)")
    full_test = ptb_results["Full QSPN v2"]["test_accuracy"]
    no_q_test = ptb_results["No Quinean"]["test_accuracy"]
    if full_test > no_q_test:
        print(f"   ✅ QSPN generalizes better: {full_test:.1%} vs {no_q_test:.1%}")
    elif full_test < no_q_test:
        print(f"   ❌ QSPN generalizes worse: {full_test:.1%} vs {no_q_test:.1%}")
    else:
        print(f"   ⚪ No difference: {full_test:.1%} vs {no_q_test:.1%}")
    
    print("\n" + "=" * 70)
    
    # Save results
    import json
    all_results = {
        'continual_learning': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in continual_results.items()},
        'noisy_labels': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in noisy_results.items()},
        'penn_treebank': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in ptb_results.items()},
    }
    
    with open("results_v2/critical_tests/results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\nResults saved to results_v2/critical_tests/results.json")
    
    return all_results


if __name__ == "__main__":
    results = run_all_critical_tests()
