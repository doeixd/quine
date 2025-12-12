"""
Task suite for evaluating QSPN and baseline models.

Each task tests different aspects of sequence learning:
- Simple patterns (baseline)
- Multi-pattern switching (model selection)
- Hierarchical structure (compositional learning)
- Noisy patterns (robustness)
- Long-range dependencies (memory)
- Contextual prediction (context-sensitive representations)
"""

import jax
import jax.numpy as jnp
from jax import random
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Task:
    """Task specification for sequence learning."""
    name: str
    inputs: jnp.ndarray          # Shape: [n_steps, n_symbols] one-hot
    targets: jnp.ndarray         # Shape: [n_steps, n_symbols] one-hot (next symbol)
    difficulty: str              # 'easy', 'medium', 'hard'
    description: str             # Human-readable description
    optimal_error: float         # Theoretical minimum error (for noisy tasks)


def simple_sequence_task(key: jnp.ndarray, n_steps: int = 600,
                        n_symbols: int = 8, pattern_length: int = 6) -> Task:
    """
    Simple repeating pattern - baseline task.

    Example: [0, 1, 2, 3, 2, 1] repeating

    Tests: Basic pattern learning capability.
    """
    # Create a simple pattern
    pattern = jnp.arange(pattern_length) % n_symbols

    # Repeat to fill n_steps
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    sequence = jnp.tile(pattern, n_repeats)[:n_steps]

    # Create inputs (current symbol) and targets (next symbol)
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='simple_sequence',
        inputs=inputs,
        targets=targets,
        difficulty='easy',
        description=f'Simple repeating pattern of length {pattern_length}',
        optimal_error=0.0
    )


def multi_pattern_task(key: jnp.ndarray, n_steps: int = 900,
                      n_symbols: int = 8, switch_interval: int = 150) -> Task:
    """
    Multiple patterns that switch periodically.

    Pattern A for switch_interval steps, then Pattern B, then Pattern C, repeat.

    Tests: Can the network maintain multiple internal models and switch between them?
    """
    # Define multiple patterns
    patterns = [
        jnp.array([0, 1, 2, 3]),        # Simple ascending
        jnp.array([3, 2, 1, 0]),        # Simple descending
        jnp.array([0, 2, 1, 3]),        # Interleaved
    ]

    # Build sequence that switches between patterns
    sequence = []
    pattern_idx = 0
    for step in range(n_steps):
        if step % switch_interval == 0 and step > 0:
            pattern_idx = (pattern_idx + 1) % len(patterns)

        pattern = patterns[pattern_idx]
        pos_in_pattern = step % len(pattern)
        sequence.append(pattern[pos_in_pattern])

    sequence = jnp.array(sequence)

    # Create inputs and targets
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='multi_pattern',
        inputs=inputs,
        targets=targets,
        difficulty='medium',
        description=f'3 patterns switching every {switch_interval} steps',
        optimal_error=0.0
    )


def hierarchical_task(key: jnp.ndarray, n_steps: int = 800,
                     n_symbols: int = 8) -> Task:
    """
    Hierarchical/nested structure: chunks within chunks.

    Example: [[A B] [C D]] [[A B] [C D]] [[E F] [G H]] [[E F] [G H]]
    Structure: 2-element chunks forming 2-chunk superchunks

    Tests: Can the network develop hierarchical representations?
    """
    # Level 1: Base pairs
    pairs = [
        jnp.array([0, 1]),
        jnp.array([2, 3]),
        jnp.array([4, 5]),
        jnp.array([6, 7]),
    ]

    # Level 2: Super-chunks (2 pairs repeated twice)
    super_chunk_1 = jnp.concatenate([pairs[0], pairs[1]])
    super_chunk_2 = jnp.concatenate([pairs[2], pairs[3]])

    # Full pattern: each super-chunk repeated twice
    full_pattern = jnp.concatenate([
        super_chunk_1, super_chunk_1,
        super_chunk_2, super_chunk_2
    ])

    # Repeat to fill n_steps
    n_repeats = (n_steps + len(full_pattern) - 1) // len(full_pattern)
    sequence = jnp.tile(full_pattern, n_repeats)[:n_steps]

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='hierarchical',
        inputs=inputs,
        targets=targets,
        difficulty='medium',
        description='Nested structure: pairs -> superchunks -> pattern',
        optimal_error=0.0
    )


def noisy_pattern_task(key: jnp.ndarray, n_steps: int = 600,
                      n_symbols: int = 8, noise_prob: float = 0.15) -> Task:
    """
    Regular pattern with random noise injected.

    At each step, with probability noise_prob, emit random symbol instead of pattern symbol.

    Tests: Can the network maintain beliefs despite occasional contradictions?
    """
    # Base pattern
    pattern = jnp.array([0, 1, 2, 3, 2, 1])

    # Repeat pattern
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    clean_sequence = jnp.tile(pattern, n_repeats)[:n_steps]

    # Add noise
    key, subkey = random.split(key)
    noise_mask = random.bernoulli(subkey, noise_prob, shape=(n_steps,))

    key, subkey = random.split(key)
    random_symbols = random.randint(subkey, shape=(n_steps,), minval=0, maxval=n_symbols)

    # Apply noise: where noise_mask is True, use random symbol
    sequence = jnp.where(noise_mask, random_symbols, clean_sequence)

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    # Optimal error is non-zero due to noise
    # In noisy positions, prediction is impossible → error = 1 - 1/n_symbols (random guessing)
    optimal_error = noise_prob * (1.0 - 1.0 / n_symbols)

    return Task(
        name='noisy_pattern',
        inputs=inputs,
        targets=targets,
        difficulty='medium',
        description=f'Regular pattern with {noise_prob*100:.0f}% noise',
        optimal_error=optimal_error
    )


def long_range_task(key: jnp.ndarray, n_steps: int = 600,
                   n_symbols: int = 8, gap: int = 5) -> Task:
    """
    Long-range dependencies: symbol at position t determines symbol at position t+gap.

    Rule: If you see symbol i at position t, then at position t+gap you'll see symbol (i+1) % n_symbols.

    Tests: Can internal nodes maintain state over multiple timesteps?
    """
    key, subkey = random.split(key)
    # Initialize with random symbols
    sequence = random.randint(subkey, shape=(n_steps,), minval=0, maxval=n_symbols)

    # Apply long-range rule
    for t in range(n_steps - gap):
        symbol_at_t = sequence[t]
        # Symbol at t+gap is determined by symbol at t
        next_symbol = (symbol_at_t + 1) % n_symbols
        sequence = sequence.at[t + gap].set(next_symbol)

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='long_range',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description=f'Symbol at t predicts symbol at t+{gap}',
        optimal_error=0.0
    )


def contextual_task(key: jnp.ndarray, n_steps: int = 600,
                   n_symbols: int = 8) -> Task:
    """
    Context-dependent prediction: same symbol means different things in different contexts.

    Rules:
    - Context A: [0, 1, 2]  (after 0, comes 1; after 1, comes 2)
    - Context B: [0, 3, 4]  (after 0, comes 3; after 3, comes 4)

    The symbol 0 predicts either 1 or 3 depending on previous context.

    Tests: Context-sensitive internal representations.
    """
    context_a = jnp.array([0, 1, 2])
    context_b = jnp.array([0, 3, 4])

    # Alternate between contexts
    sequence = []
    for i in range(n_steps // (len(context_a) + len(context_b)) + 1):
        sequence.extend(context_a.tolist())
        sequence.extend(context_b.tolist())

    sequence = jnp.array(sequence[:n_steps])

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='contextual',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description='Context-dependent: 0->1 in context A, 0->3 in context B',
        optimal_error=0.0
    )


def create_all_tasks(key: jnp.ndarray) -> list[Task]:
    """
    Create all tasks in the suite.

    Args:
        key: JAX random key

    Returns:
        List of Task objects
    """
    keys = random.split(key, 6)

    tasks = [
        simple_sequence_task(keys[0]),
        multi_pattern_task(keys[1]),
        hierarchical_task(keys[2]),
        noisy_pattern_task(keys[3]),
        long_range_task(keys[4]),
        contextual_task(keys[5]),
    ]

    return tasks


def evaluate_predictions(predictions: jnp.ndarray, targets: jnp.ndarray) -> dict:
    """
    Evaluate prediction quality.

    Args:
        predictions: Model predictions [n_steps, n_symbols] (probabilities or logits)
        targets: Ground truth [n_steps, n_symbols] (one-hot)

    Returns:
        Dictionary of metrics
    """
    # Convert predictions to probabilities if needed
    if predictions.max() > 1.0 or predictions.min() < 0.0:
        predictions = jax.nn.softmax(predictions, axis=-1)

    # Mean squared error
    mse = jnp.mean((predictions - targets) ** 2)

    # Cross-entropy
    eps = 1e-10
    ce = -jnp.mean(jnp.sum(targets * jnp.log(predictions + eps), axis=-1))

    # Accuracy (correct if argmax matches)
    pred_labels = jnp.argmax(predictions, axis=-1)
    target_labels = jnp.argmax(targets, axis=-1)
    accuracy = jnp.mean(pred_labels == target_labels)

    return {
        'mse': float(mse),
        'cross_entropy': float(ce),
        'accuracy': float(accuracy)
    }
