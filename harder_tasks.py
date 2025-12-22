"""
Harder Synthetic Tasks for QSPN v2
===================================

Tests scalability and robustness with:
1. More symbols (20+)
2. Longer sequences (2000+ steps)
3. More complex patterns
4. Higher noise levels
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
    inputs: jnp.ndarray      # [n_steps, n_symbols] one-hot (TRAIN data)
    targets: jnp.ndarray     # [n_steps, n_symbols] one-hot (TRAIN data)
    test_inputs: jnp.ndarray      # [n_test_steps, n_symbols] one-hot (TEST data)
    test_targets: jnp.ndarray     # [n_test_steps, n_symbols] one-hot (TEST data)
    difficulty: str          # 'easy', 'medium', 'hard', 'extreme'
    description: str
    optimal_error: float     # Theoretical minimum (for noisy tasks)
    n_symbols: int           # Vocabulary size


# ============================================================================
# HARDER TASKS
# ============================================================================

def large_vocab_sequence(key: jnp.ndarray, n_symbols: int = 26, 
                         pattern_length: int = 10, n_steps: int = 2000) -> Task:
    """
    Large vocabulary with longer patterns.
    
    Like the simple task but with 26 symbols (alphabet) and longer patterns.
    Tests: Can the network scale to larger state spaces?
    """
    # Create a random repeating pattern
    key, pattern_key = random.split(key)
    pattern = random.randint(pattern_key, (pattern_length,), 0, n_symbols)
    
    # Repeat pattern
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    sequence = jnp.tile(pattern, n_repeats)[:n_steps]
    
    # Create inputs (current) and targets (next)
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)
    
    return Task(
        name=f'large_vocab_{n_symbols}',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description=f'{n_symbols} symbols, pattern length {pattern_length}',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def long_sequence_task(key: jnp.ndarray, n_symbols: int = 8,
                       n_steps: int = 5000) -> Task:
    """
    Very long sequence to test memory and stability.
    
    Tests: Can the network maintain learning over thousands of steps?
    """
    # Multiple patterns that cycle
    patterns = [
        jnp.array([0, 1, 2, 3, 2, 1]),
        jnp.array([4, 5, 6, 7, 6, 5]),
        jnp.array([0, 2, 4, 6, 4, 2]),
        jnp.array([1, 3, 5, 7, 5, 3]),
    ]
    
    # Each pattern appears for 200 steps
    segment_length = 200
    sequence = []
    pattern_idx = 0
    
    for i in range(0, n_steps, segment_length):
        pattern = patterns[pattern_idx % len(patterns)]
        repeats = (segment_length + len(pattern) - 1) // len(pattern)
        segment = jnp.tile(pattern, repeats)[:segment_length]
        sequence.append(segment)
        pattern_idx += 1
    
    sequence = jnp.concatenate(sequence)[:n_steps]
    
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)
    
    return Task(
        name='long_sequence',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description=f'{n_steps} steps, 4 alternating patterns',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def high_noise_task(key: jnp.ndarray, n_symbols: int = 8,
                    n_steps: int = 1000, noise_prob: float = 0.3) -> Task:
    """
    Pattern with 30% noise - very challenging.
    
    Tests: Can the network learn despite frequent contradictions?
    """
    pattern = jnp.array([0, 1, 2, 3, 4, 5, 6, 7])
    
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    clean_sequence = jnp.tile(pattern, n_repeats)[:n_steps]
    
    # Add noise
    key, noise_key = random.split(key)
    noise_mask = random.uniform(noise_key, (n_steps,)) < noise_prob
    
    key, random_key = random.split(key)
    random_symbols = random.randint(random_key, (n_steps,), 0, n_symbols)
    
    sequence = jnp.where(noise_mask, random_symbols, clean_sequence)
    
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(clean_sequence, -1), n_symbols)  # Target is still clean!
    
    return Task(
        name='high_noise_30pct',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description=f'30% noise injection, must learn underlying pattern',
        optimal_error=noise_prob * 0.5,  # Approximate
        n_symbols=n_symbols
    )


def very_long_range_task(key: jnp.ndarray, n_symbols: int = 8,
                         n_steps: int = 1000, gap: int = 20) -> Task:
    """
    Long-range dependencies with gap of 20 steps.
    
    Much harder than the 5-step gap in original tasks.
    Tests: Can internal nodes maintain state over many timesteps?
    """
    # Generate random base sequence
    key, seq_key = random.split(key)
    base = random.randint(seq_key, (n_steps,), 0, n_symbols)
    
    # Target is base shifted by gap
    targets_idx = jnp.roll(base, -gap)
    
    inputs = jax.nn.one_hot(base, n_symbols)
    targets = jax.nn.one_hot(targets_idx, n_symbols)
    
    return Task(
        name=f'long_range_gap{gap}',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description=f'Predict symbol {gap} steps ahead',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def nested_hierarchy_task(key: jnp.ndarray, n_symbols: int = 16,
                          n_steps: int = 1600) -> Task:
    """
    Three-level nested hierarchy.
    
    Structure: [[[a b] [c d]] [[e f] [g h]]] repeated
    Tests: Can the network develop multi-level representations?
    """
    # Level 1: pairs (2 symbols)
    # Level 2: quad (2 pairs = 4 symbols)  
    # Level 3: octet (2 quads = 8 symbols)
    
    # Create hierarchical pattern
    octet1 = jnp.array([0, 1, 2, 3, 4, 5, 6, 7])
    octet2 = jnp.array([8, 9, 10, 11, 12, 13, 14, 15])
    
    # Pattern: octet1, octet1, octet2, octet2 (shows structure)
    full_pattern = jnp.concatenate([octet1, octet1, octet2, octet2])
    
    n_repeats = (n_steps + len(full_pattern) - 1) // len(full_pattern)
    sequence = jnp.tile(full_pattern, n_repeats)[:n_steps]
    
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)
    
    return Task(
        name='nested_hierarchy',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description='3-level nested structure with 16 symbols',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def compositional_task(key: jnp.ndarray, n_symbols: int = 12,
                       n_steps: int = 1200) -> Task:
    """
    Compositional patterns: combines multiple rules.
    
    Rule 1: After 0,1,2, next is 3
    Rule 2: After 4,5,6, next is 7
    Rule 3: After 8,9,10, next is 11
    
    Tests: Can the network learn multiple compositional rules?
    """
    # Generate patterns that follow rules
    pattern = jnp.array([
        0, 1, 2, 3,    # Rule 1
        4, 5, 6, 7,    # Rule 2
        8, 9, 10, 11,  # Rule 3
        0, 1, 2, 3,    # Rule 1 again
        8, 9, 10, 11,  # Rule 3 (vary order)
        4, 5, 6, 7,    # Rule 2
    ])
    
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    sequence = jnp.tile(pattern, n_repeats)[:n_steps]
    
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)
    
    return Task(
        name='compositional',
        inputs=inputs,
        targets=targets,
        difficulty='hard',
        description='Multiple compositional rules (3-symbol → 1-symbol)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def associative_recall_task(key: jnp.ndarray, n_symbols: int = 16,
                            n_pairs: int = 8, n_steps: int = 2000) -> Task:
    """
    Associative recall: Store key-value pairs, then retrieve.

    Phase 1 (storage): Present pairs [key, value, key, value, ...]
    Phase 2 (recall): Present [key, ?, key, ?, ...] and network must predict value

    Tests: Can the network build and use associative memory?
    This is a real cognitive task unlike simple pattern prediction.
    """
    assert n_pairs * 2 <= n_symbols, "Need at least 2*n_pairs symbols"

    # Create key-value pairs (using first n_pairs*2 symbols)
    keys_symbols = jnp.arange(0, n_pairs)
    values_symbols = jnp.arange(n_pairs, 2 * n_pairs)

    # Build sequence: alternate between storage and recall phases
    sequence = []
    n_phases = n_steps // (n_pairs * 4)  # Each phase is 4*n_pairs steps

    for phase in range(n_phases):
        # Storage phase: show all pairs
        for k, v in zip(keys_symbols, values_symbols):
            sequence.extend([k, v])

        # Recall phase: show keys, expect values
        # Use a separator token to signal recall mode
        separator = n_symbols - 1 if n_symbols > 2 * n_pairs else 0
        for k, v in zip(keys_symbols, values_symbols):
            sequence.extend([separator, k])

    sequence = jnp.array(sequence[:n_steps])

    # Targets: predict next symbol
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='associative_recall',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description=f'Associative memory: {n_pairs} key-value pairs',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def copy_and_reverse_task(key: jnp.ndarray, n_symbols: int = 10,
                          seq_length: int = 8, n_steps: int = 2000) -> Task:
    """
    Copy and Reverse: Multi-step algorithmic task.

    Pattern: [input_seq, COPY_TOKEN, input_seq, REVERSE_TOKEN, reversed_seq]

    Tests: Can the network perform algorithmic transformations requiring
    working memory and multi-step reasoning?
    """
    # Reserve last 2 symbols for COPY and REVERSE tokens
    vocab_size = n_symbols - 2
    COPY_TOKEN = n_symbols - 2
    REVERSE_TOKEN = n_symbols - 1

    sequence = []
    n_examples = n_steps // (seq_length * 3 + 2)

    for _ in range(n_examples):
        # Generate random sequence
        key, subkey = random.split(key)
        random_seq = random.randint(subkey, (seq_length,), 0, vocab_size)

        # Pattern: input, COPY, input, REVERSE, reversed_input
        sequence.extend(random_seq.tolist())
        sequence.append(COPY_TOKEN)
        sequence.extend(random_seq.tolist())
        sequence.append(REVERSE_TOKEN)
        sequence.extend(random_seq[::-1].tolist())

    sequence = jnp.array(sequence[:n_steps])

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='copy_and_reverse',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description=f'Algorithmic: copy then reverse sequences of length {seq_length}',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def arithmetic_sequence_task(key: jnp.ndarray, n_symbols: int = 12,
                             n_steps: int = 2000) -> Task:
    """
    Arithmetic sequences: Learn to count and perform simple arithmetic.

    Patterns include:
    - Counting: 0,1,2,3,...,9,0,1,2,...
    - Addition: a,b,PLUS,sum (mod n_symbols)
    - Skip counting: 0,2,4,6,8,...

    Tests: Can network learn arithmetic-like transformations?
    """
    PLUS_TOKEN = n_symbols - 1
    vocab = n_symbols - 1  # Reserve one for PLUS

    sequence = []
    pos = 0

    while pos < n_steps:
        key, choice_key = random.split(key)
        task_type = random.randint(choice_key, (), 0, 3)

        if task_type == 0:  # Counting
            count_seq = jnp.arange(0, min(vocab, 10))
            sequence.extend(count_seq.tolist())
            pos += len(count_seq)

        elif task_type == 1:  # Addition
            key, a_key, b_key = random.split(key, 3)
            a = int(random.randint(a_key, (), 0, vocab // 2))
            b = int(random.randint(b_key, (), 0, vocab // 2))
            result = (a + b) % vocab
            sequence.extend([a, b, PLUS_TOKEN, result])
            pos += 4

        else:  # Skip counting by 2
            skip_seq = jnp.arange(0, min(vocab, 10), 2)
            sequence.extend(skip_seq.tolist())
            pos += len(skip_seq)

    sequence = jnp.array(sequence[:n_steps])

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='arithmetic_sequences',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description='Counting, addition, and skip-counting',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def context_switching_task(key: jnp.ndarray, n_symbols: int = 14,
                          n_steps: int = 2000) -> Task:
    """
    Context-dependent task switching.

    Two contexts (signaled by special tokens):
    - Context A: repeat input (identity)
    - Context B: output next symbol in alphabet (increment mod vocab)

    Tests: Can network learn context-dependent computation?
    This requires gating/routing based on context.
    """
    CONTEXT_A = n_symbols - 2
    CONTEXT_B = n_symbols - 1
    vocab = n_symbols - 2

    sequence = []
    pos = 0

    while pos < n_steps - 20:
        key, ctx_key = random.split(key)
        context = CONTEXT_A if random.uniform(ctx_key) < 0.5 else CONTEXT_B

        # Context lasts for 10-20 steps
        key, len_key = random.split(key)
        context_length = int(random.randint(len_key, (), 10, 20))

        # Context token
        sequence.append(context)
        pos += 1

        # Generate sequence for this context
        key, seq_key = random.split(key)
        random_inputs = random.randint(seq_key, (context_length,), 0, vocab)

        for inp in random_inputs:
            if context == CONTEXT_A:
                # Identity: output = input
                sequence.append(int(inp))
            else:  # CONTEXT_B
                # Increment: output = (input + 1) mod vocab
                sequence.append(int((inp + 1) % vocab))
            pos += 1

    sequence = jnp.array(sequence[:n_steps])

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='context_switching',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description='Context-dependent rules (identity vs increment)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def text_prediction_task(key: jnp.ndarray, n_symbols: int = 27,
                        n_steps: int = 3000) -> Task:
    """
    Character-level language modeling on structured text.

    Instead of random patterns, use simple structured text that has
    real linguistic properties: word boundaries, repetition, structure.

    Uses 26 letters + space.
    Tests: Can network learn linguistic patterns?
    """
    # Create a simple corpus with structure
    # 26 letters + space
    assert n_symbols >= 27, "Need at least 27 symbols for text (a-z + space)"

    # Simple structured text corpus
    words = [
        "the", "cat", "sat", "on", "mat",
        "dog", "ran", "fast", "bird", "flew",
        "fish", "swam", "deep", "tree", "tall",
        "sun", "hot", "moon", "cold", "star"
    ]

    # Build text by randomly combining words
    text_chars = []
    while len(text_chars) < n_steps:
        key, word_key = random.split(key)
        word = words[int(random.randint(word_key, (), 0, len(words)))]
        text_chars.extend([ord(c) - ord('a') for c in word])
        text_chars.append(26)  # space

    sequence = jnp.array(text_chars[:n_steps])

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='text_prediction',
        inputs=inputs,
        targets=targets,
        difficulty='extreme',
        description='Character-level language modeling (20 words, a-z + space)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def create_harder_tasks(key: jnp.ndarray):
    """Create all harder tasks."""
    keys = random.split(key, 6)

    return [
        large_vocab_sequence(keys[0], n_symbols=20, pattern_length=8),
        large_vocab_sequence(keys[1], n_symbols=32, pattern_length=12),
        long_sequence_task(keys[2], n_steps=3000),
        high_noise_task(keys[3], noise_prob=0.25),
        very_long_range_task(keys[4], gap=15),
        nested_hierarchy_task(keys[5]),
    ]


def extreme_long_dependency_task(key: jnp.ndarray, n_symbols: int = 16,
                                 gap: int = 100, n_steps: int = 3000) -> Task:
    """
    BRUTAL: Predict symbol from 100 steps ago.

    Much harder than gap-20 because internal state must be maintained
    across 100 intervening random symbols with no pattern.

    Tests: Long-term memory without any repeating patterns to help.
    """
    key, seq_key = random.split(key)
    sequence = random.randint(seq_key, (n_steps,), 0, n_symbols)

    # Target is what appeared 100 steps ago
    targets_idx = jnp.roll(sequence, gap)

    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(targets_idx, n_symbols)

    return Task(
        name=f'extreme_dependency_gap{gap}',
        inputs=inputs,
        targets=targets,
        difficulty='brutal',
        description=f'Predict symbol from {gap} steps ago (pure memory)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def multi_task_interference_task(key: jnp.ndarray, n_symbols: int = 20,
                                 n_steps: int = 3000) -> Task:
    """
    BRUTAL: Three interleaved tasks with task tokens.

    Task A (token 0): Count mod 5 (0,1,2,3,4,0,1,...)
    Task B (token 1): Fibonacci mod 8 (0,1,1,2,3,5,0,5,...)
    Task C (token 2): Repeat pattern [5,7,9,11]

    Tasks randomly switch every 10-30 steps.
    Tests: Can network maintain separate task contexts without interference?
    """
    vocab = n_symbols - 3  # Reserve 3 for task tokens
    TASK_A, TASK_B, TASK_C = vocab, vocab+1, vocab+2

    sequence = []
    pos = 0

    # Task states
    count_state = 0
    fib_a, fib_b = 0, 1
    pattern_pos = 0
    pattern = jnp.array([5, 7, 9, 11])

    while pos < n_steps:
        key, task_key, len_key = random.split(key, 3)
        current_task = int(random.randint(task_key, (), 0, 3))
        task_length = int(random.randint(len_key, (), 10, 30))

        # Emit task token
        if current_task == 0:
            sequence.append(TASK_A)
        elif current_task == 1:
            sequence.append(TASK_B)
        else:
            sequence.append(TASK_C)
        pos += 1

        # Execute task
        for _ in range(min(task_length, n_steps - pos)):
            if current_task == 0:  # Count
                sequence.append(count_state % 5)
                count_state += 1
            elif current_task == 1:  # Fibonacci
                sequence.append(fib_a % 8)
                fib_a, fib_b = fib_b, (fib_a + fib_b)
            else:  # Pattern
                sequence.append(int(pattern[pattern_pos % len(pattern)]))
                pattern_pos += 1
            pos += 1

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='multi_task_interference',
        inputs=inputs,
        targets=targets,
        difficulty='brutal',
        description='3 interleaved tasks: counting, fibonacci, pattern',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def compositional_generalization_task(key: jnp.ndarray, n_symbols: int = 16,
                                      n_steps: int = 2000) -> Task:
    """
    BRUTAL: Compositional generalization - novel combinations.

    Primitives learned:
    - DOUBLE: a -> 2a (mod vocab)
    - NEXT: a -> a+1 (mod vocab)
    - PREV: a -> a-1 (mod vocab)

    Then combine: DOUBLE(NEXT(x)), NEXT(PREV(x)), etc.

    Tests: Can network compose learned functions?
    """
    vocab = n_symbols - 4  # Reserve for operation tokens
    DOUBLE, NEXT, PREV, COMPOSE = vocab, vocab+1, vocab+2, vocab+3

    sequence = []
    pos = 0

    while pos < n_steps - 10:
        key, choice_key, val_key = random.split(key, 3)
        op_type = int(random.randint(choice_key, (), 0, 6))
        x = int(random.randint(val_key, (), 0, vocab))

        if op_type == 0:  # Simple DOUBLE
            sequence.extend([x, DOUBLE, (2*x) % vocab])
        elif op_type == 1:  # Simple NEXT
            sequence.extend([x, NEXT, (x+1) % vocab])
        elif op_type == 2:  # Simple PREV
            sequence.extend([x, PREV, (x-1) % vocab])
        elif op_type == 3:  # DOUBLE(NEXT(x))
            sequence.extend([x, NEXT, COMPOSE, DOUBLE, (2*((x+1) % vocab)) % vocab])
        elif op_type == 4:  # NEXT(PREV(x))
            sequence.extend([x, PREV, COMPOSE, NEXT, x])  # Should return x
        else:  # PREV(DOUBLE(x))
            sequence.extend([x, DOUBLE, COMPOSE, PREV, (2*x - 1) % vocab])

        pos += len([x, DOUBLE, (2*x) % vocab])  # Approx length

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='compositional_generalization',
        inputs=inputs,
        targets=targets,
        difficulty='brutal',
        description='Compose functions: DOUBLE, NEXT, PREV and compositions',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def stack_memory_task(key: jnp.ndarray, n_symbols: int = 14,
                      n_steps: int = 2000) -> Task:
    """
    BRUTAL: Stack-based computation (push/pop).

    Operations:
    - PUSH(x): Push x onto stack
    - POP: Pop and emit top of stack
    - DUP: Duplicate top of stack

    Tests: True working memory with LIFO structure.
    """
    vocab = n_symbols - 3
    PUSH, POP, DUP = vocab, vocab+1, vocab+2

    sequence = []
    stack = []
    pos = 0

    while pos < n_steps - 5:
        key, op_key = random.split(key)

        if len(stack) == 0:
            # Must push
            key, val_key = random.split(key)
            val = int(random.randint(val_key, (), 0, vocab))
            sequence.extend([PUSH, val])
            stack.append(val)
            pos += 2
        else:
            op = int(random.randint(op_key, (), 0, 3))

            if op == 0 and len(stack) < 5:  # PUSH
                key, val_key = random.split(key)
                val = int(random.randint(val_key, (), 0, vocab))
                sequence.extend([PUSH, val])
                stack.append(val)
                pos += 2
            elif op == 1 and len(stack) > 0:  # POP
                val = stack.pop()
                sequence.extend([POP, val])
                pos += 2
            elif op == 2 and len(stack) > 0:  # DUP
                val = stack[-1]
                sequence.extend([DUP, val])
                stack.append(val)
                pos += 2

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='stack_memory',
        inputs=inputs,
        targets=targets,
        difficulty='brutal',
        description='Stack operations: PUSH, POP, DUP',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def delayed_xor_task(key: jnp.ndarray, n_symbols: int = 12,
                     delay: int = 50, n_steps: int = 2000) -> Task:
    """
    BRUTAL: XOR of symbols with 50-step delay.

    Pattern: [a, (50 random symbols), b, (result should be a XOR b)]

    Tests: Maintaining precise information over long delays,
    then performing computation on retrieved memory.
    """
    vocab = n_symbols - 1  # Reserve 1 for XOR token
    XOR = vocab

    sequence = []
    pos = 0

    while pos < n_steps - delay - 3:
        key, a_key, b_key, noise_key = random.split(key, 4)
        a = int(random.randint(a_key, (), 0, vocab))
        b = int(random.randint(b_key, (), 0, vocab))
        result = a ^ b  # XOR

        # Pattern: a, [noise], b, XOR, result
        sequence.append(a)

        # Add delay with random noise
        noise = random.randint(noise_key, (delay,), 0, vocab)
        sequence.extend(noise.tolist())

        sequence.extend([b, XOR, result % vocab])
        pos += delay + 4

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name=f'delayed_xor_gap{delay}',
        inputs=inputs,
        targets=targets,
        difficulty='brutal',
        description=f'XOR two values separated by {delay} random steps',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def create_realworld_tasks(key: jnp.ndarray):
    """Create real-world cognitive and algorithmic tasks.

    These are much harder than synthetic pattern tasks because they require:
    - Associative memory
    - Algorithmic reasoning
    - Context-dependent computation
    - Arithmetic/symbolic manipulation
    - Language-like structure
    """
    keys = random.split(key, 5)

    return [
        associative_recall_task(keys[0], n_symbols=20, n_pairs=8),
        copy_and_reverse_task(keys[1], n_symbols=12, seq_length=6),
        arithmetic_sequence_task(keys[2], n_symbols=12),
        context_switching_task(keys[3], n_symbols=14),
        text_prediction_task(keys[4], n_symbols=27, n_steps=3000),
    ]


def nested_parentheses_task(key: jnp.ndarray, n_symbols: int = 10,
                           max_depth: int = 5, n_steps: int = 2000) -> Task:
    """
    IMPOSSIBLE: Learn context-free grammar - balanced parentheses.

    Given: ( ( ) ( ( ) ) )
    Output: depth counter 1 2 1 2 3 2 1 0

    Requires true recursion/stack - provably beyond regular patterns.
    This is a CFG, not learnable by finite automata.
    """
    OPEN = 0
    CLOSE = 1
    vocab_start = 2

    sequence = []
    pos = 0

    def generate_balanced(depth, max_d, key):
        """Generate balanced parentheses recursively."""
        if depth >= max_d:
            return []

        key, n_key = random.split(key)
        n_pairs = int(random.randint(n_key, (), 1, 4))

        result = []
        for _ in range(n_pairs):
            result.append(OPEN)
            key, sub_key = random.split(key)
            # Recursively nest with some probability
            if random.uniform(sub_key) < 0.5 and depth < max_d - 1:
                key, inner_key = random.split(key)
                result.extend(generate_balanced(depth + 1, max_d, inner_key))
            result.append(CLOSE)

        return result

    while pos < n_steps - 20:
        key, gen_key = random.split(key)
        parens = generate_balanced(0, max_depth, gen_key)

        # Compute depth at each position
        depth = 0
        for p in parens:
            sequence.append(p)
            if p == OPEN:
                depth += 1
                sequence.append(vocab_start + min(depth, n_symbols - vocab_start - 1))
            else:
                depth -= 1
                sequence.append(vocab_start + min(depth, n_symbols - vocab_start - 1))
            pos += 2

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='nested_parentheses',
        inputs=inputs,
        targets=targets,
        difficulty='impossible',
        description=f'Context-free grammar: track nesting depth (max {max_depth})',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def sparse_reward_task(key: jnp.ndarray, n_symbols: int = 12,
                      reward_interval: int = 200, n_steps: int = 3000) -> Task:
    """
    IMPOSSIBLE: Learn from extremely sparse feedback.

    Pattern: Accumulate XOR of last 10 symbols, emit result every 200 steps.
    No feedback for 199 steps, then one target.

    Tests: Credit assignment over very long horizons.
    """
    vocab = n_symbols

    sequence = []
    pos = 0
    accumulator = 0
    count = 0

    while pos < n_steps:
        key, sym_key = random.split(key)
        sym = int(random.randint(sym_key, (), 0, vocab))
        sequence.append(sym)

        # Accumulate XOR
        accumulator ^= sym
        count += 1

        if count >= reward_interval:
            # Emit accumulated result
            sequence.append(accumulator % vocab)
            pos += 2
            accumulator = 0
            count = 0
        else:
            # Emit dummy (will be ignored in evaluation)
            sequence.append(0)
            pos += 2

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name=f'sparse_reward_interval{reward_interval}',
        inputs=inputs,
        targets=targets,
        difficulty='impossible',
        description=f'Sparse feedback: XOR accumulator, signal every {reward_interval} steps',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def transitive_inference_task(key: jnp.ndarray, n_symbols: int = 20,
                              n_steps: int = 2000) -> Task:
    """
    IMPOSSIBLE: Transitive reasoning A>B, B>C => A>C

    Phase 1: Learn relations: A>B, B>C, C>D, D>E (shown as pairs)
    Phase 2: Query: A?C -> predict "greater"
                   C?A -> predict "less"

    Tests: Genuine logical inference, not pattern matching.
    """
    n_entities = 8
    GREATER = n_entities
    LESS = n_entities + 1
    QUERY = n_entities + 2

    # Create a total ordering: 0 > 1 > 2 > ... > 7
    sequence = []
    pos = 0

    while pos < n_steps - 100:
        # Training phase: show adjacent pairs
        for i in range(n_entities - 1):
            sequence.extend([i, GREATER, i+1])  # i > i+1
            pos += 3

        # Test phase: query non-adjacent pairs
        key, n_key = random.split(key)
        n_queries = int(random.randint(n_key, (), 3, 8))

        for _ in range(n_queries):
            key, a_key, b_key = random.split(key, 3)
            a = int(random.randint(a_key, (), 0, n_entities))
            b = int(random.randint(b_key, (), 0, n_entities))

            if a == b:
                continue

            # Query: a ? b
            sequence.extend([a, QUERY, b])

            # Answer: GREATER if a < b (lower number is greater), LESS otherwise
            if a < b:
                sequence.append(GREATER)
            else:
                sequence.append(LESS)

            pos += 4

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='transitive_inference',
        inputs=inputs,
        targets=targets,
        difficulty='impossible',
        description='Logical reasoning: learn A>B, B>C, infer A>C',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def variable_length_reverse_task(key: jnp.ndarray, n_symbols: int = 12,
                                min_len: int = 3, max_len: int = 15,
                                n_steps: int = 2000) -> Task:
    """
    IMPOSSIBLE: Reverse sequences of VARIABLE length.

    Pattern: [LEN_TOKEN(n), seq1, seq2, ..., seqn, REVERSE, seqn, ..., seq2, seq1]

    Length varies randomly from 3-15. Network must:
    1. Parse the length token
    2. Remember that many symbols
    3. Emit them in reverse

    Tests: True variable-binding and dynamic computation.
    """
    vocab = n_symbols - 2
    REVERSE = vocab
    # Use position encoding for length (1-13 maps to actual length)

    sequence = []
    pos = 0

    while pos < n_steps - max_len*2 - 5:
        key, len_key, seq_key = random.split(key, 3)
        length = int(random.randint(len_key, (), min_len, max_len + 1))

        # Emit length token (encoded as value)
        sequence.append(length % vocab)

        # Generate random sequence
        seq = random.randint(seq_key, (length,), 0, vocab)
        sequence.extend(seq.tolist())

        # REVERSE token
        sequence.append(REVERSE)

        # Emit reversed sequence
        sequence.extend(seq[::-1].tolist())

        pos += 2 + 2*length

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='variable_length_reverse',
        inputs=inputs,
        targets=targets,
        difficulty='impossible',
        description=f'Reverse sequences of varying length ({min_len}-{max_len})',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def modular_arithmetic_task(key: jnp.ndarray, n_symbols: int = 16,
                            n_steps: int = 2000) -> Task:
    """
    IMPOSSIBLE: Multi-digit addition with carries.

    Pattern: [a1, a0, PLUS, b1, b0, EQUALS, (a1+b1+carry), (a0+b0)%10]

    Requires:
    - Maintaining carry state
    - Right-to-left processing
    - Multi-step arithmetic

    Tests: Algorithmic computation, not pattern matching.
    """
    vocab = 10  # Digits 0-9
    PLUS = 10
    EQUALS = 11

    sequence = []
    pos = 0

    while pos < n_steps - 10:
        key, a_key, b_key = random.split(key, 3)
        a1 = int(random.randint(a_key, (), 0, 10))
        a0 = int(random.randint(a_key, (), 0, 10))
        b1 = int(random.randint(b_key, (), 0, 10))
        b0 = int(random.randint(b_key, (), 0, 10))

        # Two-digit addition
        sum_lower = a0 + b0
        carry = sum_lower // 10
        r0 = sum_lower % 10

        sum_upper = a1 + b1 + carry
        r1 = sum_upper % 10  # Ignore overflow

        # Pattern: a1 a0 PLUS b1 b0 EQUALS r1 r0
        sequence.extend([a1, a0, PLUS, b1, b0, EQUALS, r1, r0])
        pos += 8

    sequence = jnp.array(sequence[:n_steps])
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='modular_arithmetic',
        inputs=inputs,
        targets=targets,
        difficulty='impossible',
        description='Two-digit addition with carries (requires algorithmic reasoning)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def create_brutal_tasks(key: jnp.ndarray):
    """Create BRUTAL tasks that will challenge even advanced architectures.

    These require:
    - Extreme long-term dependencies (50-100 steps)
    - Multi-task learning with interference
    - Compositional generalization
    - True working memory (stack operations)
    - Delayed computation on retrieved memories
    """
    keys = random.split(key, 5)

    return [
        extreme_long_dependency_task(keys[0], n_symbols=16, gap=100),
        multi_task_interference_task(keys[1], n_symbols=20),
        compositional_generalization_task(keys[2], n_symbols=16),
        stack_memory_task(keys[3], n_symbols=14),
        delayed_xor_task(keys[4], n_symbols=12, delay=50),
    ]


def length_extrapolation_task(key: jnp.ndarray, n_symbols: int = 12,
                              train_max: int = 6, test_min: int = 10,
                              test_max: int = 20, train_steps: int = 1500,
                              test_steps: int = 500) -> Task:
    """
    SYSTEMATIC GENERALIZATION: Train on short sequences, test on long.

    Training: Reverse sequences of length 3-6 ONLY
    Testing: Reverse sequences of length 10-20 ONLY

    Network must learn the ALGORITHM, not memorize patterns.
    Tests true systematic generalization to out-of-distribution lengths.
    """
    vocab = n_symbols - 1
    REVERSE = vocab

    # Generate TRAINING data: ONLY short sequences
    train_sequence = []
    pos = 0
    key, train_key = random.split(key)

    while pos < train_steps:
        key, len_key, seq_key = random.split(key, 3)
        length = int(random.randint(len_key, (), 3, train_max + 1))

        seq = random.randint(seq_key, (length,), 0, vocab)
        train_sequence.extend(seq.tolist())
        train_sequence.append(REVERSE)
        train_sequence.extend(seq[::-1].tolist())

        pos += 1 + 2*length

    train_sequence = jnp.array(train_sequence[:train_steps])
    train_inputs = jax.nn.one_hot(train_sequence, n_symbols)
    train_targets = jax.nn.one_hot(jnp.roll(train_sequence, -1), n_symbols)

    # Generate TEST data: ONLY long sequences (OOD)
    test_sequence = []
    pos = 0
    key, test_key = random.split(key)

    while pos < test_steps:
        key, len_key, seq_key = random.split(key, 3)
        length = int(random.randint(len_key, (), test_min, test_max + 1))

        seq = random.randint(seq_key, (length,), 0, vocab)
        test_sequence.extend(seq.tolist())
        test_sequence.append(REVERSE)
        test_sequence.extend(seq[::-1].tolist())

        pos += 1 + 2*length

    test_sequence = jnp.array(test_sequence[:test_steps])
    test_inputs = jax.nn.one_hot(test_sequence, n_symbols)
    test_targets = jax.nn.one_hot(jnp.roll(test_sequence, -1), n_symbols)

    return Task(
        name='length_extrapolation',
        inputs=train_inputs,
        targets=train_targets,
        test_inputs=test_inputs,
        test_targets=test_targets,
        difficulty='systematic_gen',
        description=f'Train len 3-{train_max}, test len {test_min}-{test_max} (OOD extrapolation)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def algebraic_manipulation_task(key: jnp.ndarray, n_symbols: int = 16,
                                train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    ALGEBRAIC REASONING: Learn symbolic algebra rules on SMALL values, test on LARGE.

    TRAIN: Use values 1-5 to learn rules
    TEST: Use values 6-9 (OOD) to test if rules generalize

    Rules:
    - x + 0 = x (identity)
    - x + y = y + x (commutativity)
    - (x + y) + z = x + (y + z) (associativity)
    - x * 0 = 0 (absorption)
    - x * 1 = x (identity)

    Tests: Can network learn abstract symbolic rules that apply to unseen values?
    """
    vocab = 10  # Variables/constants 0-9
    PLUS, MULT, EQUALS, LPAREN, RPAREN = vocab, vocab+1, vocab+2, vocab+3, vocab+4

    # TRAINING DATA: Small values (1-5)
    train_sequence = []
    pos = 0
    key, train_key = random.split(key)

    while pos < train_steps:
        key, rule_key, a_key, b_key, c_key = random.split(key, 5)
        rule = int(random.randint(rule_key, (), 0, 5))
        a = int(random.randint(a_key, (), 1, 6))  # 1-5
        b = int(random.randint(b_key, (), 1, 6))  # 1-5
        c = int(random.randint(c_key, (), 1, 6))  # 1-5

        if rule == 0:  # x + 0 = x
            train_sequence.extend([a, PLUS, 0, EQUALS, a])
        elif rule == 1:  # x + y = y + x
            train_sequence.extend([a, PLUS, b, EQUALS, b, PLUS, a])
        elif rule == 2:  # (x + y) + z = x + (y + z)
            train_sequence.extend([LPAREN, a, PLUS, b, RPAREN, PLUS, c, EQUALS,
                           a, PLUS, LPAREN, b, PLUS, c, RPAREN])
        elif rule == 3:  # x * 0 = 0
            train_sequence.extend([a, MULT, 0, EQUALS, 0])
        else:  # x * 1 = x
            train_sequence.extend([a, MULT, 1, EQUALS, a])

        pos += 15

    train_sequence = jnp.array(train_sequence[:train_steps])
    train_inputs = jax.nn.one_hot(train_sequence, n_symbols)
    train_targets = jax.nn.one_hot(jnp.roll(train_sequence, -1), n_symbols)

    # TEST DATA: Large values (6-9) - OOD
    test_sequence = []
    pos = 0
    key, test_key = random.split(key)

    while pos < test_steps:
        key, rule_key, a_key, b_key, c_key = random.split(key, 5)
        rule = int(random.randint(rule_key, (), 0, 5))
        a = int(random.randint(a_key, (), 6, 10))  # 6-9 (OOD!)
        b = int(random.randint(b_key, (), 6, 10))  # 6-9 (OOD!)
        c = int(random.randint(c_key, (), 6, 10))  # 6-9 (OOD!)

        if rule == 0:  # x + 0 = x
            test_sequence.extend([a, PLUS, 0, EQUALS, a])
        elif rule == 1:  # x + y = y + x
            test_sequence.extend([a, PLUS, b, EQUALS, b, PLUS, a])
        elif rule == 2:  # (x + y) + z = x + (y + z)
            test_sequence.extend([LPAREN, a, PLUS, b, RPAREN, PLUS, c, EQUALS,
                           a, PLUS, LPAREN, b, PLUS, c, RPAREN])
        elif rule == 3:  # x * 0 = 0
            test_sequence.extend([a, MULT, 0, EQUALS, 0])
        else:  # x * 1 = x
            test_sequence.extend([a, MULT, 1, EQUALS, a])

        pos += 15

    test_sequence = jnp.array(test_sequence[:test_steps])
    test_inputs = jax.nn.one_hot(test_sequence, n_symbols)
    test_targets = jax.nn.one_hot(jnp.roll(test_sequence, -1), n_symbols)

    return Task(
        name='algebraic_manipulation',
        inputs=train_inputs,
        targets=train_targets,
        test_inputs=test_inputs,
        test_targets=test_targets,
        difficulty='systematic_gen',
        description='Symbolic algebra: train on values 1-5, test on 6-9 (OOD)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def recursive_fibonacci_task(key: jnp.ndarray, n_symbols: int = 20,
                             train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    RECURSIVE COMPUTATION: Fibonacci with QUERY tokens.

    TRAIN: fib(0) through fib(7) ONLY
    TEST: fib(8) through fib(14) ONLY (OOD)

    Pattern: [QUERY, n, ANSWER, fib(n)]

    Network must learn recursive pattern fib(n) = fib(n-1) + fib(n-2)
    and extrapolate to larger n values never seen during training.

    Tests: True recursive reasoning and numerical extrapolation.
    """
    vocab = 15  # Numbers 0-14
    QUERY = vocab
    ANSWER = vocab + 1

    # Fibonacci up to index 14
    fib = [0, 1]
    for i in range(2, 15):
        fib.append(fib[-1] + fib[-2])

    # TRAINING DATA: Small n (0-7)
    train_sequence = []
    pos = 0
    key, train_key = random.split(key)

    while pos < train_steps:
        key, n_key = random.split(key)
        n = int(random.randint(n_key, (), 0, 8))  # 0-7 only

        train_sequence.extend([QUERY, n, ANSWER, fib[n] % vocab])
        pos += 4

    train_sequence = jnp.array(train_sequence[:train_steps])
    train_inputs = jax.nn.one_hot(train_sequence, n_symbols)
    train_targets = jax.nn.one_hot(jnp.roll(train_sequence, -1), n_symbols)

    # TEST DATA: Large n (8-14) - OOD
    test_sequence = []
    pos = 0
    key, test_key = random.split(key)

    while pos < test_steps:
        key, n_key = random.split(key)
        n = int(random.randint(n_key, (), 8, 15))  # 8-14 only (OOD!)

        test_sequence.extend([QUERY, n, ANSWER, fib[n] % vocab])
        pos += 4

    test_sequence = jnp.array(test_sequence[:test_steps])
    test_inputs = jax.nn.one_hot(test_sequence, n_symbols)
    test_targets = jax.nn.one_hot(jnp.roll(test_sequence, -1), n_symbols)

    return Task(
        name='recursive_fibonacci',
        inputs=train_inputs,
        targets=train_targets,
        test_inputs=test_inputs,
        test_targets=test_targets,
        difficulty='systematic_gen',
        description='Fibonacci: train on n=0-7, test on n=8-14 (OOD extrapolation)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def hierarchical_sorting_task(key: jnp.ndarray, n_symbols: int = 16,
                              train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    COMPOSITIONAL STRUCTURE: Sort within groups, then sort groups.

    TRAIN: 2 groups, 2-3 elements each
    TEST: 3-4 groups, 3-5 elements each (OOD complexity)

    Input: [[3,1,2], [6,5]]
    Output: [[1,2,3], [5,6]]  (sort within)
    Then: [[1,2,3], [5,6]]  (sort groups by first element)

    Tests: Hierarchical composition that scales to more complex structures.
    """
    vocab = n_symbols - 4
    GROUP_START = vocab
    GROUP_END = vocab + 1
    SORT_WITHIN = vocab + 2
    SORT_GROUPS = vocab + 3

    # TRAINING DATA: Simple cases (2 groups, 2-3 elements)
    train_sequence = []
    pos = 0
    key, train_key = random.split(key)

    while pos < train_steps:
        key, _ = random.split(key)
        n_groups = 2  # Always 2 groups for training

        groups = []
        for _ in range(n_groups):
            key, size_key, elems_key = random.split(key, 3)
            size = int(random.randint(size_key, (), 2, 4))  # 2-3 elements
            elems = random.randint(elems_key, (size,), 0, vocab)
            groups.append(elems.tolist())

        # Emit unsorted groups
        for g in groups:
            train_sequence.append(GROUP_START)
            train_sequence.extend(g)
            train_sequence.append(GROUP_END)

        train_sequence.append(SORT_WITHIN)

        # Emit sorted groups
        for g in groups:
            sorted_g = sorted(g)
            train_sequence.append(GROUP_START)
            train_sequence.extend(sorted_g)
            train_sequence.append(GROUP_END)

        train_sequence.append(SORT_GROUPS)

        # Emit groups sorted by first element
        sorted_groups = sorted(groups, key=lambda g: sorted(g)[0])
        for g in sorted_groups:
            sorted_g = sorted(g)
            train_sequence.append(GROUP_START)
            train_sequence.extend(sorted_g)
            train_sequence.append(GROUP_END)

        pos = len(train_sequence)

    train_sequence = jnp.array(train_sequence[:train_steps])
    train_inputs = jax.nn.one_hot(train_sequence, n_symbols)
    train_targets = jax.nn.one_hot(jnp.roll(train_sequence, -1), n_symbols)

    # TEST DATA: Complex cases (3-4 groups, 3-5 elements) - OOD
    test_sequence = []
    pos = 0
    key, test_key = random.split(key)

    while pos < test_steps:
        key, n_groups_key = random.split(key)
        n_groups = int(random.randint(n_groups_key, (), 3, 5))  # 3-4 groups

        groups = []
        for _ in range(n_groups):
            key, size_key, elems_key = random.split(key, 3)
            size = int(random.randint(size_key, (), 3, 6))  # 3-5 elements
            elems = random.randint(elems_key, (size,), 0, vocab)
            groups.append(elems.tolist())

        # Emit unsorted groups
        for g in groups:
            test_sequence.append(GROUP_START)
            test_sequence.extend(g)
            test_sequence.append(GROUP_END)

        test_sequence.append(SORT_WITHIN)

        # Emit sorted groups
        for g in groups:
            sorted_g = sorted(g)
            test_sequence.append(GROUP_START)
            test_sequence.extend(sorted_g)
            test_sequence.append(GROUP_END)

        test_sequence.append(SORT_GROUPS)

        # Emit groups sorted by first element
        sorted_groups = sorted(groups, key=lambda g: sorted(g)[0])
        for g in sorted_groups:
            sorted_g = sorted(g)
            test_sequence.append(GROUP_START)
            test_sequence.extend(sorted_g)
            test_sequence.append(GROUP_END)

        pos = len(test_sequence)

    test_sequence = jnp.array(test_sequence[:test_steps])
    test_inputs = jax.nn.one_hot(test_sequence, n_symbols)
    test_targets = jax.nn.one_hot(jnp.roll(test_sequence, -1), n_symbols)

    return Task(
        name='hierarchical_sorting',
        inputs=train_inputs,
        targets=train_targets,
        test_inputs=test_inputs,
        test_targets=test_targets,
        difficulty='systematic_gen',
        description='Hierarchical sort: train 2 groups, test 3-4 groups (OOD scale)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def noisy_parity_chain_task(key: jnp.ndarray, n_symbols: int = 12,
                            train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    NOISE + STRUCTURE: Compute XOR parity with increasing length and noise.

    TRAIN: 10-bit chains with 20% noise
    TEST: 20-bit chains with 40% noise (OOD length AND noise!)

    Pattern: [x1, x2, ..., xN, PARITY, (x1^x2^...^xN)]

    Network must learn to:
    1. Identify signal vs noise (only 0/1 are signal, 2-10 are noise)
    2. Compute XOR over variable-length sequences
    3. Generalize to longer, noisier examples

    Tests: Robust structured computation that scales to harder conditions.
    """
    vocab = n_symbols - 1
    PARITY = vocab

    # TRAINING DATA: Short chains (10 bits), low noise (20%)
    train_sequence = []
    pos = 0
    key, train_key = random.split(key)
    train_chain_length = 10
    train_noise_prob = 0.2

    while pos < train_steps:
        key, clean_key, noise_key, mask_key = random.split(key, 4)

        # Generate clean values (binary)
        clean = random.randint(clean_key, (train_chain_length,), 0, 2)

        # Add noise
        noise_mask = random.uniform(mask_key, (train_chain_length,)) < train_noise_prob
        noisy_vals = random.randint(noise_key, (train_chain_length,), 0, vocab)
        observed = jnp.where(noise_mask, noisy_vals, clean)

        # Compute true parity (on clean values)
        parity = jnp.sum(clean) % 2

        train_sequence.extend(observed.tolist())
        train_sequence.extend([PARITY, int(parity)])

        pos += train_chain_length + 2

    train_sequence = jnp.array(train_sequence[:train_steps])
    train_inputs = jax.nn.one_hot(train_sequence, n_symbols)
    train_targets = jax.nn.one_hot(jnp.roll(train_sequence, -1), n_symbols)

    # TEST DATA: Long chains (20 bits), high noise (40%) - OOD!
    test_sequence = []
    pos = 0
    key, test_key = random.split(key)
    test_chain_length = 20
    test_noise_prob = 0.4

    while pos < test_steps:
        key, clean_key, noise_key, mask_key = random.split(key, 4)

        # Generate clean values (binary)
        clean = random.randint(clean_key, (test_chain_length,), 0, 2)

        # Add noise
        noise_mask = random.uniform(mask_key, (test_chain_length,)) < test_noise_prob
        noisy_vals = random.randint(noise_key, (test_chain_length,), 0, vocab)
        observed = jnp.where(noise_mask, noisy_vals, clean)

        # Compute true parity (on clean values)
        parity = jnp.sum(clean) % 2

        test_sequence.extend(observed.tolist())
        test_sequence.extend([PARITY, int(parity)])

        pos += test_chain_length + 2

    test_sequence = jnp.array(test_sequence[:test_steps])
    test_inputs = jax.nn.one_hot(test_sequence, n_symbols)
    test_targets = jax.nn.one_hot(jnp.roll(test_sequence, -1), n_symbols)

    return Task(
        name='noisy_parity_chain',
        inputs=train_inputs,
        targets=train_targets,
        test_inputs=test_inputs,
        test_targets=test_targets,
        difficulty='systematic_gen',
        description='XOR parity: train 10-bit/20% noise, test 20-bit/40% noise (OOD)',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def create_impossible_tasks(key: jnp.ndarray):
    """Create IMPOSSIBLE tasks requiring true reasoning.

    These go beyond pattern matching and require:
    - Context-free grammar (recursion/stack)
    - Sparse reward learning (credit assignment)
    - Logical inference (transitivity)
    - Variable-length generalization
    - Algorithmic computation (multi-digit arithmetic with carries)

    These should break even the most advanced networks.
    """
    keys = random.split(key, 5)

    return [
        nested_parentheses_task(keys[0], n_symbols=10, max_depth=5),
        sparse_reward_task(keys[1], n_symbols=12, reward_interval=200),
        transitive_inference_task(keys[2], n_symbols=20),
        variable_length_reverse_task(keys[3], n_symbols=12, min_len=3, max_len=15),
        modular_arithmetic_task(keys[4], n_symbols=16),
    ]


def create_systematic_generalization_tasks(key: jnp.ndarray):
    """Create tasks requiring SYSTEMATIC GENERALIZATION.

    These test whether networks learn algorithms vs memorize patterns:
    - Out-of-distribution length extrapolation
    - Algebraic manipulation with OOD values
    - Recursive Fibonacci with OOD n
    - Hierarchical sorting with OOD complexity
    - Noisy parity chain with OOD length and noise

    All tasks have proper train/test splits with test data OOD.
    """
    keys = random.split(key, 5)

    return [
        length_extrapolation_task(keys[0], n_symbols=12, train_max=6, test_min=10, test_max=20,
                                 train_steps=1500, test_steps=500),
        algebraic_manipulation_task(keys[1], n_symbols=16, train_steps=1500, test_steps=500),
        recursive_fibonacci_task(keys[2], n_symbols=20, train_steps=1500, test_steps=500),
        hierarchical_sorting_task(keys[3], n_symbols=16, train_steps=1500, test_steps=500),
        noisy_parity_chain_task(keys[4], n_symbols=12, train_steps=1500, test_steps=500),
    ]


# ============================================================================
# SANITY CHECK TASKS (Calibration)
# ============================================================================

def pure_random_task(key: jnp.ndarray, n_symbols: int = 8, 
                     train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    IMPOSSIBLE: Completely random targets with no learnable pattern.
    
    Every model should get ~1/n_symbols accuracy (random baseline = 12.5% for 8 symbols).
    This verifies that models aren't somehow "cheating" or overfitting to noise.
    
    Expected accuracy: ~1/n_symbols (12.5% for 8 symbols)
    """
    # Generate completely random inputs and targets with NO correlation
    key, train_in_key, train_out_key, test_in_key, test_out_key = random.split(key, 5)
    
    train_inputs_idx = random.randint(train_in_key, (train_steps,), 0, n_symbols)
    train_targets_idx = random.randint(train_out_key, (train_steps,), 0, n_symbols)
    
    test_inputs_idx = random.randint(test_in_key, (test_steps,), 0, n_symbols)
    test_targets_idx = random.randint(test_out_key, (test_steps,), 0, n_symbols)
    
    return Task(
        name='sanity_random_impossible',
        inputs=jax.nn.one_hot(train_inputs_idx, n_symbols),
        targets=jax.nn.one_hot(train_targets_idx, n_symbols),
        test_inputs=jax.nn.one_hot(test_inputs_idx, n_symbols),
        test_targets=jax.nn.one_hot(test_targets_idx, n_symbols),
        difficulty='sanity',
        description=f'Pure random (IMPOSSIBLE) - expected {100/n_symbols:.1f}% accuracy',
        optimal_error=1.0 - 1.0/n_symbols,
        n_symbols=n_symbols
    )


def trivial_identity_task(key: jnp.ndarray, n_symbols: int = 8,
                          train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    TRIVIAL: Predict the SAME symbol constantly (A, A, A, A...).
    
    Pattern: Repeated single symbol. Input t is A, Target t is A.
    This creates the simplest associative mapping A->A.
    
    Every model should get 100% accuracy on this.
    """
    key, train_key, test_key = random.split(key, 3)
    
    # Pick a random symbol for the entire sequence
    train_symbol = random.randint(train_key, (), 0, n_symbols)
    test_symbol = train_symbol # Sanity check should test learning, not zero-shot generalization
    
    train_seq = jnp.full((train_steps,), train_symbol)
    test_seq = jnp.full((test_steps,), test_symbol)
    
    # Target is same as input (next in sequence is same)
    train_targets = train_seq
    test_targets = test_seq
    
    return Task(
        name='sanity_identity_trivial',
        inputs=jax.nn.one_hot(train_seq, n_symbols),
        targets=jax.nn.one_hot(train_targets, n_symbols),
        test_inputs=jax.nn.one_hot(test_seq, n_symbols),
        test_targets=jax.nn.one_hot(test_targets, n_symbols),
        difficulty='sanity',
        description='Constant sequence AAAA (TRIVIAL) - expected 100% accuracy',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def simple_repeating_pattern_task(key: jnp.ndarray, n_symbols: int = 8,
                                  train_steps: int = 1500, test_steps: int = 500) -> Task:
    """
    EASY: Simple repeating pattern [0,1,2,3,4,5,6,7,0,1,2,3,...].
    
    Should be easily learned by any sequence model.
    Tests basic next-symbol prediction.
    
    Expected accuracy: ~100% after minimal training
    """
    # Simple counting pattern
    pattern = jnp.arange(n_symbols)
    
    # Generate train and test by repeating pattern
    n_train_repeats = (train_steps + n_symbols - 1) // n_symbols
    n_test_repeats = (test_steps + n_symbols - 1) // n_symbols
    
    train_seq = jnp.tile(pattern, n_train_repeats)[:train_steps]
    test_seq = jnp.tile(pattern, n_test_repeats)[:test_steps]
    
    # Target is next symbol in sequence
    train_targets_idx = jnp.roll(train_seq, -1)
    test_targets_idx = jnp.roll(test_seq, -1)
    
    return Task(
        name='sanity_simple_pattern',
        inputs=jax.nn.one_hot(train_seq, n_symbols),
        targets=jax.nn.one_hot(train_targets_idx, n_symbols),
        test_inputs=jax.nn.one_hot(test_seq, n_symbols),
        test_targets=jax.nn.one_hot(test_targets_idx, n_symbols),
        difficulty='sanity',
        description='Simple counting pattern (EASY) - expected ~100% accuracy',
        optimal_error=0.0,
        n_symbols=n_symbols
    )


def create_sanity_check_tasks(key: jnp.ndarray):
    """Create sanity-check calibration tasks.
    
    These help verify benchmark validity:
    - pure_random: Should be ~12.5% (random baseline) - tests that models can't "cheat"
    - trivial_identity: Should be 100% - tests basic data flow
    - simple_pattern: Should be ~100% - tests basic learning
    """
    keys = random.split(key, 3)
    
    return [
        trivial_identity_task(keys[1], n_symbols=8),
        pure_random_task(keys[0], n_symbols=8),
        simple_repeating_pattern_task(keys[2], n_symbols=8),
    ]


# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

def run_harder_tasks_experiment(seed: int = 42):
    """Run QSPN v2 on harder tasks."""
    import os
    import time
    import matplotlib.pyplot as plt
    
    from qspn_v2 import (
        Config, initialize_network, step, 
        get_output_predictions, get_network_stats
    )
    
    print("=" * 70)
    print("QSPN v2 HARDER TASKS EXPERIMENT")
    print("=" * 70)
    
    os.makedirs("results_v2/harder_tasks", exist_ok=True)
    
    key = random.PRNGKey(seed)
    
    # Create tasks
    key, task_key = random.split(key)
    tasks = create_harder_tasks(task_key)
    
    results = []
    
    for task in tasks:
        print(f"\n{'='*70}")
        print(f"Task: {task.name}")
        print(f"Description: {task.description}")
        print(f"Symbols: {task.n_symbols}, Steps: {len(task.inputs)}")
        print("=" * 70)
        
        # Create config matched to task
        config = Config(
            max_nodes=min(128, task.n_symbols * 4 + 32),  # Scale with vocab
            n_symbols=task.n_symbols,
            n_homeostatic=2,
            n_initial_core=min(16, task.n_symbols),
            settling_steps=15,
            settling_rate=0.25,
            damping=0.08,
            base_learning_rate=0.12,
            centrality_scale=0.8,
            weight_decay=0.9998,
            temporal_lr=0.08,
            error_threshold=0.06,
            persistence_decay=0.85,
            genesis_prob=0.3,
            init_weight_scale=0.2,
            inactivity_threshold=300,
            utility_threshold=-3.0
        )
        
        # Train
        start_time = time.time()
        key, init_key = random.split(key)
        state = initialize_network(init_key, config)
        
        n_steps = len(task.inputs)
        n_epochs = 30
        steps_per_epoch = min(200, n_steps // 3)
        
        history = {'accuracy': [], 'error': [], 'n_nodes': []}
        
        for epoch in range(n_epochs):
            epoch_error = 0.0
            correct = 0
            total = 0
            
            for step_i in range(steps_per_epoch):
                key, step_key = random.split(key)
                
                pos = (epoch * steps_per_epoch + step_i) % n_steps
                current_input = task.inputs[pos]
                target = task.targets[pos]
                
                output_start = config.n_symbols
                output_end = 2 * config.n_symbols
                recent_error = jnp.mean(jnp.abs(state.errors[output_start:output_end]))
                pleasure = jnp.clip(1.0 - recent_error * 3, 0.0, 1.0)
                pain = jnp.clip(recent_error * 3, 0.0, 1.0)
                homeostatic_state = jnp.array([pleasure, pain])
                
                state = step(state, current_input, target, homeostatic_state, config, step_key)
                
                output_errors = state.errors[output_start:output_end]
                epoch_error += jnp.mean(output_errors ** 2)
                
                output_preds = get_output_predictions(state, config)
                if jnp.argmax(output_preds) == jnp.argmax(target):
                    correct += 1
                total += 1
            
            history['accuracy'].append(correct / total)
            history['error'].append(float(epoch_error / steps_per_epoch))
            history['n_nodes'].append(int(jnp.sum(state.active)))
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs}: "
                      f"Accuracy={history['accuracy'][-1]:.1%}, "
                      f"Nodes={history['n_nodes'][-1]}")
        
        training_time = time.time() - start_time
        stats = get_network_stats(state, config)
        
        result = {
            'task': task.name,
            'difficulty': task.difficulty,
            'n_symbols': task.n_symbols,
            'n_steps': n_steps,
            'final_accuracy': history['accuracy'][-1],
            'final_error': history['error'][-1],
            'final_nodes': stats['n_active'],
            'nodes_spawned': stats['genesis_count'],
            'training_time': training_time,
            'history': history
        }
        results.append(result)
        
        print(f"\n  Final: Accuracy={result['final_accuracy']:.1%}, "
              f"Nodes={result['final_nodes']} (+{result['nodes_spawned']} spawned)")
        
        # Plot training curves
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].plot(history['accuracy'])
        axes[0].set_title(f'{task.name}: Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim([0, 1.1])
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(history['error'])
        axes[1].set_title(f'{task.name}: Error')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MSE')
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(history['n_nodes'])
        axes[2].set_title(f'{task.name}: Network Size')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Active Nodes')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"results_v2/harder_tasks/{task.name}.png", dpi=150)
        plt.close()
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: HARDER TASKS")
    print("=" * 70)
    
    print(f"\n{'Task':<25} {'Symbols':>8} {'Steps':>8} {'Accuracy':>10} {'Nodes':>8}")
    print("-" * 65)
    
    for r in results:
        print(f"{r['task']:<25} {r['n_symbols']:>8} {r['n_steps']:>8} "
              f"{r['final_accuracy']:>9.1%} {r['final_nodes']:>8}")
    
    # Summary figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [r['task'] for r in results]
    accs = [r['final_accuracy'] for r in results]
    colors = ['green' if a > 0.8 else 'orange' if a > 0.5 else 'red' for a in accs]
    
    ax.barh(names, accs, color=colors, alpha=0.7)
    ax.axvline(x=0.125, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    ax.set_xlabel('Accuracy')
    ax.set_title('QSPN v2 Performance on Harder Tasks')
    ax.set_xlim([0, 1.1])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig("results_v2/harder_tasks/summary.png", dpi=150)
    plt.close()
    
    print(f"\nResults saved to results_v2/harder_tasks/")
    
    return results


if __name__ == "__main__":
    results = run_harder_tasks_experiment()
