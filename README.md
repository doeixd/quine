# Quinean Self-Organizing Predictive Network (QSPN)

A JAX implementation of a self-modifying neural network based on Quine's holistic epistemology, where belief revision follows the principle of minimal mutilation, and peripheral beliefs are maximally revisable while core beliefs are protected by their centrality in the web.

## Overview

QSPN is a predictive network that:
- **Self-organizes**: Nodes spawn (genesis) when errors persist and are pruned (decay) when useless
- **Implements the Quinean mechanism**: Learning rates inversely proportional to centrality
- **Solves the Dark Room problem**: Homeostatic nodes drive exploration, not just error minimization
- **Learns hierarchical patterns**: Internal nodes can represent abstract concepts

## Key Features

### The Quinean Mechanism
- **Peripheral nodes** (observation sentences): High plasticity, easily revised by experience
- **Core nodes**: Protected by centrality—many other beliefs depend on them
- **Homeostatic nodes**: Absolutely protected, never revised

### Dynamic Structure
- **Genesis**: Spawn new nodes when prediction error persists
- **Decay**: Prune nodes that are inactive or have negative utility
- **Centrality-based learning rates**: η_i = base_lr / (1 + centrality_i)

## Installation

```bash
# Clone repository
git clone <repository-url>
cd quine

# Install dependencies
pip install jax jaxlib matplotlib numpy optax pandas networkx
```

For GPU support:
```bash
pip install jax[cuda12]  # or jax[cuda11] depending on your CUDA version
```

## Quick Start

### 1. Run Basic Demo
```bash
python qspn.py
```

This runs a simple sequence learning task and generates `qspn_demo_results.png`.

### 2. Run Unit Tests
```bash
python test_qspn.py
```

Tests core functionality:
- Quinean plasticity (peripheral > core learning rates)
- Genesis on persistent error
- Decay of useless nodes
- Homeostatic protection

### 3. Run Full Experiment Suite
```bash
python run_experiments.py
```

This will:
1. Train QSPN and Transformer on 6 different tasks
2. Generate visualizations for each task
3. Create comparison figures
4. Save summary table with all metrics

Results are saved to `results/`:
```
results/
├── summary.csv                    # Metrics table
├── summary.png                    # Overview figure
├── ablation_results.txt           # Robustness test results
└── visualizations/
    ├── simple_sequence/
    │   ├── comparison.png         # QSPN vs Transformer
    │   ├── qspn_weights.png       # Weight matrix heatmap
    │   ├── qspn_graph.png         # Network graph
    │   ├── qspn_dashboard.png     # Training dynamics
    │   └── qspn_centrality_evolution.png
    ├── multi_pattern/
    └── ... (other tasks)
```

## Project Structure

```
qspn.py                    # Core QSPN implementation
tasks.py                   # Task suite (6 sequence learning tasks)
transformer_baseline.py    # Minimal transformer for comparison
run_comparison.py          # Comparison experiments
run_experiments.py         # Main experiment runner
visualization.py           # Visualization utilities
test_qspn.py              # Unit tests
README.md                  # This file
```

## Tasks

The evaluation suite includes 6 tasks of varying difficulty:

1. **simple_sequence** (easy): Basic repeating pattern `[0,1,2,3,2,1]`
2. **multi_pattern** (medium): Multiple patterns that switch periodically
3. **hierarchical** (medium): Nested structure - chunks within chunks
4. **noisy_pattern** (medium): Regular pattern with 15% random noise
5. **long_range** (hard): Symbol at position t predicts symbol at t+5
6. **contextual** (hard): Context-dependent predictions (same symbol means different things)

## Configuration

### QSPN Config
```python
config = Config(
    max_nodes=64,                  # Maximum network size
    n_peripheral=8,                # Sensory/motor interface nodes
    n_homeostatic=2,               # Pleasure and pain nodes
    n_initial_core=6,              # Starting internal structure

    # Learning
    base_learning_rate=0.08,       # Base LR for peripheral nodes
    centrality_scale=0.5,          # How much centrality protects nodes
    weight_decay=0.9995,           # Slow weight decay

    # Genesis (growth)
    error_threshold=0.2,           # Error level that triggers spawning
    genesis_prob=0.15,             # Probability of spawn when triggered
    init_weight_scale=0.25,        # Initial weight strength

    # Decay (pruning)
    inactivity_threshold=500,      # Prune if inactive this many steps
    utility_threshold=-5.0,        # Prune if utility below this
)
```

### Key Hyperparameters

**For faster growth**: Increase `genesis_prob`, decrease `error_threshold`
**For more stability**: Increase `inactivity_threshold`, decrease pruning
**For stronger Quinean effect**: Increase `centrality_scale`

## Understanding the Visualizations

### Weight Matrix Heatmap
Shows `W_td` (top-down prediction weights):
- **Green box**: Peripheral → Peripheral connections
- **Orange box**: Homeostatic nodes
- **Purple box**: Internal → Internal connections
- Color: Blue = positive, Red = negative

### Network Graph
Radial layout based on centrality:
- **Center**: High-centrality core nodes (dark red)
- **Outer ring**: Peripheral nodes (green)
- **Top**: Homeostatic nodes (gold)
- **Edge thickness**: Connection strength
- **Edge color**: Blue = positive, Red = negative

### Training Dashboard
2×3 subplot showing:
1. Error over time (log scale)
2. Network size (growth/decay dynamics)
3. Centrality statistics (mean, max)
4. Learning rate distribution (peripheral vs internal)
5. Weight magnitude distribution
6. Activation sparsity

### Centrality Evolution
- **Top**: Violin plot of centrality distribution over time
- **Bottom**: Trajectories of top-5 most central nodes

## Comparison with Transformer

The project includes a minimal transformer baseline with matched parameter count for fair comparison.

### Expected Differences

**QSPN advantages**:
- **Adaptation**: Peripheral nodes quickly adapt to pattern changes
- **Interpretability**: Can identify core vs peripheral structure
- **Graceful degradation**: Removing peripheral nodes hurts less than core

**Transformer advantages**:
- **Final accuracy**: May achieve lower final error on complex tasks
- **Stability**: Fixed architecture, no growth/decay dynamics

### Running Specific Comparisons

```python
from run_comparison import run_single_comparison, ablation_experiment
from tasks import simple_sequence_task
from qspn import Config
from jax import random

key = random.PRNGKey(42)
config = Config()

# Create task
task = simple_sequence_task(key, n_steps=600)

# Run comparison
result = run_single_comparison(key, task, config)

# Run ablation (test robustness)
ablation_result = ablation_experiment(
    key, result['qspn']['state'], task, config,
    ablation_fraction=0.3
)
```

## Advanced Usage

### Creating Custom Tasks

```python
from tasks import Task
import jax.numpy as jnp
import jax

def my_custom_task(key, n_steps=600, n_symbols=8):
    """Create a custom sequence learning task."""

    # Define your pattern
    pattern = jnp.array([0, 1, 2, 3])

    # Repeat to fill n_steps
    n_repeats = (n_steps + len(pattern) - 1) // len(pattern)
    sequence = jnp.tile(pattern, n_repeats)[:n_steps]

    # Create one-hot inputs and targets
    inputs = jax.nn.one_hot(sequence, n_symbols)
    targets = jax.nn.one_hot(jnp.roll(sequence, -1), n_symbols)

    return Task(
        name='my_task',
        inputs=inputs,
        targets=targets,
        difficulty='easy',
        description='My custom pattern',
        optimal_error=0.0
    )
```

### Training on Custom Task

```python
from qspn import Config, initialize_network, step
from jax import random
import jax.numpy as jnp

key = random.PRNGKey(0)
config = Config()

# Initialize network
key, init_key = random.split(key)
state = initialize_network(init_key, config)

# Training loop
task = my_custom_task(key)
for epoch in range(10):
    for i in range(len(task.inputs)):
        key, step_key = random.split(key)

        external_input = task.inputs[i]
        homeostatic_state = jnp.array([0.8, 0.2])  # Pleasure/pain

        state = step(state, external_input, homeostatic_state, step_key, config)

    print(f"Epoch {epoch}: Error = {jnp.mean(state.errors**2):.4f}")
```

## Performance Tips

### For CPU
- Reduce `max_nodes` to 32 or less
- Reduce `settling_steps` to 5
- Use smaller batch sizes for transformer

### For GPU
- Increase batch sizes
- Can handle larger networks (max_nodes=128+)
- JIT compilation will be slower first time, then fast

### Debugging

Enable detailed logging:
```python
# In run_experiments.py or run_comparison.py
import logging
logging.basicConfig(level=logging.DEBUG)
```

Check for NaN/Inf:
```python
from qspn import get_network_stats

stats = get_network_stats(state, config)
print(stats)  # Check for NaN values
```

## Citation

If you use this code, please cite:

```
@software{qspn2025,
  title={Quinean Self-Organizing Predictive Network},
  author={[Your Name]},
  year={2025},
  url={[Repository URL]}
}
```

## Philosophy Background

The network implements ideas from:
- **W.V.O. Quine**: "Two Dogmas of Empiricism" (1951) - web of belief, holistic revision
- **Predictive Processing**: Perception as prediction error minimization
- **Free Energy Principle**: Homeostatic nodes prevent "Dark Room" problem

### Key Philosophical Principles

1. **No belief is immune to revision** (except homeostatic axioms)
2. **Revision follows minimal mutilation**: Protect central beliefs
3. **Peripheral beliefs face experience directly**: High plasticity
4. **Core beliefs are protected by structural dependencies**: Low plasticity

## License

[Your chosen license]

## Contributing

Contributions welcome! Areas for improvement:
- Additional task types
- Better genesis strategies
- Alternative centrality measures
- Theoretical analysis

## Contact

[Your contact information]
