# QSPN Enhancement Plan: Visualization, Harder Tasks, and Transformer Comparison

## Overview

You are enhancing a JAX implementation of a Quinean Self-Organizing Predictive Network (QSPN). The existing code is in `qspn.py` and is functional. Your task is to add three major features:

1. **Visualization Suite** - Show weight structure, centrality distribution, and network dynamics
2. **Harder Learning Tasks** - Create more challenging sequence prediction problems
3. **Transformer Baseline** - Implement a comparable transformer and compare performance

All code should be JAX-native, JIT-compatible where possible, and follow the existing code style.

---

## Part 1: Visualization Suite

### 1.1 Weight Matrix Heatmap

Create a function `visualize_weights(state, config, save_path)` that:

- Plots `W_td` as a heatmap with colorbar
- Annotates regions: peripheral (indices 0 to n_peripheral), homeostatic (next n_homeostatic), internal (rest)
- Draws box outlines around these regions
- Uses diverging colormap (blue-white-red) centered at 0
- Saves to `save_path`

```python
def visualize_weights(state: NetworkState, config: Config, save_path: str):
    """
    Heatmap of top-down weight matrix showing:
    - Peripheral → Internal connections
    - Internal → Internal connections  
    - Connections to Homeostatic nodes
    """
    # Implementation here
```

### 1.2 Centrality Distribution Over Time

Create a function `track_centrality_evolution(history)` that:

- Takes a list of NetworkState snapshots (captured every N steps)
- Plots centrality distribution as stacked histogram or violin plot over time
- Shows emergence of core (high centrality) vs edge (low centrality) nodes
- Highlights the top-5 most central nodes' trajectories as individual lines

Data structure to capture during training:
```python
@dataclass
class TrainingSnapshot:
    timestep: int
    centralities: jnp.ndarray  # All node centralities
    active_mask: jnp.ndarray   # Which nodes are active
    mean_error: float
    n_active: int
```

### 1.3 Network Graph Visualization

Create a function `visualize_graph(state, config, save_path)` that:

- Uses networkx or manual positioning
- Positions nodes by centrality: high centrality → center, low → outside
- Peripheral nodes on outer ring (fixed positions)
- Homeostatic nodes at top (special markers)
- Edge thickness proportional to |weight|
- Edge color: blue = positive, red = negative
- Node size proportional to centrality
- Node color: gradient from yellow (low centrality) to dark red (high centrality)

```python
def visualize_graph(state: NetworkState, config: Config, save_path: str):
    """
    Graph visualization with radial layout based on centrality.
    Core nodes at center, peripheral at edges.
    """
    # Position calculation:
    # - peripheral: evenly spaced on circle of radius 2
    # - homeostatic: top of graph
    # - internal: radius = 1.5 * (1 - centrality/max_centrality)
```

### 1.4 Learning Dynamics Dashboard

Create a function `plot_training_dashboard(history, save_path)` that produces a 2x3 subplot figure:

1. **Top-left**: Error over time (already exists, enhance with log scale option)
2. **Top-middle**: Node count over time (births, deaths, net)
3. **Top-right**: Centrality stats (mean, max, std as separate lines)
4. **Bottom-left**: Learning rate distribution (peripheral vs internal, box plot per epoch)
5. **Bottom-middle**: Weight magnitude distribution over time (histogram evolution)
6. **Bottom-right**: Activation sparsity (what fraction of nodes are active > 0.1)

### 1.5 Animation (Optional but Impressive)

Create `animate_training(snapshots, save_path)` that:

- Produces an MP4 or GIF showing graph evolution
- Each frame is one snapshot
- Watch nodes appear (genesis), disappear (decay), and connections form
- Use matplotlib.animation or save frames and ffmpeg

---

## Part 2: Harder Learning Tasks

### 2.1 Task Suite

Create a `tasks.py` module with the following tasks, each returning `(inputs, targets, metadata)`:

#### Task A: Multi-Pattern Switching
```python
def multi_pattern_task(key, n_steps, n_symbols, switch_interval=50):
    """
    Multiple patterns that switch periodically.
    E.g., Pattern A for 50 steps, then Pattern B for 50, etc.
    Tests: Can the network maintain multiple internal models?
    """
    patterns = [
        [0, 1, 2, 3],        # Simple ascending
        [3, 2, 1, 0],        # Simple descending  
        [0, 2, 1, 3],        # Interleaved
    ]
    # Generate sequence that switches between patterns
```

#### Task B: Hierarchical Sequences
```python
def hierarchical_task(key, n_steps, n_symbols):
    """
    Nested structure: chunks within chunks.
    E.g., [[A B] [C D]] [[A B] [C D]] [[E F] [G H]] [[E F] [G H]]
    Tests: Can the network develop hierarchical representations?
    """
```

#### Task C: Noisy Patterns
```python
def noisy_pattern_task(key, n_steps, n_symbols, noise_prob=0.1):
    """
    Regular pattern with random noise injected.
    Tests: Can the network maintain beliefs despite occasional contradictions?
    """
```

#### Task D: Long-Range Dependencies
```python
def long_range_task(key, n_steps, n_symbols, gap=10):
    """
    Symbol at position t predicts symbol at position t+gap.
    E.g., if you see A, then 10 steps later you'll see X.
    Tests: Can internal nodes maintain state over time?
    """
```

#### Task E: Contextual Prediction
```python
def contextual_task(key, n_steps, n_symbols):
    """
    Same symbol means different things in different contexts.
    E.g., A-B-C vs X-B-Y (B predicts C after A, but Y after X)
    Tests: Context-dependent internal representations.
    """
```

### 2.2 Task Interface

Each task function should return:
```python
@dataclass
class Task:
    name: str
    inputs: jnp.ndarray          # Shape: [n_steps, n_symbols] one-hot
    targets: jnp.ndarray         # Shape: [n_steps, n_symbols] one-hot (next symbol)
    difficulty: str              # 'easy', 'medium', 'hard'
    description: str             # Human-readable description
    optimal_error: float         # Theoretical minimum error (for noisy tasks)
```

### 2.3 Evaluation Harness

```python
def evaluate_on_task(model_fn, task: Task, key) -> dict:
    """
    Run a model on a task and return metrics.
    
    Returns:
        {
            'final_error': float,
            'error_curve': list[float],
            'convergence_step': int,  # When error < 1.1 * optimal
            'n_parameters': int,
        }
    """
```

---

## Part 3: Transformer Baseline

### 3.1 Minimal Transformer Implementation

Create `transformer_baseline.py` with a small transformer for sequence prediction:

```python
class TransformerConfig(NamedTuple):
    vocab_size: int = 8
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 32
    dropout: float = 0.0

def init_transformer(key, config: TransformerConfig) -> dict:
    """Initialize transformer parameters."""
    
def transformer_forward(params, x, config: TransformerConfig) -> jnp.ndarray:
    """
    Forward pass.
    x: [batch, seq_len] integer tokens
    returns: [batch, seq_len, vocab_size] logits
    """

def transformer_loss(params, x, y, config):
    """Cross-entropy loss for next-token prediction."""

def train_transformer(key, task: Task, config: TransformerConfig, n_epochs: int):
    """
    Train transformer on task using Adam.
    Returns (final_params, history).
    """
```

### 3.2 Parameter Matching

Critical: Match parameter count between QSPN and Transformer for fair comparison.

```python
def count_qspn_parameters(state: NetworkState) -> int:
    """Count trainable parameters in QSPN (active weights)."""
    active_mask = state.active[:, None] & state.active[None, :]
    n_weights = jnp.sum(active_mask) * 2  # W_td and W_bu
    return int(n_weights)

def count_transformer_parameters(params: dict) -> int:
    """Count parameters in transformer."""
    return sum(p.size for p in jax.tree_util.tree_leaves(params))

def match_transformer_to_qspn(qspn_state, n_symbols):
    """
    Return TransformerConfig with approximately same parameter count as QSPN.
    """
```

### 3.3 Comparison Experiments

Create `run_comparison.py`:

```python
def run_comparison(task: Task, qspn_config: Config, n_runs: int = 5):
    """
    Run both models on same task multiple times.
    
    Returns:
        {
            'qspn': {
                'errors': [run1_curve, run2_curve, ...],
                'final_errors': [float, ...],
                'n_params': int,
                'training_time': float,
            },
            'transformer': {
                'errors': [...],
                'final_errors': [...],
                'n_params': int,
                'training_time': float,
            }
        }
    """
```

### 3.4 Comparison Visualizations

```python
def plot_comparison(results: dict, task_name: str, save_path: str):
    """
    Side-by-side comparison figure:
    
    Row 1: Learning curves (error vs epoch) with confidence bands
    Row 2: Final error bar chart | Parameter count bar chart | Time bar chart
    Row 3: QSPN-specific (centrality evolution) | Transformer-specific (attention patterns)
    """
```

### 3.5 Specific Comparisons to Highlight

The comparison should emphasize where QSPN might differ from transformers:

1. **Sample efficiency**: How fast does each reach low error?
2. **Adaptation**: If pattern changes mid-training, which adapts faster?
3. **Graceful degradation**: Remove random nodes/weights—which is more robust?
4. **Interpretability**: Can you identify "what the network learned" in each?

Create specific experiments:

```python
def adaptation_experiment(task_a: Task, task_b: Task, switch_step: int):
    """
    Train on task_a, then switch to task_b.
    Measure how quickly each model adapts.
    QSPN should adapt faster (peripheral updates quickly, core preserved).
    """

def ablation_experiment(model, task, ablation_fraction: float):
    """
    Remove ablation_fraction of parameters randomly.
    Measure performance degradation.
    QSPN should degrade gracefully (removing peripheral hurts less than core).
    """
```

---

## Part 4: Integration and Main Script

### 4.1 Main Experiment Runner

Create `run_experiments.py`:

```python
def main():
    # 1. Run QSPN on all tasks, save results
    # 2. Run matched Transformer on all tasks, save results  
    # 3. Generate all visualizations
    # 4. Generate comparison figures
    # 5. Print summary table
    
    tasks = [
        simple_sequence_task(...),
        multi_pattern_task(...),
        hierarchical_task(...),
        noisy_pattern_task(...),
        long_range_task(...),
        contextual_task(...),
    ]
    
    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Task: {task.name}")
        print(f"{'='*60}")
        
        # Run comparison
        results = run_comparison(task, qspn_config, transformer_config)
        
        # Visualize
        plot_comparison(results, task.name, f"results/{task.name}_comparison.png")
        
        # QSPN-specific visualizations
        visualize_weights(qspn_final_state, config, f"results/{task.name}_qspn_weights.png")
        visualize_graph(qspn_final_state, config, f"results/{task.name}_qspn_graph.png")
    
    # Summary
    generate_summary_table(all_results, "results/summary.csv")
    generate_summary_figure(all_results, "results/summary.png")
```

### 4.2 Output Structure

```
results/
├── summary.csv                    # All metrics in one table
├── summary.png                    # Overview figure
├── simple_sequence/
│   ├── comparison.png             # QSPN vs Transformer
│   ├── qspn_weights.png           # Weight heatmap
│   ├── qspn_graph.png             # Network visualization
│   ├── qspn_centrality.png        # Centrality evolution
│   └── qspn_dashboard.png         # Training dynamics
├── multi_pattern/
│   └── ...
└── ...
```

---

## Part 5: Implementation Notes

### Dependencies

Add to requirements:
```
jax[cpu]  # or jax[cuda12]
matplotlib
networkx
numpy
optax  # For transformer training (Adam optimizer)
```

### Code Style

- All JAX functions that can be JIT-compiled should be
- Use `partial(jit, static_argnums=(...))` for functions with config arguments
- Type hints everywhere
- Docstrings for all public functions

### Testing

Create `test_qspn.py` with:
```python
def test_centrality_increases_with_connections():
    """More outgoing connections → higher centrality."""

def test_peripheral_plasticity_higher_than_core():
    """Learning rate: peripheral > internal."""

def test_genesis_triggers_on_persistent_error():
    """High persistent error → new node spawned."""

def test_decay_removes_useless_nodes():
    """Nodes with negative utility get pruned."""

def test_homeostatic_never_updated():
    """Homeostatic node weights don't change."""
```

---

## Deliverables Checklist

- [ ] `qspn.py` - Enhanced with visualization hooks
- [ ] `tasks.py` - Task suite with 5+ tasks
- [ ] `transformer_baseline.py` - Minimal transformer implementation
- [ ] `visualization.py` - All visualization functions
- [ ] `run_comparison.py` - Comparison experiment runner
- [ ] `run_experiments.py` - Main script
- [ ] `test_qspn.py` - Unit tests
- [ ] `results/` - Generated figures and data
- [ ] `README.md` - How to run everything

---

## Success Criteria

1. **Visualizations clearly show the Quinean mechanism**: Centrality distribution with distinct core/periphery, learning rate differences visible.

2. **QSPN learns all tasks**: Error decreases significantly on each task.

3. **Fair comparison**: Transformer has matched parameter count (within 20%).

4. **Interesting differences emerge**: At least one metric where QSPN outperforms (e.g., adaptation speed) and one where Transformer outperforms (e.g., final accuracy on complex tasks).

5. **Code is clean and runnable**: `python run_experiments.py` produces all results.
