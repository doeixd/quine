# Analysis of QSPN v1a and v1b Performance Issues

This report diagnoses why versions **1a** and **1b** of the Quinean Self-Organizing Predictive Network (QSPN) are underperforming in the systematic generalization benchmarks compared to later versions like **v18** and **v19.1**.

## Executive Summary

Versions **1a** and **1b** fail on sequence prediction tasks because they are fundamentally configured as **unsupervised auto-encoders** rather than **temporal predictors**. 
- **v1a** learns to reconstruct the *current* symbol instead of predicting the *next* one.
- **v1b** builds internal context representations but lacks a supervised mechanism to map these representations to the specific symbol targets required by the benchmark.

---

## 1. QSPN v1a: The Auto-Encoder Trap

Version **1a** implements a "Constructivist" architecture with structural genesis (adding nodes) and decay (pruning). While sophisticated, its learning loop contains a fatal flaw for sequence prediction.

### The Issue: Learning Identity instead of Prediction
In `qspn_v1a.py`, the `compute_errors` function calculates error by comparing the network's internal predictions with the **current** input clamped to the peripheral nodes:

```python
# qspn_v1a.py
def compute_errors(state: NetworkState, inp: jnp.ndarray, cfg: Config):
    preds = compute_predictions(state)
    reality = jnp.where(state.is_peripheral, inp, ...) # inp is the CURRENT symbol
    return (reality - preds) * state.active
```

Because the `step` function (and the `benchmark_all.py` adapter) passes the current symbol $x_t$ as `inp`, the model learns $W_{td}$ such that it can reconstruct $x_t$ from its own activations. 

### Result on Benchmarks
- **Sanity Identity Trivial (100% ACC)**: Correct by accident. Since $x_t = x_{t+1}$ in a constant sequence, an auto-encoder that predicts the current symbol correctly "predicts" the next one.
- **Sanity Simple Pattern (12.6% ACC)**: Failure. In a counting pattern (e.g., 1, 2, 3), the model predicts "1" when it sees "1", but the benchmark expects "2". With 8 symbols, 12.6% is essentially random guessing.

---

## 2. QSPN v1b: The "Echo" Without a Voice

Version **1b** uses a "Dendritic Consensus" architecture with Cortical Columns. It is designed to model complex contextual associations but lacks a supervised output layer.

### The Issue: Unsupervised Consistency vs. Supervised Prediction
The `v1b` architecture uses **Predictive Coding** logic where columns try to predict the `global_context` from the previous step.

```python
# qspn_v1b.py
def compute_error(col: ColumnState, context_input: jnp.ndarray):
    my_prediction = jnp.dot(col.spikes, col.W_project)
    diff = context_input - my_prediction # context_input is PREVIOUS global_context
    ...
```

The model is effectively learning to maintain a stable "consensus" of what it has seen. However:
1. **No Target Signal**: The training loop in `benchmark_all.py` never provides the `target` symbol to `v1b`. It only ever sees the current sequence.
2. **Arbitrary Mapping**: During evaluation, the benchmark takes the first $N$ dimensions of the `global_context` vector and treats them as a symbol prediction. Since `v1b` was never trained to map its internal state to specific symbol labels, this "prediction" is essentially random noise.

### Result on Benchmarks
`v1b` performs even worse than `v1a` on tasks like **Hierarchical Sorting** and **Noisy Parity Chain** because its internal dynamics are too complex to converge on a simple identity mapping without explicit supervision.

---

## 3. Contrast with Successful Versions (v18, v19.1)

In contrast, **v18** and **v19.1** are explicitly designed for **Predictive State Tracking**:

| Feature | v1a / v1b | v18 / v19.1 |
| :--- | :--- | :--- |
| **Learning Goal** | Minimize reconstruction error of $x_t$ | Minimize prediction error of $x_{t+1}$ |
| **Supervision** | Unsupervised (clamped reality) | Supervised (explicit target symbol) |
| **Architecture** | Biologically detailed (settling, dendrites) | Computationally targeted (Sparse Experts + Latent) |
| **State** | High-dimensional activation web | Dense, persistent latent memory |

## Recommendations for Future Evolution

To fix **v1a** or **v1b** for these benchmarks:
1. **Shift the Time Window**: Modify the error calculation so that `reality` is $x_{t+1}$ (the symbol we want to predict) while `preds` is calculated from $x_t$.
2. **Add a Readout Head**: For `v1b`, add a small linear layer (or expert pool) that takes the internal `global_context` and is trained to minimize MSE against the next symbol.
3. **Increase Latent Persistence**: Both models suffer from a lack of "memory" compared to the latent state in `v18`. Increasing the leak time constants or using a persistent state bus would improve systematic generalization.
