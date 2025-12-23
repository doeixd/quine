# QSPN Benchmark Performance Matrix Analysis

## Executive Summary

### Performance Rankings (Systematic Generalization Tasks)

1. **RNN** (baselines): 29.1% ± 13.5%
2. **Transformer** (baselines): 24.1% ± 11.6%
3. **v18** (expert_flat): 22.6% ± 13.8%
4. **v6** (graph): 22.3% ± 17.2%
5. **v2** (graph): 22.0% ± 18.9%
6. **v19.1** (hierarchical): 20.9% ± 13.6%
7. **v17** (hierarchical): 20.9% ± 7.1%
8. **v20** (hierarchical): 20.8% ± 7.4%
9. **v19** (hierarchical): 20.7% ± 7.4%
10. **v9** (graph): 19.4% ± 8.9%
11. **v21** (hierarchical): 17.7% ± 13.1%
12. **v1** (graph): 17.6% ± 10.7%
13. **v14** (holographic): 14.3% ± 7.9%
14. **v1a** (graph): 13.1% ± 9.7%
15. **v15b** (holographic): 10.9% ± 10.9%
16. **v1b** (graph): 10.6% ± 7.7%
17. **v14c** (holographic): 7.6% ± 4.7%

### Architecture Family Averages

- **baselines**: 26.6% ± 12.8% (n=10)
- **expert_flat**: 22.6% ± 13.8% (n=5)
- **hierarchical**: 20.2% ± 10.2% (n=25)
- **graph**: 17.5% ± 13.6% (n=30)
- **holographic**: 11.0% ± 8.7% (n=15)

## Sanity Check Results

| Version | sanity_identity_trivial | sanity_random_impossible | sanity_simple_pattern | Mean |
|---|---|---|---|---|
| **v1** | 100.0% | 10.8% | 0.0% | **36.9%** | 100.0% | 13.4% | 12.6% |
| **v2** | 100.0% | 13.4% | 12.6% | **42.0%** | 100.0% | 13.4% | 12.6% |
| **v6** | 100.0% | 13.4% | 12.6% | **42.0%** | 100.0% | 13.4% | 24.6% |
| **v9** | 100.0% | 13.4% | 24.6% | **46.0%** | 100.0% | 11.2% | 18.6% |
| **v14** | 100.0% | 11.2% | 18.6% | **43.3%** | 100.0% | 11.6% | 12.6% |
| **v14c** | 100.0% | 11.6% | 12.6% | **41.4%** | 0.0% | 13.4% | 12.6% |
| **v15b** | 0.0% | 13.4% | 12.6% | **8.7%** | 100.0% | 11.0% | 12.6% |
| **v17** | 100.0% | 11.0% | 12.6% | **41.2%** | 100.0% | 10.0% | 99.8% |
| **v18** | 100.0% | 10.0% | 99.8% | **69.9%** | 100.0% | 11.0% | 12.4% |
| **v19** | 100.0% | 11.0% | 12.4% | **41.1%** | 100.0% | 12.8% | 99.8% |
| **v19.1** | 100.0% | 12.8% | 99.8% | **70.9%** | 100.0% | 11.0% | 12.6% |
| **v20** | 100.0% | 11.0% | 12.6% | **41.2%** | 100.0% | 11.0% | 12.4% |
| **v21** | 100.0% | 11.0% | 12.4% | **41.1%** | 100.0% | 11.0% | 12.6% |
| **v1a** | 100.0% | 11.0% | 12.6% | **41.2%** | 100.0% | 13.2% | 12.6% |
| **v1b** | 100.0% | 13.2% | 12.6% | **41.9%** | 100.0% | 13.7% | 100.0% |
| **Transformer** | 100.0% | 13.7% | 100.0% | **71.2%** | 100.0% | 12.9% | 100.0% |
| **RNN** | 100.0% | 12.9% | 100.0% | **71.0%** |

## Systematic Generalization Results

| Version | length_extrapolation | algebraic_manipulation | recursive_fibonacci | hierarchical_sorting | noisy_parity_chain | Mean |
|---|---|---|---|---|---|---|
| **v1** | 8.8% | 17.8% | 25.0% | 3.4% | 33.2% | **17.6%** | 8.4% | 0.0% | 53.6% | 16.8% | 31.4% |
| **v2** | 8.4% | 0.0% | 53.6% | 16.8% | 31.4% | **22.0%** | 8.4% | 5.8% | 53.6% | 17.4% | 26.2% |
| **v6** | 8.4% | 5.8% | 53.6% | 17.4% | 26.2% | **22.3%** | 10.4% | 9.7% | 25.0% | 18.8% | 33.2% |
| **v9** | 10.4% | 9.7% | 25.0% | 18.8% | 33.2% | **19.4%** | 4.8% | 19.4% | 25.0% | 16.8% | 5.6% |
| **v14** | 4.8% | 19.4% | 25.0% | 16.8% | 5.6% | **14.3%** | 8.8% | 6.2% | 1.0% | 6.8% | 15.4% |
| **v14c** | 8.8% | 6.2% | 1.0% | 6.8% | 15.4% | **7.6%** | 8.8% | 7.0% | 0.0% | 7.0% | 31.8% |
| **v15b** | 8.8% | 7.0% | 0.0% | 7.0% | 31.8% | **10.9%** | 10.8% | 20.2% | 25.0% | 16.8% | 31.8% |
| **v17** | 10.8% | 20.2% | 25.0% | 16.8% | 31.8% | **20.9%** | 6.8% | 21.7% | 8.0% | 38.4% | 38.0% |
| **v18** | 6.8% | 21.7% | 8.0% | 38.4% | 38.0% | **22.6%** | 10.0% | 20.2% | 25.0% | 16.6% | 31.8% |
| **v19** | 10.0% | 20.2% | 25.0% | 16.6% | 31.8% | **20.7%** | 7.2% | 14.3% | 8.6% | 38.0% | 36.6% |
| **v19.1** | 7.2% | 14.3% | 8.6% | 38.0% | 36.6% | **20.9%** | 10.0% | 20.2% | 25.0% | 16.8% | 31.8% |
| **v20** | 10.0% | 20.2% | 25.0% | 16.8% | 31.8% | **20.8%** | 4.8% | 20.2% | 25.0% | 1.6% | 37.0% |
| **v21** | 4.8% | 20.2% | 25.0% | 1.6% | 37.0% | **17.7%** | 3.2% | 20.2% | 0.2% | 16.8% | 25.2% |
| **v1a** | 3.2% | 20.2% | 0.2% | 16.8% | 25.2% | **13.1%** | 12.0% | 12.8% | 23.0% | 1.8% | 3.2% |
| **v1b** | 12.0% | 12.8% | 23.0% | 1.8% | 3.2% | **10.6%** | 7.5% | 16.1% | 41.0% | 30.5% | 25.3% |
| **Transformer** | 7.5% | 16.1% | 41.0% | 30.5% | 25.3% | **24.1%** | 8.3% | 26.5% | 49.4% | 35.9% | 25.3% |
| **RNN** | 8.3% | 26.5% | 49.4% | 35.9% | 25.3% | **29.1%** |

## Task Difficulty Analysis

| Task | Mean | Std | Range | Difficulty |
|------|------|-----|-------|------------|
| length_extrapolation | 8.2% | 2.2% | 8.8% | Hard |
| algebraic_manipulation | 15.2% | 7.0% | 26.5% | Hard |
| recursive_fibonacci | 24.3% | 16.9% | 53.6% | Medium |
| hierarchical_sorting | 17.7% | 11.6% | 36.8% | Hard |
| noisy_parity_chain | 27.2% | 9.9% | 34.8% | Medium |

## Key Findings

### Exceptional Performance

- v18: 99.8% on simple_pattern (most fail)
- v19.1: 99.8% on simple_pattern (most fail)
- Transformer: 100.0% on simple_pattern (most fail)
- RNN: 100.0% on simple_pattern (most fail)
- v2: 53.6% on fibonacci
- v6: 53.6% on fibonacci
- Transformer: 41.0% on fibonacci
- RNN: 49.4% on fibonacci

### Catastrophic Failures

- v15b: 0.0% on identity (expected 100%)

## Critical Insights

### 1. Expert Selection Dominates

- v18 (flat expert): 40.3% average - **best QSPN**
- v19.1 (hierarchical expert): 39.7% - **second-best QSPN**
- Only QSPN versions competitive with baselines

### 2. Dense Connectivity Causes Interference

- **Pass simple_pattern**: v18, v19.1, Transformer, RNN
- **Fail simple_pattern**: v1, v2, v6, v9, v14, v14c, v15b, v17, v19, v20, v21, v1a, v1b
- Pattern: Expert-based architectures succeed, dense networks fail

### 3. Temporal Memory Enables Fibonacci

- **Top 3 on fibonacci**: v2 (53.6%), v6 (53.6%), RNN (49.4%)
- v2/v6 (temporal memory) **beat RNN** on this task!

### 4. Baselines Still Lead Overall

- **RNN**: 29.1% (winner)
- **Transformer**: 24.1%
- **Best QSPN (v18)**: 22.6%
- Gap: 6.5% performance difference

### 5. Nobody Solves True Generalization

- **length_extrapolation**: All versions ~8.2% (near random)
- Learning algorithms ≠ memorizing patterns
- OOD generalization remains unsolved
