# Fair Comparison Fixes: QSPN vs Transformer

## Critical Issues Fixed

### Issue 1: QSPN Was Training on Test Data During Evaluation

**Problem**: In all QSPN versions, the evaluation loop called `step()` or similar training functions AFTER checking predictions. This meant the network was learning from test examples during evaluation.

```python
# OLD (WRONG - training on test data):
for i in range(eval_steps):
    inp = task.test_inputs[i]
    tgt = task.test_targets[i]

    preds = get_output_predictions(state, config)  # Check prediction
    # Count accuracy...

    state = v2.step(state, inp, tgt, homeo, config, k)  # TRAINS on test data!
```

**Fix**: Changed to only call `settle()` (inference without weight updates) during evaluation.

```python
# NEW (CORRECT - no training on test data):
for i in range(eval_steps):
    inp = task.test_inputs[i]
    tgt = task.test_targets[i]

    # Set input and settle WITHOUT weight updates
    new_vals = state.values.at[:task.n_symbols].set(inp)
    eval_state = state._replace(values=new_vals, prev_values=state.values)
    eval_state = v2.settle(eval_state, tgt, config)  # INFERENCE ONLY

    preds = get_output_predictions(eval_state, config)
    # Count accuracy...

    state = eval_state  # Continue from settled state (no weight changes)
```

### Issue 2: Different Data Exposure

**QSPN Training**:
- n_epochs (15) × steps_per_epoch (min(200, n_train))
- Online learning: one sample at a time
- For 1500 train samples: 15 × 200 = 3,000 training steps

**Transformer Training**:
- Creates sliding windows from sequence (window_len=64)
- For 1500-step sequence: ~1436 windows (with overlap)
- Trains for n_epochs (15) in batches of 32
- Total batches: 15 × (1436 / 32) ≈ 673 batches
- But each batch contains 32 windows, so more data exposure

**Status**: This difference remains, but both now use proper train/test splits.

###Issue 3: Evaluation Methodology Differences

**QSPN Evaluation**:
- Sequential: processes test samples one at a time
- Maintains temporal state continuity between samples
- Now uses `settle()` only (no weight updates)

**Transformer Evaluation**:
- Batch evaluation: processes multiple windows at once
- No temporal continuity between windows
- Always used proper held-out evaluation

**Status**: Both now properly evaluate without training, but methodology difference remains (sequential vs batch).

## Files Modified

### benchmark_all.py
- `run_v1_FIXED()`: Now uses `v1.settle()` for evaluation only
- `run_v2()`: Now uses `v2.settle()` for evaluation only
- `run_v6_FIXED()`: Now uses `v2.settle()` for evaluation only (v6 uses v2's step)
- `run_v9_FIXED()`: Now uses `v9.settle()` for evaluation only
- `run_v14()`: Now uses `v14.settle()` for evaluation only

## Remaining Considerations

1. **Data Exposure**: QSPN and Transformer still see different amounts of training data due to architectural differences (online vs batch, windowing).

2. **Sequence Processing**:
   - QSPN: True sequential processing with state continuity
   - Transformer: Windowed processing without continuity

3. **Fair Comparison**: Both now use:
   - Proper train/test split (OOD test data)
   - No training during evaluation
   - Same number of epochs (15)
   - Matched parameter counts (~32k params)

## Next Steps

Run the full benchmark to see how all versions perform with truly fair evaluation:
```bash
python benchmark_all.py
```

Expected changes:
- QSPN scores may drop (no longer learning from test data)
- Transformer scores should remain similar (already had proper evaluation)
- True measure of OOD generalization capability
