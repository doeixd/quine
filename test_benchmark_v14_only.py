#!/usr/bin/env python3
"""Quick benchmark test of v14 with correct config."""
import sys
sys.path.insert(0, '.')
from benchmark_all import run_v14
import harder_tasks
from jax import random

# Create simple task
key = random.PRNGKey(42)
tasks = harder_tasks.create_harder_tasks(key)
simple_task = tasks[0]  # Pick first task

print(f"Testing v14 on task: {simple_task.name}")
try:
    result = run_v14(simple_task, n_epochs=3, seed=42)
    print(f"[OK] v14 result:")
    print(f"  Accuracy: {result.final_accuracy:.3f}")
    print(f"  Error: {result.final_error:.4f}")
    print(f"  Params: {result.param_count}")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
