#!/usr/bin/env python3
"""Test v13b on nested_hierarchy task."""
import sys
sys.path.insert(0, '.')
from benchmark_all import run_v13b
import harder_tasks
from jax import random

# Create tasks
key = random.PRNGKey(42)
tasks = harder_tasks.create_harder_tasks(key)
task = [t for t in tasks if t.name == "nested_hierarchy"][0]

print(f"Testing v13b on task: {task.name}")
print(f"Task n_symbols: {task.n_symbols}")
try:
    result = run_v13b(task, n_epochs=2, seed=42)
    print(f"[OK] v13b result:")
    print(f"  Accuracy: {result.final_accuracy:.3f}")
    print(f"  Error: {result.final_error:.4f}")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
