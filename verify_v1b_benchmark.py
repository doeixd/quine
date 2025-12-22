import jax
import jax.numpy as jnp
from jax import random
import benchmark_all
import harder_tasks

def test_v1b():
    print("Testing v1b benchmark integration...")
    key = random.PRNGKey(42)
    key, task_key = random.split(key)
    
    # Create a simple task
    task = harder_tasks.create_sanity_check_tasks(task_key)[1] # sanity_simple_pattern
    print(f"Task: {task.name}")
    
    try:
        result = benchmark_all.run_v1b(task, n_epochs=2)
        print(f"Result: {result}")
        print("Integration SUCCESSful!")
    except Exception as e:
        print(f"Integration FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_v1b()
