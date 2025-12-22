
import harder_tasks
import benchmark_all
from jax import random
import jax.numpy as jnp
import jax

def verify():
    # Standard verification
    key = random.PRNGKey(42)
    task = harder_tasks.trivial_identity_task(key)
    print(f"\n--- Verifying Task: {task.name} ---")

    # Run v17
    print("Running v17...")
    res17 = benchmark_all.run_v17(task, n_epochs=20)
    print(f"v17 Acc: {res17.final_accuracy:.1%}")
    
    # Run v14c
    print("Running v14c...")
    res14c = benchmark_all.run_v14c(task, n_epochs=20)
    print(f"v14c Acc: {res14c.final_accuracy:.1%}")
    
    # Run v15b
    print("Running v15b...")
    res15b = benchmark_all.run_v15b(task, n_epochs=20)
    print(f"v15b Acc: {res15b.final_accuracy:.1%}")

if __name__ == "__main__":
    verify()
