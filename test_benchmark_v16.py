import benchmark_all
import harder_tasks
import jax

print("Testing v16 in benchmark context...")
key = jax.random.PRNGKey(123)
sysgen_tasks = harder_tasks.create_systematic_generalization_tasks(key)
task = sysgen_tasks[0]  # length_extrapolation

print(f"Task: {task.name}")
result = benchmark_all.run_v16(task, n_epochs=1, seed=42)
print(f"v16 result: acc={result.final_accuracy:.1%}, time={result.training_time:.2f}s, params={result.param_count}")