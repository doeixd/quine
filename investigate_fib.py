
import jax
import jax.numpy as jnp
from jax import random
import harder_tasks
import numpy as np

def investigate_fib():
    print("INVESTIGATING Recursive Fibonacci Task")
    key = random.PRNGKey(42)
    task = harder_tasks.recursive_fibonacci_task(key, n_symbols=20, train_steps=500, test_steps=200)
    
    # Decode one-hot
    train_indices = jnp.argmax(task.inputs, axis=-1)
    train_targets = jnp.argmax(task.targets, axis=-1)
    
    test_indices = jnp.argmax(task.test_inputs, axis=-1)
    test_targets = jnp.argmax(task.test_targets, axis=-1)
    
    # Task structure: QUERY, n, ANSWER, fib(n)
    # We want to see the mapping n -> fib(n) in train vs test
    
    train_map = {}
    test_map = {}
    
    print("\nTRAIN MAPPINGS:")
    # Iterate through sequence. 
    # Look for [QUERY, n, ANSWER] and see what target follows ANSWER
    # QUERY=15, ANSWER=16 (based on code reading, let's verify)
    # In harder_tasks: vocab=15 (0-14). QUERY=15, ANSWER=16.
    QUERY = 15
    ANSWER = 16
    
    train_list = np.array(train_indices)
    test_list = np.array(test_indices)
    
    for i in range(len(train_list)-2):
        if train_list[i] == QUERY and train_list[i+2] == ANSWER:
            n = train_list[i+1]
            # Target at i+2 is ANSWER (input is ANSWER). 
            # Target at i+3 is fib(n).
            # Wait, targets are roll(-1). 
            # Input[i+2] is ANSWER. Target[i+2] is fib(n).
            val = train_targets[i+2] 
            train_map[n] = val
            
    sorted_train = sorted(train_map.items())
    for k, v in sorted_train:
        print(f"  n={k} -> fib={v}")

    print("\nTEST MAPPINGS:")
    for i in range(len(test_list)-2):
        if test_list[i] == QUERY and test_list[i+2] == ANSWER:
            n = test_list[i+1]
            val = test_targets[i+2]
            test_map[n] = val
            
    sorted_test = sorted(test_map.items())
    for k, v in sorted_test:
        print(f"  n={k} -> fib={v}")
        
    # Check overlap
    train_keys = set(train_map.keys())
    test_keys = set(test_map.keys())
    print(f"\nTrain keys: {train_keys}")
    print(f"Test keys: {test_keys}")
    print(f"Overlap: {train_keys.intersection(test_keys)}")

if __name__ == "__main__":
    investigate_fib()
