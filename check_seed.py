
import jax
import jax.numpy as jnp
from jax import random
import harder_tasks

def check_seed():
    seed = 123
    key = random.PRNGKey(seed)
    key, sysgen_key, sanity_key = random.split(key, 3)
    
    # recreate what benchmark_all does
    keys = random.split(sanity_key, 3) # pure_random, trivial_identity, simple_pattern
    
    # trivial_identity is keys[1]
    t_key = keys[1]
    
    # Inside trivial_identity_task
    key, train_key, test_key = random.split(t_key, 3)
    n_symbols = 8
    
    train_symbol = random.randint(train_key, (), 0, n_symbols)
    test_symbol = random.randint(test_key, (), 0, n_symbols)
    
    print(f"Seed 123:")
    print(f"Train Symbol: {train_symbol}")
    print(f"Test Symbol: {test_symbol}")
    print(f"Match? {train_symbol == test_symbol}")

if __name__ == "__main__":
    check_seed()
