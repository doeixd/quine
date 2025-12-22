import jax
import jax.numpy as jnp
from jax import random

print("Starting test...")

key = jax.random.PRNGKey(42)
keys = random.split(key, 5)
print("Split done")

W_in = random.normal(keys[2], (10, 32)) * 0.1
print("W_in created, shape:", W_in.shape)

print("Test successful!")