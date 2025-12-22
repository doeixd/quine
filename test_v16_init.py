import jax
import jax.numpy as jnp
from jax import random
from typing import NamedTuple, Tuple, List

class Config(NamedTuple):
    d_model: int = 64
    n_experts: int = 256
    n_keys: int = 16
    active_k: int = 8
    n_symbols: int = 8
    n_levels: int = 3
    level_sizes: Tuple[int, ...] = (32, 64, 128)

class LevelState(NamedTuple):
    workspace: jnp.ndarray
    keys_A: jnp.ndarray
    keys_B: jnp.ndarray
    W_in: jnp.ndarray
    W_out: jnp.ndarray
    precision_history: jnp.ndarray

class State(NamedTuple):
    levels: List[LevelState]
    arousal: float
    prediction_history: jnp.ndarray

def init_level(key, d_model, n_experts, n_keys):
    keys = random.split(key, 5)
    sub_dim = d_model // 2

    kA = random.normal(keys[0], (n_keys, sub_dim))
    kB = random.normal(keys[1], (n_keys, sub_dim))
    kA = kA / (jnp.linalg.norm(kA, axis=-1, keepdims=True) + 1e-6)
    kB = kB / (jnp.linalg.norm(kB, axis=-1, keepdims=True) + 1e-6)

    W_in = random.normal(keys[2], (n_experts, d_model)) * 0.1
    W_out = random.normal(keys[3], (n_experts, d_model)) * 0.1

    return LevelState(
        workspace=jnp.zeros(d_model),
        keys_A=kA, keys_B=kB,
        W_in=W_in, W_out=W_out,
        precision_history=jnp.ones(10) * 0.5
    )

def init(key, config):
    level_keys = random.split(key, config.n_levels)
    levels = []

    for i, level_key in enumerate(level_keys):
        d_model = config.level_sizes[i]
        n_experts = config.n_experts // (2 ** i)
        n_keys = max(4, config.n_keys // (2 ** i))
        levels.append(init_level(level_key, d_model, n_experts, n_keys))

    return State(
        levels=levels,
        arousal=0.1,
        prediction_history=jnp.zeros(10)
    )

print("Testing v16 init...")
config = Config(n_symbols=8)
key = jax.random.PRNGKey(42)
state = init(key, config)
print("v16 init successful!")
print(f"Number of levels: {len(state.levels)}")
print(f"Level 0 workspace shape: {state.levels[0].workspace.shape}")
print(f"Level 0 W_in shape: {state.levels[0].W_in.shape}")