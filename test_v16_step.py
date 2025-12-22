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
    base_pred_precision: float = 1.0
    base_sense_precision: float = 1.0
    arousal_precision_boost: float = 3.0
    n_hypotheses: int = 4
    competition_temp: float = 0.1
    settling_steps: int = 6
    settling_rate: float = 0.3
    base_lr: float = 0.05
    arousal_lr_boost: float = 5.0
    tie_threshold: float = 0.01
    arousal_decay: float = 0.9
    arousal_gain: float = 0.5
    arousal_clip: Tuple[float, float] = (0.01, 2.0)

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

# Simplified step function for testing
def step(state, input_vec, target_vec, key, config):
    # Just do a simple forward pass for testing
    sensory = jnp.zeros(config.level_sizes[0])
    sensory = sensory.at[:config.n_symbols].set(input_vec)

    # Simple prediction from bottom level
    level = state.levels[0]
    pred, _, _ = forward_level(level, config, 0)
    output_pred = pred[config.n_symbols:2*config.n_symbols]

    # Dummy learning - just return same state
    return state, jnp.mean((output_pred - target_vec)**2)

def select_experts(query, keys_A, keys_B, n_keys, active_k):
    sub_dim = query.shape[0] // 2
    q_A, q_B = query[:sub_dim], query[sub_dim:]

    scores_A = keys_A @ q_A
    scores_B = keys_B @ q_B

    k_cand = min(8, n_keys)
    from jax import lax
    top_A, idx_A = lax.top_k(scores_A, k_cand)
    top_B, idx_B = lax.top_k(scores_B, k_cand)

    combined = top_A[:, None] + top_B[None, :]
    flat_scores = combined.reshape(-1)
    top_scores, flat_idx = lax.top_k(flat_scores, active_k)

    row = flat_idx // k_cand
    col = flat_idx % k_cand
    expert_ids = idx_A[row] * n_keys + idx_B[col]
    gates = jax.nn.softmax(top_scores)

    return expert_ids, gates

def forward_level(level, config, level_idx):
    expert_ids, gates = select_experts(
        level.workspace,
        level.keys_A, level.keys_B,
        level.keys_A.shape[0], config.active_k
    )

    W_in = jnp.take(level.W_in, expert_ids, axis=0)
    W_out = jnp.take(level.W_out, expert_ids, axis=0)

    activations = jnp.sum(W_in * level.workspace[None, :], axis=1)
    activations = jax.nn.relu(activations)

    weighted_acts = gates * activations
    prediction = jnp.sum(weighted_acts[:, None] * W_out, axis=0)

    return prediction, expert_ids, gates

print("Testing v16 step...")
config = Config(n_symbols=8)
key = jax.random.PRNGKey(42)
state = init(key, config)
print("Init done")

inp = jax.nn.one_hot(0, 8)
tgt = jax.nn.one_hot(1, 8)
key2 = jax.random.split(key)[0]

new_state, err = step(state, inp, tgt, key2, config)
print("Step successful!")
print(f"Error: {err:.4f}")