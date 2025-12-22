# ============================================================
# QSPN v19 — Hierarchical Predictive State Network
# ============================================================

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from functools import partial
from typing import NamedTuple, Tuple

# ============================================================
# CONFIG
# ============================================================

class LevelConfig(NamedTuple):
    n_symbols: int
    n_state: int
    d_model: int
    n_experts: int
    active_k: int
    lr_fast: float
    lr_slow: float
    state_decay: float
    usage_threshold: float


class Config(NamedTuple):
    levels: Tuple[LevelConfig, ...]   # bottom → top
    eps: float = 1e-6

    # Arousal / precision
    arousal_min: float = 0.5
    arousal_max: float = 2.0
    arousal_lr: float = 0.01

    # Pruning
    usage_decay: float = 0.999
    prune_threshold: float = 0.01


# ============================================================
# STATE
# ============================================================

class LevelState(NamedTuple):
    latent: jnp.ndarray
    W_in: jnp.ndarray
    W_out: jnp.ndarray
    usage: jnp.ndarray


class State(NamedTuple):
    levels: Tuple[LevelState, ...]
    arousal: jnp.ndarray          # scalar
    self_trust: jnp.ndarray       # scalar


# ============================================================
# INITIALIZATION
# ============================================================

def init_level(key, cfg: LevelConfig) -> LevelState:
    k1, k2 = random.split(key)
    return LevelState(
        latent=jnp.zeros(cfg.n_state),
        W_in=random.normal(k1, (cfg.n_experts, cfg.d_model)) * 0.1,
        W_out=random.normal(k2, (cfg.n_experts, cfg.n_symbols + cfg.n_state)) * 0.1,
        usage=jnp.zeros(cfg.n_experts),
    )


def init(key, cfg: Config) -> State:
    keys = random.split(key, len(cfg.levels))
    levels = tuple(init_level(k, c) for k, c in zip(keys, cfg.levels))

    return State(
        levels=levels,
        arousal=jnp.array(1.0),
        self_trust=jnp.array(0.5),
    )


# ============================================================
# CORE OPS (shared)
# ============================================================

def select_experts(query, W_in, k):
    scores = W_in @ query
    top_scores, idx = lax.top_k(scores, k)
    gates = jax.nn.softmax(top_scores)
    return idx, gates


def forward_level(
    state: LevelState,
    inp: jnp.ndarray,
    cfg: LevelConfig,
    eps: float,
):
    query = jnp.concatenate([inp, state.latent])
    query = query / (jnp.linalg.norm(query) + eps)

    idx, gates = select_experts(query, state.W_in, cfg.active_k)
    Wout = jnp.take(state.W_out, idx, axis=0)

    pred = jnp.sum(gates[:, None] * Wout, axis=0)
    pred_sym = pred[:cfg.n_symbols]
    pred_lat = pred[cfg.n_symbols:]

    return pred_sym, pred_lat, idx, gates, query


# ============================================================
# SINGLE LEVEL UPDATE
# ============================================================

def step_level(
    state: LevelState,
    inp: jnp.ndarray,
    target: jnp.ndarray,
    arousal: jnp.ndarray,
    cfg: LevelConfig,
    eps: float,
):
    pred_sym, pred_lat, idx, gates, query = forward_level(state, inp, cfg, eps)

    err_sym = target - pred_sym
    err_lat = pred_lat - state.latent
    error = jnp.concatenate([err_sym, err_lat])

    error = arousal * error   # precision modulation (bounded)

    lr = jnp.where(
        state.usage[idx] > cfg.usage_threshold,
        cfg.lr_slow,
        cfg.lr_fast,
    )

    dW_out = lr[:, None] * gates[:, None] * error[None, :]
    dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

    W_out = state.W_out.at[idx].add(dW_out)
    W_in = state.W_in.at[idx].add(dW_in)
    usage = state.usage.at[idx].add(gates)

    latent = cfg.state_decay * state.latent + (1 - cfg.state_decay) * pred_lat
    latent = jnp.tanh(latent)

    loss = jnp.mean(err_sym ** 2)

    return (
        LevelState(latent=latent, W_in=W_in, W_out=W_out, usage=usage),
        loss,
        pred_sym,
    )


# ============================================================
# FULL HIERARCHICAL STEP
# ============================================================

@partial(jit, static_argnums=(3,))
def step(
    state: State,
    inp: jnp.ndarray,
    target: jnp.ndarray,
    cfg: Config,
):
    new_levels = []
    total_loss = 0.0

    level_input = inp
    arousal = state.arousal

    # -------------------------------
    # Bottom-up predictive updates
    # -------------------------------
    for lvl_state, lvl_cfg in zip(state.levels, cfg.levels):
        lvl_state, loss, pred = step_level(
            lvl_state,
            level_input,
            target if lvl_cfg is cfg.levels[0] else level_input,
            arousal,
            lvl_cfg,
            cfg.eps,
        )
        new_levels.append(lvl_state)
        level_input = pred
        total_loss += loss

    # -------------------------------
    # Self-trust & arousal update
    # -------------------------------
    trust = jnp.clip(1.0 - total_loss, 0.0, 1.0)
    arousal = jnp.clip(
        state.arousal + cfg.arousal_lr * (1.0 - trust),
        cfg.arousal_min,
        cfg.arousal_max,
    )

    # -------------------------------
    # Usage decay & pruning
    # -------------------------------
    pruned_levels = []
    for lvl, lvl_cfg in zip(new_levels, cfg.levels):
        usage = lvl.usage * cfg.usage_decay
        mask = usage > cfg.prune_threshold

        W_in = lvl.W_in * mask[:, None]
        W_out = lvl.W_out * mask[:, None]

        pruned_levels.append(
            LevelState(
                latent=lvl.latent,
                W_in=W_in,
                W_out=W_out,
                usage=usage,
            )
        )

    return (
        State(
            levels=tuple(pruned_levels),
            arousal=arousal,
            self_trust=trust,
        ),
        total_loss,
    )


# ============================================================
# INFERENCE (HALLUCINATION ENABLED)
# ============================================================

def predict(
    state: State,
    inp: jnp.ndarray,
    cfg: Config,
    hallucinate: bool = False,
):
    x = inp
    for lvl_state, lvl_cfg in zip(state.levels, cfg.levels):
        pred, _, _, _, _ = forward_level(
            lvl_state, x, lvl_cfg, cfg.eps
        )
        x = pred

    if hallucinate:
        noise = random.normal(random.PRNGKey(0), x.shape) * 0.05
        x = x + noise

    return x
