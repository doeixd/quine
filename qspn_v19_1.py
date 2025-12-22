# ============================================================
# QSPN v19.1 — Temporal Abstraction Predictive State Network
# ============================================================
# Based on v18 core. 
# Level 1 updates every k steps and predicts Level 0 state changes.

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
    n_context: int = 0

class Config(NamedTuple):
    level_0: LevelConfig
    level_1: LevelConfig
    temporal_window: int = 10     # k steps
    eps: float = 1e-6

# ============================================================
# STATE
# ============================================================

class LevelState(NamedTuple):
    latent: jnp.ndarray
    W_in: jnp.ndarray
    W_out: jnp.ndarray
    usage: jnp.ndarray

class State(NamedTuple):
    levels: Tuple[LevelState, LevelState]
    latent_0_old: jnp.ndarray     # latent_0 at t - k
    step_count: jnp.ndarray       # scalar int

# ============================================================
# INITIALIZATION
# ============================================================

def init_level(key, cfg: LevelConfig) -> LevelState:
    k1, k2 = random.split(key)
    return LevelState(
        latent=jnp.zeros(cfg.n_state),
        W_in=random.normal(k1, (cfg.n_experts, cfg.d_model)) * 0.1,
        # W_out predicts [symbols + next_state]
        W_out=random.normal(k2, (cfg.n_experts, cfg.n_symbols + cfg.n_state)) * 0.1,
        usage=jnp.zeros(cfg.n_experts),
    )

def init(key, cfg: Config) -> State:
    k0, k1 = random.split(key)
    l0 = init_level(k0, cfg.level_0)
    l1 = init_level(k1, cfg.level_1)

    return State(
        levels=(l0, l1),
        latent_0_old=jnp.zeros(cfg.level_0.n_state),
        step_count=jnp.array(0, dtype=jnp.int32),
    )

# ============================================================
# CORE OPS
# ============================================================

def select_experts(query, W_in, k):
    scores = W_in @ query
    top_scores, idx = lax.top_k(scores, k)
    gates = jax.nn.softmax(top_scores)
    return idx, gates

def forward_level(
    state: LevelState,
    inp: jnp.ndarray,
    context: jnp.ndarray,
    cfg: LevelConfig,
    eps: float,
):
    query = jnp.concatenate([inp, state.latent, context])
    query = query / (jnp.linalg.norm(query) + eps)

    idx, gates = select_experts(query, state.W_in, cfg.active_k)
    Wout = jnp.take(state.W_out, idx, axis=0)

    pred = jnp.sum(gates[:, None] * Wout, axis=0)
    pred_sym = pred[:cfg.n_symbols]
    pred_lat = pred[cfg.n_symbols:]

    return pred_sym, pred_lat, idx, gates, query

def update_level(
    state: LevelState,
    inp: jnp.ndarray,
    context: jnp.ndarray,
    target_sym: jnp.ndarray,
    target_lat: jnp.ndarray,
    cfg: LevelConfig,
    eps: float,
):
    """Generic level update (like v18)"""
    pred_sym, pred_lat, idx, gates, query = forward_level(state, inp, context, cfg, eps)

    # v18 error style corrected: (Target - Prediction) for both
    err_sym = target_sym - pred_sym
    err_lat = target_lat - pred_lat
    
    # Actually, let's be more principled: 
    # For Level 0: target_sym is actual symbol, target_lat is state.latent (to preserve/predict next)
    # For Level 1: target_sym is delta_latent, target_lat is state.latent
    
    error = jnp.concatenate([err_sym, err_lat])

    lr = jnp.where(
        state.usage[idx] > cfg.usage_threshold,
        cfg.lr_slow,
        cfg.lr_fast,
    )

    dW_out = lr[:, None] * gates[:, None] * error[None, :].astype(jnp.float32)
    dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

    W_out = state.W_out.at[idx].add(dW_out)
    W_in = state.W_in.at[idx].add(dW_in)
    usage = state.usage.at[idx].add(gates)

    # State evolution (v18 style)
    # next_latent = decay * current + (1-decay) * predicted
    latent = cfg.state_decay * state.latent + (1 - cfg.state_decay) * pred_lat
    latent = jnp.tanh(latent)

    loss = jnp.mean(err_sym ** 2)

    return LevelState(latent=latent, W_in=W_in, W_out=W_out, usage=usage), loss, pred_sym

# ============================================================
# STEP
# ============================================================

@partial(jit, static_argnums=(3,))
def step(
    state: State,
    inp: jnp.ndarray,
    target: jnp.ndarray,
    cfg: Config,
):
    # --------------------------------------------------------
    # Level 0 Update (Every Step)
    # --------------------------------------------------------
    # Level 0 receives context from Level 1
    l0_state, l0_loss, _ = update_level(
        state.levels[0],
        inp,
        state.levels[1].latent, # Top-down context
        target,
        state.levels[0].latent, # target_lat = current_latent (v18 style)
        cfg.level_0,
        cfg.eps
    )

    # --------------------------------------------------------
    # Level 1 Update (Every K Steps)
    # --------------------------------------------------------
    def update_l1(s):
        # target_sym for Level 1 is the change in Level 0 latent state
        # Note: we use the NEW l0_state.latent vs OLD state.latent_0_old
        delta_latent = l0_state.latent - s.latent_0_old
        
        # input for Level 1 is the OLD Level 0 latent state
        # so it learns: given state X, after k steps it will be X + Delta
        
        # Level 1 has no context (or could have Level 2 context)
        l1_context = jnp.zeros(cfg.level_1.n_context)
        
        l1_state, l1_loss, _ = update_level(
            s.levels[1],
            s.latent_0_old,
            l1_context,
            delta_latent,
            s.levels[1].latent, # target_lat = current_latent
            cfg.level_1,
            cfg.eps
        )
        return (l1_state, l1_loss, l0_state.latent)

    def skip_l1(s):
        return (s.levels[1], 0.0, s.latent_0_old)

    is_window = (state.step_count % cfg.temporal_window) == 0
    l1_new_state, l1_loss, latent_0_old_new = lax.cond(
        is_window,
        update_l1,
        skip_l1,
        state
    )

    new_state = State(
        levels=(l0_state, l1_new_state),
        latent_0_old=latent_0_old_new,
        step_count=state.step_count + 1
    )

    return new_state, l0_loss + l1_loss

# ============================================================
# PREDICT
# ============================================================

def predict(
    state: State,
    inp: jnp.ndarray,
    cfg: Config,
):
    # Standard forward through Level 0 with Level 1 context
    pred, _, _, _, _ = forward_level(
        state.levels[0], 
        inp, 
        state.levels[1].latent, 
        cfg.level_0, 
        cfg.eps
    )
    return pred
