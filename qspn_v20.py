# ============================================================
# QSPN v20 — Recurrent Brain Hierarchy (Feedback)
# ============================================================
# Based on v19.1. 
# Level 1 provides top-down feedback context to Level 0.
# Level 0 is context-dependent: Q = [Input + Memory + Strategy]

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
    n_context: int      # Size of top-down signal
    d_model: int        # n_symbols + n_state + n_context
    n_experts: int
    active_k: int
    lr_fast: float
    lr_slow: float
    state_decay: float
    usage_threshold: float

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
    context: jnp.ndarray,    # Top-down signal
    cfg: LevelConfig,
    eps: float,
):
    # 1. Normalize parts individually
    inp_norm = inp / (jnp.linalg.norm(inp) + eps)
    lat_norm = state.latent # already tanh bounded, roughly normalized
    
    # 2. Check if context exists (it's empty for L1)
    def with_context():
        # Normalize context to ensure it has equal "voting power" 
        # to the input in the dot product
        ctx_norm = context / (jnp.linalg.norm(context) + eps)
        # Multiply context by a "forcing factor" (2.0)
        return ctx_norm * 2.0 
        
    def without_context():
        return context
        
    ctx_norm = lax.cond(context.size > 0, with_context, without_context)

    # 3. Concatenate AFTER normalization
    query = jnp.concatenate([inp_norm, lat_norm, ctx_norm], axis=0)
    
    # 4. Final re-norm keeps math safe for dot products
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
    # Pass context to forward
    pred_sym, pred_lat, idx, gates, query = forward_level(state, inp, context, cfg, eps)

    err_sym = target_sym - pred_sym
    err_lat = target_lat - pred_lat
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

    # State evolution
    latent = cfg.state_decay * state.latent + (1 - cfg.state_decay) * pred_lat
    latent = jnp.tanh(latent)

    loss = jnp.mean(err_sym ** 2)

    return LevelState(latent=latent, W_in=W_in, W_out=W_out, usage=usage), loss, pred_sym

# ============================================================
# STEP
# ============================================================

@partial(jit, static_argnums=(3,))
def step(state: State, inp: jnp.ndarray, target: jnp.ndarray, cfg: Config):
    
    # 1. EXTRACT CONTEXT
    # The context for L0 is the current latent state of L1
    top_down_context = state.levels[1].latent
    
    # 2. UPDATE LEVEL 0 (With Context)
    l0_state, l0_loss, _ = update_level(
        state.levels[0],
        inp,
        top_down_context,
        target,
        state.levels[0].latent,
        cfg.level_0,
        cfg.eps
    )

    # 3. UPDATE LEVEL 1 (Conditional)
    # Note: L1 typically receives NO top-down context (empty array)
    empty_context = jnp.zeros(cfg.level_1.n_context)

    def update_l1(s):
        delta_latent = l0_state.latent - s.latent_0_old
        l1_state, l1_loss, _ = update_level(
            s.levels[1],
            s.latent_0_old,
            empty_context,
            delta_latent,
            s.levels[1].latent,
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

def predict(state: State, inp: jnp.ndarray, cfg: Config):
    # 1. Get Context
    top_down_context = state.levels[1].latent
    
    # 2. Forward L0
    pred, _, _, _, _ = forward_level(
        state.levels[0], 
        inp, 
        top_down_context, 
        cfg.level_0, 
        cfg.eps
    )
    
    return pred
