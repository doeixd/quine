# ============================================================
# QSPN v21 — Gated Hierarchical Hebbian Network
# ============================================================
# Improvements over v19.1:
# 1. Independent Normalization (Fixes Signal Washout)
# 2. Context Scaling (Forces Top-Down Attention)
# 3. Refractory Selection (Prevents Expert Domination)
# 4. Error-Modulated Plasticity (Learns on Surprise)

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
    n_context: int      # Size of signal from level above
    
    n_experts: int
    active_k: int
    
    # Dimensions
    d_model: int        # Will be calc'd automatically, but kept for struct
    
    # Dynamics
    lr_base: float      # Base learning rate
    state_decay: float
    usage_threshold: float
    
    # New Mechanisms
    context_scale: float = 2.0      # Multiplier for top-down signal strength
    usage_penalty: float = 0.001    # Subtracted from score to encourage exploration
    error_sensitivity: float = 2.0  # Scales LR based on surprise

class Config(NamedTuple):
    level_0: LevelConfig
    level_1: LevelConfig
    temporal_window: int = 10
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
    latent_0_old: jnp.ndarray
    step_count: jnp.ndarray

# ============================================================
# INITIALIZATION
# ============================================================

def init_level(key, cfg: LevelConfig) -> LevelState:
    k1, k2 = random.split(key)
    
    # Calculate total input dimension for experts
    # Input + Latent + Context
    dim_in = cfg.n_symbols + cfg.n_state + cfg.n_context
    
    # Output dimension: Symbols + Next_State
    dim_out = cfg.n_symbols + cfg.n_state

    return LevelState(
        latent=jnp.zeros(cfg.n_state),
        W_in=random.normal(k1, (cfg.n_experts, dim_in)) * 0.05,
        W_out=random.normal(k2, (cfg.n_experts, dim_out)) * 0.05,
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

def select_experts(query, W_in, usage, k, penalty):
    """
    Select experts by Dot Product, penalized by Usage (Refractory Period).
    This forces the network to use its full capacity.
    """
    # 1. Similarity Score
    scores = W_in @ query
    
    # 2. Refractory Penalty
    # If usage is high, reduce score slightly.
    # This prevents "Greedy" experts from starving new ones.
    penalized_scores = scores - (usage * penalty)
    
    # 3. Selection
    top_scores, idx = lax.top_k(penalized_scores, k)
    
    # 4. Gating (Softmax on un-penalized scores for accuracy)
    # We use the raw scores for gating so the mixture is accurate
    raw_top_scores = jnp.take(scores, idx)
    gates = jax.nn.softmax(raw_top_scores)
    
    return idx, gates

def normalize_part(x, eps):
    """Normalize a vector to unit length, handling zeros safely."""
    norm = jnp.linalg.norm(x)
    return x / (norm + eps)

def forward_level(
    state: LevelState,
    inp: jnp.ndarray,
    context: jnp.ndarray,
    cfg: LevelConfig,
    eps: float,
):
    # --------------------------------------------------------
    # 1. INDEPENDENT NORMALIZATION (Critical Fix)
    # --------------------------------------------------------
    # Instead of concatenating then normalizing (which washes out context),
    # we normalize each component separately.
    
    inp_n = normalize_part(inp, eps)
    lat_n = normalize_part(state.latent, eps)
    
    # If context exists, normalize and SCALE it
    has_ctx = cfg.n_context > 0
    ctx_n = normalize_part(context, eps) * cfg.context_scale
    
    # Concatenate (handle case where context is empty/unused)
    if has_ctx:
        query = jnp.concatenate([inp_n, lat_n, ctx_n])
    else:
        # For Level 1 (no context), just use inputs
        query = jnp.concatenate([inp_n, lat_n])

    # --------------------------------------------------------
    # 2. SELECTION
    # --------------------------------------------------------
    idx, gates = select_experts(
        query, 
        state.W_in, 
        state.usage, 
        cfg.active_k, 
        cfg.usage_penalty
    )

    # --------------------------------------------------------
    # 3. PREDICTION
    # --------------------------------------------------------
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
    # Forward
    pred_sym, pred_lat, idx, gates, query = forward_level(state, inp, context, cfg, eps)

    # Errors
    err_sym = target_sym - pred_sym
    err_lat = target_lat - pred_lat
    error = jnp.concatenate([err_sym, err_lat])
    
    # Scalar error magnitude for modulation
    mse = jnp.mean(error**2)

    # --------------------------------------------------------
    # 4. ERROR-MODULATED PLASTICITY
    # --------------------------------------------------------
    # Dynamic learning rate:
    # If error is high -> Learn fast (Surprise!)
    # If error is low  -> Learn slow (Convergence)
    # We clip it to be safe.
    
    # usage_factor: Lowers LR for mature experts (Consolidation)
    usage_factor = 1.0 / (1.0 + state.usage[idx] * 0.1)
    
    # surprise_factor: Increases LR if error is high
    surprise_factor = jnp.tanh(mse * cfg.error_sensitivity) + 0.1
    
    lr = cfg.lr_base * usage_factor * surprise_factor

    # Hebbian Updates
    dW_out = lr[:, None] * gates[:, None] * error[None, :]
    dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

    W_out = state.W_out.at[idx].add(dW_out)
    W_in = state.W_in.at[idx].add(dW_in)
    
    # Update usage
    usage = state.usage.at[idx].add(gates)

    # State Evolution (Standard EMA + Tanh)
    latent = cfg.state_decay * state.latent + (1 - cfg.state_decay) * pred_lat
    latent = jnp.tanh(latent)

    return LevelState(latent=latent, W_in=W_in, W_out=W_out, usage=usage), mse, pred_sym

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
    # Update Level 0 (Fast)
    # --------------------------------------------------------
    # Context comes from Level 1 Latent
    l0_state, l0_loss, _ = update_level(
        state.levels[0],
        inp,
        state.levels[1].latent,    # <--- Top-Down Signal
        target,
        state.levels[0].latent,    # Target for latent is to stay stable/predict self
        cfg.level_0,
        cfg.eps
    )

    # --------------------------------------------------------
    # Update Level 1 (Slow)
    # --------------------------------------------------------
    def update_l1(s):
        # L1 Input: Old L0 State
        # L1 Target: Delta (Movement) of L0 State
        delta_latent = l0_state.latent - s.latent_0_old
        
        # Level 1 has no context from above (unless we add L2)
        empty_ctx = jnp.array([]) 
        
        l1_state, l1_loss, _ = update_level(
            s.levels[1],
            s.latent_0_old,
            empty_ctx,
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
        is_window, update_l1, skip_l1, state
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
    pred, _, _, _, _ = forward_level(
        state.levels[0], 
        inp, 
        state.levels[1].latent, 
        cfg.level_0, 
        cfg.eps
    )
    return pred