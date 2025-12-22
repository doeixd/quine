# ============================================================
# QSPN-Lite v18
# A sparse, non-gradient predictive state machine
# ============================================================

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from functools import partial
from typing import NamedTuple

# ============================================================
# CONFIGURATION
# ============================================================

class Config(NamedTuple):
    """
    Static configuration for QSPN-Lite.

    All fields must be JAX-static if used under jit.
    """
    # Symbol/output dimensionality
    n_symbols: int = 8

    # Persistent latent state dimensionality
    n_state: int = 8

    # Model input dimension = n_symbols + n_state
    d_model: int = 16

    # Sparse expert pool
    n_experts: int = 128
    active_k: int = 8           # number of active experts per step

    # Learning rates
    lr_fast: float = 0.10       # discovery
    lr_slow: float = 0.02       # consolidation

    # State update
    state_decay: float = 0.9    # inertia of latent state

    # Consolidation threshold
    usage_threshold: float = 5.0

    # Numerical safety
    eps: float = 1e-6


# ============================================================
# MODEL STATE
# ============================================================

class State(NamedTuple):
    """
    Full mutable state of the model.

    All fields are immutable JAX arrays; updates create new State.
    """
    # Persistent latent state (symbolic memory)
    latent: jnp.ndarray              # [n_state]

    # Expert input projections
    W_in: jnp.ndarray                # [n_experts, d_model]

    # Expert output projections (symbols + next-state)
    W_out: jnp.ndarray               # [n_experts, n_symbols + n_state]

    # Usage accumulator for consolidation
    usage: jnp.ndarray               # [n_experts]


# ============================================================
# INITIALIZATION
# ============================================================

def init(key: jax.random.KeyArray, cfg: Config) -> State:
    """
    Initialize QSPN-Lite state.

    We use small Gaussian weights to avoid early saturation.
    """
    k1, k2 = random.split(key)

    return State(
        latent=jnp.zeros((cfg.n_state,), dtype=jnp.float32),

        W_in=random.normal(
            k1, (cfg.n_experts, cfg.d_model), dtype=jnp.float32
        ) * 0.1,

        W_out=random.normal(
            k2, (cfg.n_experts, cfg.n_symbols + cfg.n_state), dtype=jnp.float32
        ) * 0.1,

        usage=jnp.zeros((cfg.n_experts,), dtype=jnp.float32),
    )


# ============================================================
# EXPERT SELECTION
# ============================================================

def select_experts(
    query: jnp.ndarray,
    W_in: jnp.ndarray,
    k: int,
):
    """
    Select top-k experts by dot-product similarity.

    Returns:
        idx   : indices of selected experts [k]
        gates : normalized mixture weights [k]
    """
    # Similarity scores
    scores = W_in @ query                    # [n_experts]

    # Sparse competition
    top_scores, idx = lax.top_k(scores, k)   # both [k]

    # Soft competition among winners
    gates = jax.nn.softmax(top_scores)

    return idx, gates


# ============================================================
# FORWARD PASS (PURE, NO LEARNING)
# ============================================================

def forward(
    state: State,
    inp: jnp.ndarray,
    cfg: Config,
):
    """
    Forward predictive step.

    This function is PURE:
    - no mutation
    - no learning
    - safe to call under jit or vmap

    Returns:
        pred_symbols : predicted output symbols
        pred_latent  : predicted next latent state
        idx          : active expert indices
        gates        : expert mixture weights
        query        : normalized model input
    """
    # --------------------------------------------------------
    # Build model input = [symbols | latent_state]
    # --------------------------------------------------------
    query = jnp.concatenate([inp, state.latent], axis=0)

    # Normalize for stability and scale-invariance
    norm = jnp.linalg.norm(query)
    query = query / (norm + cfg.eps)

    # --------------------------------------------------------
    # Sparse expert selection
    # --------------------------------------------------------
    idx, gates = select_experts(query, state.W_in, cfg.active_k)

    # Gather expert outputs
    Wout = jnp.take(state.W_out, idx, axis=0)    # [k, n_symbols+n_state]

    # Mixture prediction
    pred = jnp.sum(gates[:, None] * Wout, axis=0)

    # Split prediction
    pred_symbols = pred[:cfg.n_symbols]
    pred_latent = pred[cfg.n_symbols:]

    return pred_symbols, pred_latent, idx, gates, query


# ============================================================
# TRAINING STEP (PREDICT → COMMIT → LEARN)
# ============================================================

@partial(jit, static_argnums=(3,))
def step(
    state: State,
    inp: jnp.ndarray,
    target: jnp.ndarray,
    cfg: Config,
):
    """
    Single learning step.

    Order is CRITICAL:
        1. predict
        2. compute error
        3. update experts
        4. commit next latent state

    Returns:
        new_state
        scalar loss (MSE on symbols)
    """
    # --------------------------------------------------------
    # Forward prediction
    # --------------------------------------------------------
    pred_sym, pred_lat, idx, gates, query = forward(state, inp, cfg)

    # --------------------------------------------------------
    # Errors (global, unmasked)
    # --------------------------------------------------------
    err_symbols = target - pred_sym
    err_latent = pred_lat - state.latent

    error = jnp.concatenate([err_symbols, err_latent], axis=0)

    # --------------------------------------------------------
    # Usage-based consolidation
    # --------------------------------------------------------
    lr = jnp.where(
        state.usage[idx] > cfg.usage_threshold,
        cfg.lr_slow,
        cfg.lr_fast,
    )

    # --------------------------------------------------------
    # Hebbian-style updates (local credit)
    # --------------------------------------------------------
    dW_out = lr[:, None] * gates[:, None] * error[None, :]
    dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

    new_W_out = state.W_out.at[idx].add(dW_out)
    new_W_in = state.W_in.at[idx].add(dW_in)

    # Update usage statistics
    new_usage = state.usage.at[idx].add(gates)

    # --------------------------------------------------------
    # Commit next latent state (persistent memory)
    # --------------------------------------------------------
    next_latent = (
        cfg.state_decay * state.latent
        + (1.0 - cfg.state_decay) * pred_lat
    )

    # Bound state to avoid drift
    next_latent = jnp.tanh(next_latent)

    # --------------------------------------------------------
    # Assemble new state
    # --------------------------------------------------------
    new_state = State(
        latent=next_latent,
        W_in=new_W_in,
        W_out=new_W_out,
        usage=new_usage,
    )

    loss = jnp.mean(err_symbols ** 2)

    return new_state, loss


# ============================================================
# INFERENCE (NO LEARNING)
# ============================================================

def predict(
    state: State,
    inp: jnp.ndarray,
    cfg: Config,
):
    """
    Pure inference helper.

    Returns predicted symbols only.
    """
    pred, _, _, _, _ = forward(state, inp, cfg)
    return pred
