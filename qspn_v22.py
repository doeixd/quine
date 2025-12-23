# ============================================================
# QSPN v22 - Hybrid Temporal-Expert Architecture (Phase 2)
# ============================================================
# Combines v18's sparse expert selection with v2's temporal memory
#
# Key innovations:
# - ROUTING: Identical to v18 (no temporal context in query)
# - PREDICTION: Per-expert temporal weights (W_temporal)
# - Separation of concerns: spatial routing + temporal prediction
#
# Architecture:
#   Input [t]
#      ↓
#   Query = [Input[t], Latent[t]]  ← Same as v18!
#      ↓
#   Expert Selection (top-k)  ← Same as v18!
#      ↓
#   Standard Prediction + Temporal Prediction
#      ↓
#   Prediction[t] = W_out + W_temporal @ prev_latent
#      ↓
#   Next Latent[t+1]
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
    Static configuration for QSPN v22 Phase 2.

    All fields must be JAX-static if used under jit.
    """
    # Symbol/output dimensionality
    n_symbols: int = 8

    # Persistent latent state dimensionality
    n_state: int = 8

    # Model input dimension = n_symbols + n_state
    # SAME as v18: No temporal context in routing
    d_model: int = 16

    # Sparse expert pool
    n_experts: int = 128
    active_k: int = 8           # number of active experts per step

    # Learning rates
    lr_fast: float = 0.10       # discovery
    lr_slow: float = 0.02       # consolidation
    lr_temporal: float = 0.08   # temporal weight learning (67% of lr_fast, like v2)

    # State update
    state_decay: float = 0.9    # inertia of latent state

    # Consolidation threshold
    usage_threshold: float = 5.0

    # Temporal contribution scaling
    temporal_scale: float = 0.5  # How much temporal prediction contributes

    # Numerical safety
    eps: float = 1e-6


# ============================================================
# MODEL STATE
# ============================================================

class State(NamedTuple):
    """
    Full mutable state of v22 Phase 2 with per-expert temporal memory.

    All fields are immutable JAX arrays; updates create new State.
    """
    # Persistent latent state (symbolic memory)
    latent: jnp.ndarray              # [n_state] - current state

    # Previous latent state (temporal context)
    prev_latent: jnp.ndarray         # [n_state] - state at t-1

    # Expert input projections (ROUTING - no temporal)
    W_in: jnp.ndarray                # [n_experts, d_model] where d_model = n_symbols + n_state

    # Expert output projections (symbols + next-state)
    W_out: jnp.ndarray               # [n_experts, n_symbols + n_state]

    # NEW Phase 2: Per-expert temporal weights (PREDICTION)
    W_temporal: jnp.ndarray          # [n_experts, n_state, n_state]
                                     # Each expert learns: prev_latent → latent_contribution

    # Usage accumulator for consolidation
    usage: jnp.ndarray               # [n_experts]


# ============================================================
# INITIALIZATION
# ============================================================

def init(key: jax.random.KeyArray, cfg: Config) -> State:
    """
    Initialize QSPN v22 Phase 2 state.

    We use small Gaussian weights to avoid early saturation.
    """
    k1, k2, k3 = random.split(key, 3)

    return State(
        latent=jnp.zeros((cfg.n_state,), dtype=jnp.float32),

        prev_latent=jnp.zeros((cfg.n_state,), dtype=jnp.float32),

        # W_in: Same as v18 (d_model = n_symbols + n_state, no temporal)
        W_in=random.normal(
            k1, (cfg.n_experts, cfg.d_model), dtype=jnp.float32
        ) * 0.1,

        W_out=random.normal(
            k2, (cfg.n_experts, cfg.n_symbols + cfg.n_state), dtype=jnp.float32
        ) * 0.1,

        # NEW Phase 2: Per-expert temporal weights
        W_temporal=random.normal(
            k3, (cfg.n_experts, cfg.n_state, cfg.n_state), dtype=jnp.float32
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
    Forward predictive step with separated routing and temporal prediction.

    This function is PURE:
    - no mutation
    - no learning
    - safe to call under jit or vmap

    KEY Phase 2 design:
    - ROUTING: Uses [inp, latent] only (SAME as v18)
    - PREDICTION: Combines W_out + W_temporal predictions

    Returns:
        pred_symbols : predicted output symbols
        pred_latent  : predicted next latent state
        idx          : active expert indices
        gates        : expert mixture weights
        query        : normalized model input
    """
    # --------------------------------------------------------
    # Build SPATIAL query = [symbols | latent] - SAME AS v18
    # NO prev_latent in routing!
    # --------------------------------------------------------
    query = jnp.concatenate([
        inp,           # Current input [n_symbols]
        state.latent,  # Current state [n_state]
    ], axis=0)  # Total: [d_model=16]

    # Normalize for stability and scale-invariance
    norm = jnp.linalg.norm(query)
    query = query / (norm + cfg.eps)

    # --------------------------------------------------------
    # Sparse expert selection - IDENTICAL to v18
    # --------------------------------------------------------
    idx, gates = select_experts(query, state.W_in, cfg.active_k)

    # --------------------------------------------------------
    # Standard prediction (spatial)
    # --------------------------------------------------------
    Wout = jnp.take(state.W_out, idx, axis=0)    # [k, n_symbols+n_state]
    pred_standard = jnp.sum(gates[:, None] * Wout, axis=0)

    # --------------------------------------------------------
    # NEW Phase 2: Temporal prediction (per-expert)
    # Each active expert computes: W_temporal[i] @ prev_latent
    # --------------------------------------------------------
    W_temp = jnp.take(state.W_temporal, idx, axis=0)  # [k, n_state, n_state]

    # Per-expert temporal contributions
    # Using vmap for efficiency: each expert's W_temporal @ prev_latent
    temporal_contribs = jax.vmap(
        lambda W: W @ state.prev_latent
    )(W_temp)  # [k, n_state]

    # Mix temporal contributions from active experts
    pred_temporal = jnp.sum(gates[:, None] * temporal_contribs, axis=0)  # [n_state]

    # --------------------------------------------------------
    # Combine predictions
    # --------------------------------------------------------
    pred_symbols = pred_standard[:cfg.n_symbols]
    pred_latent = (
        pred_standard[cfg.n_symbols:] +                    # Spatial prediction
        cfg.temporal_scale * pred_temporal                 # Temporal prediction (scaled)
    )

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
    Single learning step with temporal state tracking and learning.

    Order is CRITICAL:
        1. Save prev_latent (BEFORE forward)
        2. Predict (using both spatial and temporal)
        3. Compute error
        4. Update W_in, W_out (spatial experts)
        5. Update W_temporal (temporal learning) - NEW Phase 2
        6. Commit next latent state
        7. Update prev_latent to old latent

    Returns:
        new_state
        scalar loss (MSE on symbols)
    """
    # --------------------------------------------------------
    # Save previous latent state BEFORE processing
    # --------------------------------------------------------
    new_prev_latent = state.latent  # This becomes prev_latent for NEXT step

    # --------------------------------------------------------
    # Forward prediction (spatial routing + temporal prediction)
    # --------------------------------------------------------
    pred_sym, pred_lat, idx, gates, query = forward(state, inp, cfg)

    # --------------------------------------------------------
    # Errors (global, unmasked)
    # --------------------------------------------------------
    err_symbols = target - pred_sym
    err_latent = pred_lat - state.latent

    error = jnp.concatenate([err_symbols, err_latent], axis=0)

    # --------------------------------------------------------
    # Usage-based consolidation (same as v18)
    # --------------------------------------------------------
    lr = jnp.where(
        state.usage[idx] > cfg.usage_threshold,
        cfg.lr_slow,
        cfg.lr_fast,
    )

    # --------------------------------------------------------
    # Hebbian-style updates for spatial experts (same as v18)
    # --------------------------------------------------------
    dW_out = lr[:, None] * gates[:, None] * error[None, :]
    dW_in = lr[:, None] * gates[:, None] * (query[None, :] - state.W_in[idx])

    new_W_out = state.W_out.at[idx].add(dW_out)
    new_W_in = state.W_in.at[idx].add(dW_in)

    # --------------------------------------------------------
    # NEW Phase 2: Hebbian temporal learning
    # Each expert learns: "when prev_latent=X, contribute Y to next latent"
    # Update rule: ΔW_temporal = lr * gate * outer(err_latent, prev_latent)
    # This is the standard Hebbian rule for associative memory
    # --------------------------------------------------------
    # Outer product for each active expert: err_latent ⊗ prev_latent
    # Shape: [k, n_state, n_state]
    temporal_grad = jnp.einsum(
        'i,j->ij',
        err_latent,
        state.prev_latent
    )  # [n_state, n_state]

    # Scale by learning rate and gating for each expert
    # Shape: [k, n_state, n_state]
    dW_temporal = (
        lr[:, None, None] *           # Per-expert learning rate [k, 1, 1]
        gates[:, None, None] *        # Gating by activation [k, 1, 1]
        temporal_grad[None, :, :] *   # Gradient [1, n_state, n_state]
        cfg.lr_temporal               # Global temporal learning rate
    )

    new_W_temporal = state.W_temporal.at[idx].add(dW_temporal)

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
    # Assemble new state with all updates
    # --------------------------------------------------------
    new_state = State(
        latent=next_latent,
        prev_latent=new_prev_latent,  # OLD latent becomes prev
        W_in=new_W_in,
        W_out=new_W_out,
        W_temporal=new_W_temporal,    # NEW Phase 2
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
