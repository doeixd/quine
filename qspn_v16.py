"""
QSPN v16: Enhanced Predictive Processing
========================================

Major improvements over v15b:
1. Precision weighting (Bayesian integration of prediction vs sensation)
2. Competing hypotheses (multiple predictions compete)
3. Relativistic learning (compare alternatives, not absolute error)
4. Enhanced arousal (modulates attention and learning)

Simplified from full hierarchical version for stability.
"""

import jax
import jax.numpy as jnp
from jax import random, lax, jit
from functools import partial
from typing import NamedTuple, Tuple
import math

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config(NamedTuple):
    # Architecture
    d_model: int = 64
    n_experts: int = 256
    n_keys: int = 16
    active_k: int = 8
    n_symbols: int = 8

    # Precision weighting
    base_pred_precision: float = 1.0
    base_sense_precision: float = 1.0
    arousal_precision_boost: float = 3.0

    # Competing hypotheses
    logit_scale: float = 20.0
    n_hypotheses: int = 2
    competition_temp: float = 1.0
    tie_threshold: float = 1e-6 # Reduced to allow early learning
    
    # Dynamics
    settling_steps: int = 2  # Reduced from 4 for performance
    settling_rate: float = 0.3

    # Learning Rates
    base_lr: float = 0.015
    arousal_lr_boost: float = 5.0
    
    # Arousal
    arousal_decay: float = 0.9
    arousal_gain: float = 0.5
    arousal_clip: Tuple[float, float] = (0.01, 2.0)

class State(NamedTuple):
    """Enhanced predictive processing state"""
    workspace: jnp.ndarray
    keys_A: jnp.ndarray
    keys_B: jnp.ndarray
    W_in: jnp.ndarray
    W_out: jnp.ndarray
    arousal: float
    prediction_history: jnp.ndarray
    precision_history: jnp.ndarray

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def init(key: jnp.ndarray, config: Config) -> State:
    """Initialize enhanced predictive processing network"""
    keys = random.split(key, 5)
    sub_dim = config.d_model // 2

    kA = random.normal(keys[0], (config.n_keys, sub_dim))
    kB = random.normal(keys[1], (config.n_keys, sub_dim))
    kA = kA / (jnp.linalg.norm(kA, axis=-1, keepdims=True) + 1e-6)
    kB = kB / (jnp.linalg.norm(kB, axis=-1, keepdims=True) + 1e-6)

    W_in = random.normal(keys[2], (config.n_experts, config.d_model)) * 0.1
    W_out = random.normal(keys[3], (config.n_experts, config.d_model)) * 0.1

    return State(
        workspace=random.normal(keys[4], (config.d_model,)) * 0.01,
        keys_A=kA, keys_B=kB,
        W_in=W_in, W_out=W_out,
        arousal=0.1,
        prediction_history=jnp.zeros(10),
        precision_history=jnp.ones(10) * 0.5
    )

def select_experts(query, keys_A, keys_B, n_keys, active_k):
    """Select active experts via product keys"""
    sub_dim = query.shape[0] // 2
    q_A, q_B = query[:sub_dim], query[sub_dim:]

    scores_A = keys_A @ q_A
    scores_B = keys_B @ q_B

    k_cand = min(int(math.sqrt(active_k * 4)), n_keys)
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

def forward(state: State, config: Config):
    """Forward pass with competing hypotheses"""
    expert_ids, gates = select_experts(
        state.workspace,
        state.keys_A, state.keys_B,
        config.n_keys, config.active_k
    )

    W_in = jnp.take(state.W_in, expert_ids, axis=0)
    W_out = jnp.take(state.W_out, expert_ids, axis=0)

    activations = jnp.sum(W_in * state.workspace[None, :], axis=1)
    activations = jax.nn.relu(activations)
    
    # Normalize to preserve signal strength
    activations = activations / (jnp.sum(activations) + 1e-6)

    weighted_acts = gates * activations
    prediction = jnp.sum(weighted_acts[:, None] * W_out, axis=0)

    return prediction, expert_ids, gates

def compute_precision(state: State, expert_ids, gates, config: Config):
    """Compute prediction precision"""
    agreement = jnp.mean(gates**2)
    recent_accuracy = jnp.mean(state.precision_history[-5:])
    return agreement * (0.5 + recent_accuracy)

def generate_hypotheses(state: State, config: Config, key: jnp.ndarray):
    """Generate competing hypotheses - vectorized for performance"""
    keys = random.split(key, config.n_hypotheses)
    
    # Generate all noise vectors at once
    noise_all = jnp.stack([random.normal(k, state.workspace.shape) * 0.1 for k in keys])
    
    # Create noisy workspaces
    noisy_workspaces = state.workspace[None, :] + noise_all
    
    # Forward pass for each (still need loop but minimized)
    hypotheses = []
    for i in range(config.n_hypotheses):
        noisy_state = state._replace(workspace=noisy_workspaces[i])
        pred, expert_ids, gates = forward(noisy_state, config)
        hypotheses.append((pred, expert_ids, gates))

    return hypotheses

def compete_hypotheses(hypotheses, target, config: Config, mask: jnp.ndarray):
    """Let hypotheses compete"""
    fits = []
    for pred, _, _ in hypotheses:
        # Only compare where mask is 1 (ignoring unknown outputs)
        diff = (pred - target) * mask
        fit = -jnp.mean(diff**2)
        fits.append(fit)

    fits = jnp.array(fits)
    weights = jax.nn.softmax(fits / config.competition_temp)
    combined_pred = sum(w * pred for w, (pred, _, _) in zip(weights, hypotheses))
    confidence = jnp.max(weights) - jnp.mean(weights)

    return combined_pred, confidence, weights

def settle(state: State, input_vec, config: Config, key: jnp.ndarray, target_output=None):
    """Enhanced settling with precision weighting"""
    # Generate competing hypotheses
    hypotheses = generate_hypotheses(state, config, key)

    # Create target with input in the input slots
    target = jnp.zeros(config.d_model)
    target = target.at[:config.n_symbols].set(input_vec)
    
    # Mask: 1.0 for inputs. 
    # If target_output is provided, set it and set mask=1.0 for outputs.
    # Otherwise mask=0.0 for outputs (imagination mode).
    mask = jnp.zeros(config.d_model)
    mask = mask.at[:config.n_symbols].set(1.0)
    
    if target_output is not None:
        target = target.at[config.n_symbols:2*config.n_symbols].set(target_output)
        mask = mask.at[config.n_symbols:2*config.n_symbols].set(1.0)

    # Let hypotheses compete
    prediction, confidence, weights = compete_hypotheses(hypotheses, target, config, mask)

    # Precision weighting
    pred_precision = config.base_pred_precision * confidence
    # Apply mask to sense precision: if we don't know the truth (mask=0), sense_precision is 0
    sense_precision = config.base_sense_precision * (1.0 + state.arousal * config.arousal_precision_boost) * mask

    # Bayesian integration
    total_precision = pred_precision + sense_precision
    integrated = (pred_precision * prediction + sense_precision * target) / (total_precision + 1e-6)

    # Update workspace
    new_workspace = state.workspace + config.settling_rate * (integrated - state.workspace)
    
    # Stability: Clip and Norm
    new_workspace = jnp.clip(new_workspace, -5.0, 5.0)
    # Optional: soft norm
    # new_workspace = new_workspace / (jnp.linalg.norm(new_workspace) + 1e-6) * math.sqrt(config.d_model)

    return state._replace(workspace=new_workspace), prediction

def relativistic_learn(state: State, target, config: Config, key: jnp.ndarray):
    """Relativistic learning: compare alternatives - JAX-compatible version"""
    keys = random.split(key, 2)

    # Generate single hypothesis from each key (simplified for performance)
    noise1 = random.normal(keys[0], state.workspace.shape) * 0.1
    noise2 = random.normal(keys[1], state.workspace.shape) * 0.1
    
    state1 = state._replace(workspace=state.workspace + noise1)
    state2 = state._replace(workspace=state.workspace + noise2)
    
    pred1, expert_ids1, gates1 = forward(state1, config)
    pred2, expert_ids2, gates2 = forward(state2, config)

    # Compare on output predictions
    pred1_out = pred1[config.n_symbols:2*config.n_symbols]
    pred2_out = pred2[config.n_symbols:2*config.n_symbols]

    fit1 = -jnp.mean((pred1_out - target)**2)
    fit2 = -jnp.mean((pred2_out - target)**2)

    advantage1 = fit1 - fit2
    lr = config.base_lr * (1.0 + state.arousal * config.arousal_lr_boost)

    # Determine winner (use jnp.where for JAX compatibility instead of Python if)
    use_hyp1 = advantage1 > config.tie_threshold
    use_hyp2 = advantage1 < -config.tie_threshold
    
    # Winner's expert_ids and gates
    winner_ids = jnp.where(use_hyp1, expert_ids1, expert_ids2)
    winner_gates = jnp.where(use_hyp1, gates1, gates2)
    
    # Compute updates for winner
    curr_W_in = jnp.take(state.W_in, winner_ids, axis=0)
    curr_W_out = jnp.take(state.W_out, winner_ids, axis=0)
    
    d_W_in = (state.workspace[None, :] - curr_W_in) * lr * winner_gates[:, None]
    target_full = jnp.zeros(config.d_model)
    target_full = target_full.at[config.n_symbols:2*config.n_symbols].set(target)
    d_W_out = (target_full[None, :] - curr_W_out) * lr * winner_gates[:, None]
    
    # Only apply if there's a clear winner (use scalar multiplication for JAX tracing)
    should_update = (use_hyp1 | use_hyp2).astype(jnp.float32)
    d_W_in = d_W_in * should_update
    d_W_out = d_W_out * should_update
    
    new_W_in = state.W_in.at[winner_ids].add(d_W_in)
    new_W_out = state.W_out.at[winner_ids].add(d_W_out)

    # Update precision history
    pred, _, _ = forward(state, config)
    pred_out = pred[config.n_symbols:2*config.n_symbols]
    accuracy = 1.0 - jnp.clip(jnp.mean((pred_out - target)**2), 0, 1)
    new_precision_history = jnp.roll(state.precision_history, -1)
    new_precision_history = new_precision_history.at[-1].set(accuracy)

    # Update arousal
    error_magnitude = jnp.mean((pred_out - target)**2)
    new_arousal = state.arousal * config.arousal_decay + error_magnitude * config.arousal_gain
    new_arousal = jnp.clip(new_arousal, *config.arousal_clip)

    # Track prediction quality
    was_good = error_magnitude < 0.2
    new_prediction_history = jnp.roll(state.prediction_history, -1)
    new_prediction_history = new_prediction_history.at[-1].set(was_good.astype(jnp.float32))

    return state._replace(
        W_in=new_W_in,
        W_out=new_W_out,
        arousal=new_arousal,
        prediction_history=new_prediction_history,
        precision_history=new_precision_history
    )

@partial(jit, static_argnums=(4,))
def step(state: State, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    """Full step: settle, predict, learn"""
    # Settle with precision weighting (Training: we know the target)
    settled_state, prediction = settle(state, input_vec, config, key, target_output=target_vec)

    # Get output prediction
    output_pred = prediction[config.n_symbols:2*config.n_symbols]

    # Learn with relativistic updates
    learned_state = relativistic_learn(settled_state, target_vec, config, key)
    
    mse = jnp.mean((output_pred - target_vec)**2)
    return learned_state, mse

def predict(state: State, input_vec: jnp.ndarray, config: Config):
    """Make prediction without learning"""
    settled_state, prediction = settle(state, input_vec, config, random.PRNGKey(0))
    return prediction[config.n_symbols:2*config.n_symbols]