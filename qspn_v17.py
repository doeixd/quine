"""
QSPN v17: Full Hierarchical Predictive Processing
==================================================

Major improvements over v16:
1. Hierarchical Depth: Multiple levels where L(N+1) predicts L(N).
2. Book-Cooking (Controlled Hallucination): Confident predictions override sensation.
3. Meta-Monitoring: self_trust tracking and meta-arousal.
4. Structural Coherence: Measuring mutual constraint between active specialists.
5. Bidirectional Settling: Explicit top-down expectations and bottom-up errors.
"""

import jax
import jax.numpy as jnp
from jax import random, lax, jit
from functools import partial
from typing import NamedTuple, Tuple, List
import math

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config(NamedTuple):
    # Overall Architecture
    n_levels: int = 3
    level_sizes: Tuple[int, ...] = (64, 128, 256)
    n_symbols: int = 8  # Bottom-level sensory/output slots
    
    # Per-Level Expert Params
    n_experts: Tuple[int, ...] = (256, 128, 64)
    n_keys: int = 16
    active_k: int = 8
    
    # Precision & Attention
    base_pred_precision: float = 0.5
    base_sense_precision: float = 0.5
    arousal_precision_boost: float = 2.0
    
    # Competing Hypotheses
    n_hypotheses: int = 2
    competition_temp: float = 0.5 # Softer competition for better gradient flow
    
    # Dynamics
    settling_steps: int = 2
    settling_rate: float = 0.3
    
    # Learning
    base_lr: float = 0.05 # Increased to force learning
    arousal_lr_boost: float = 2.0
    
    # Arousal & Meta
    arousal_decay: float = 0.95
    arousal_gain: float = 0.4
    self_trust_decay: float = 0.99
    arousal_clip: Tuple[float, float] = (0.01, 2.0)

class LevelState(NamedTuple):
    """Swarms at each hierarchical level"""
    workspace: jnp.ndarray  # Latent representation/context at this level
    keys_A: jnp.ndarray
    keys_B: jnp.ndarray
    W_in: jnp.ndarray       # Recognizes level BELOW
    W_out: jnp.ndarray      # Predicts level BELOW
    W_latent: jnp.ndarray   # Predicts OWN workspace
    error: jnp.ndarray      # Last prediction error for level BELOW
    usage: jnp.ndarray      # Track expert usage for precision weighting

class State(NamedTuple):
    """Global system state"""
    levels: List[LevelState]
    arousal: float
    self_trust: float
    prediction_history: jnp.ndarray

# ============================================================================
# INITIALIZATION
# ============================================================================

def init_level(key: jnp.ndarray, d_in: int, d_below: int, n_experts: int, n_keys: int) -> LevelState:
    keys = random.split(key, 6)
    sub_dim = d_in // 2

    # Product keys for sparse routing (based on own workspace/context)
    kA = random.normal(keys[0], (n_keys, sub_dim))
    kB = random.normal(keys[1], (n_keys, sub_dim))
    kA = kA / (jnp.linalg.norm(kA, axis=-1, keepdims=True) + 1e-6)
    kB = kB / (jnp.linalg.norm(kB, axis=-1, keepdims=True) + 1e-6)

    # Specialists: 
    # W_in recognizes level BELOW
    # W_out predicts level BELOW
    # W_latent predicts OWN workspace
    W_in = random.normal(keys[2], (n_experts, d_below))
    W_in = W_in / (jnp.linalg.norm(W_in, axis=-1, keepdims=True) + 1e-6)
    
    W_out = random.normal(keys[3], (n_experts, d_below)) * 0.1
    W_latent = random.normal(keys[4], (n_experts, d_in)) * 0.1

    return LevelState(
        workspace=random.normal(keys[5], (d_in,)) * 0.01, # Small noise to break symmetry
        keys_A=kA, keys_B=kB,
        W_in=W_in, W_out=W_out, W_latent=W_latent,
        error=jnp.zeros(d_below),
        usage=jnp.zeros(n_experts)
    )

def init(key: jnp.ndarray, config: Config) -> State:
    level_keys = random.split(key, config.n_levels)
    levels = []
    for i in range(config.n_levels):
        d_in = config.level_sizes[i]
        # Level i recognizes/predicts level i-1. 
        # Level 0 is special: it recognizes/predicts ITS OWN workspace (which contains sensory slots)
        d_below = config.level_sizes[i-1] if i > 0 else config.level_sizes[0]
        levels.append(init_level(level_keys[i], d_in, d_below, config.n_experts[i], config.n_keys))
        
    return State(
        levels=levels,
        arousal=0.1,
        self_trust=0.5,
        prediction_history=jnp.zeros(10)
    )

# ============================================================================
# CORE PP MECHANISMS
# ============================================================================

def select_experts(context, evidence, keys_A, keys_B, n_keys, active_k, evidence_weight=0.0):
    """Sparse expert selection via product key memory"""
    # Mix context (latent) and evidence (bottom-up) for routing
    # Only if shapes match (primary for Level 0)
    if context.shape == evidence.shape:
        query = (1.0 - evidence_weight) * context + evidence_weight * evidence
    else:
        query = context
        
    query = jnp.nan_to_num(query)
    query = query / (jnp.linalg.norm(query) + 1e-6)
    
    sub_dim = query.shape[0] // 2
    q_A, q_B = query[:sub_dim], query[sub_dim:]

    scores_A = keys_A @ q_A
    scores_B = keys_B @ q_B

    k_cand = min(8, n_keys)
    top_A, idx_A = lax.top_k(scores_A, k_cand)
    top_B, idx_B = lax.top_k(scores_B, k_cand)

    combined = top_A[:, None] + top_B[None, :]
    flat_scores = combined.reshape(-1)
    top_scores, flat_idx = lax.top_k(flat_scores, active_k)

    row = flat_idx // k_cand
    col = flat_idx % k_cand
    expert_ids = idx_A[row] * n_keys + idx_B[col]
    gates = jax.nn.softmax(top_scores / 0.1) # Sharper selection

    return expert_ids, gates

def forward_level(level: LevelState, evidence_below: jnp.ndarray, config: Config, key: jnp.ndarray, is_bottom=False):
    """Generate predictions at this level and level below"""
    # Specialists selected by THIS level's context + EVIDENCE from below
    # (Level 0 relies more on evidence for routing)
    e_weight = 0.5 if is_bottom else 0.1
    expert_ids, gates = select_experts(
        level.workspace, evidence_below,
        level.keys_A, level.keys_B, 
        level.keys_A.shape[0], config.active_k,
        evidence_weight=e_weight
    )
    
    W_in = jnp.take(level.W_in, expert_ids, axis=0)
    W_out = jnp.take(level.W_out, expert_ids, axis=0)
    W_latent = jnp.take(level.W_latent, expert_ids, axis=0)
    
    # Activation based on how well experts' W_in matches Level BELOW
    match_scores = jnp.sum(W_in * evidence_below[None, :], axis=1)
    match_scores = jnp.nan_to_num(match_scores)
    match_scores = jnp.clip(match_scores, -20.0, 20.0) # Prevent softmax overflow
    
    # Competition: Softmax over the selected top-k experts
    # This ensures that even if absolute match is low, the relative winners drive the signal
    activations = jax.nn.softmax(match_scores / 0.05) * gates # Sharper competition
    activations = jnp.nan_to_num(activations)
    # Normalize to ensure signal strength survives the sparse bottleneck
    activations = activations / (jnp.sum(activations) + 1e-6)
    
    # Top-Down Prediction for level below
    pred_below = jnp.sum(activations[:, None] * W_out, axis=0)
    # Latent Prediction for this level's workspace
    pred_latent = jnp.sum(activations[:, None] * W_latent, axis=0)
    
    # Structural Coherence: Do active experts agree on a significant signal?
    # (Using activation entropy as a proxy for coherence)
    avg_act = jnp.mean(activations)
    std_act = jnp.std(activations)
    coherence = avg_act / (std_act + 1e-3)
    coherence = jnp.nan_to_num(jnp.clip(coherence, 0.0, 10.0))
    
    return pred_below, pred_latent, expert_ids, gates, coherence

def book_cook_integration(pred, target, pred_precision, sense_precision):
    """Controlled Hallucination: Predictions override sensation when confident"""
    total_precision = pred_precision + sense_precision
    
    # Bayesian weighted sum
    integrated = (pred_precision * pred + sense_precision * target) / (total_precision + 1e-6)
    
    # "Book-Cooking": if pred is much stronger AND precise, shift perception toward it
    confidence_ratio = pred_precision / (sense_precision + 1e-6)
    hallucinate_gate = jax.nn.sigmoid((confidence_ratio - 1.5) * 5.0)
    
    # Perceived reality is what we actually react to
    perceived = (1.0 - hallucinate_gate) * integrated + hallucinate_gate * pred
    
    return perceived

# ============================================================================
# SETTLING & LEARNING
# ============================================================================

def settle(state: State, sensory_input, config: Config, key: jnp.ndarray, target_output=None):
    """Hierarchical Bidirectional Settling"""
    
    def step_fn(s, k):
        new_levels = []
        global_coherence = 0.0
        
        # 1. Generate all Level Outputs (Top-Down and Latent)
        # Each level i generates:
        # - pred_below[i]: size level_sizes[i-1] (except L0: size level_sizes[0])
        # - pred_latent[i]: size level_sizes[i]
        outputs = []
        for i in range(config.n_levels):
            evidence = s.levels[i-1].workspace if i > 0 else s.levels[0].workspace
            pb, pl, ids, gates, coh = forward_level(s.levels[i], evidence, config, k, is_bottom=(i==0))
            outputs.append((pb, pl, coh))
            global_coherence += coh
            
        # 2. Update workspaces based on Predictions and Expectations
        for i in range(config.n_levels):
            level = s.levels[i]
            # Get evidence for this level again to avoid leakage from previous loop
            evidence_i = s.levels[i-1].workspace if i > 0 else s.levels[0].workspace
            _, pl, coh = outputs[i]
            
            # Bottom-Up component: the latent prediction from this level's experts
            bu_latent = pl
            
            # Top-Down Expectation for Level i: comes from Level i+1's pred_below
            if i < config.n_levels - 1:
                td_expectation = outputs[i+1][0] 
            else:
                td_expectation = level.workspace
                
            if i == 0:
                # Level 0 integrates sensory input
                sensory_target = jnp.zeros(config.level_sizes[0])
                sensory_target = sensory_target.at[:config.n_symbols].set(sensory_input)
                
                # Mask for sensory integration
                # Mask is 1.0 for Inputs
                # If target_output provided, Mask is 1.0 for Outputs too
                mask = jnp.zeros(config.level_sizes[0])
                mask = mask.at[:config.n_symbols].set(1.0)
                
                if target_output is not None:
                     sensory_target = sensory_target.at[config.n_symbols:2*config.n_symbols].set(target_output)
                     mask = mask.at[config.n_symbols:2*config.n_symbols].set(1.0)
                
                # Level 0 combines top-down (from L1) and sensory
                # We modulate sensory integration by mask (if mask is 0/low, we ignore sensory_target)
                # But book_cook_integration doesn't take mask directly.
                # We can hack it: if mask is 0, we treat sense_precision as 0 for that slot.
                
                # TD expectation for L0 is L1's prediction
                td_pred = td_expectation
                
                # Integrate TD + Sensory
                # High sense precision for inputs (mask=1), low/zero for unknown outputs (mask=0)
                sense_prec_vec = 3.0 * mask 
                td_prec_vec = 1.0
                
                # Vectorized integration
                total_p = td_prec_vec + sense_prec_vec
                td_expectation = (td_prec_vec * td_pred + sense_prec_vec * sensory_target) / (total_p + 1e-6)
            
            # Precision weighting
            # p_prec: Trust in our own latent prediction
            # s_prec: Trust in the top-down expectation/sensory data
            p_prec = config.base_pred_precision * coh * (s.self_trust + 0.1)
            s_prec = config.base_sense_precision * (1.0 + s.arousal * config.arousal_precision_boost)
            
            # Integrated target for this level's workspace
            integrated = book_cook_integration(bu_latent, td_expectation, p_prec, s_prec)
            # Add a small amount of the current workspace to prevent rapid washout
            integrated = 0.8 * integrated + 0.2 * level.workspace
            integrated = jnp.nan_to_num(integrated)
            
            new_work = level.workspace + config.settling_rate * (integrated - level.workspace)
            # Workspace Normalization: prevent collapse to zero or explosion
            new_work = new_work / (jnp.linalg.norm(new_work) + 1e-6) * jnp.sqrt(config.level_sizes[i] * 0.1)
            new_work = jnp.clip(new_work, -5.0, 5.0) 
            
            # error[i] is how well THIS level's top-down prediction matched the level BELOW
            error = evidence_i - outputs[i][0] if i > 0 else sensory_target - outputs[0][0]
                
            new_levels.append(level._replace(workspace=new_work, error=error))
            
        return s._replace(levels=new_levels), global_coherence

    # Settle for multiple steps
    curr_state = state
    keys = random.split(key, config.settling_steps)
    for k in keys:
        curr_state, _ = step_fn(curr_state, k)
        
    return curr_state

def learn_level(level: LevelState, evidence_below: jnp.ndarray, target_below: jnp.ndarray, target_latent: jnp.ndarray, lr, config: Config, key: jnp.ndarray, is_bottom=False):
    """Relativistic/Hebbian learning for a single level"""
    pb, pl, ids, gates, _ = forward_level(level, evidence_below, config, key, is_bottom=is_bottom)
    
    # Update W_in toward recognizing current evidence (with normalization)
    d_W_in = (evidence_below[None, :] - jnp.take(level.W_in, ids, axis=0)) * lr * gates[:, None]
    new_W_in = level.W_in.at[ids].add(d_W_in)
    new_W_in = jnp.nan_to_num(new_W_in)
    new_W_in = new_W_in / (jnp.linalg.norm(new_W_in, axis=-1, keepdims=True) + 1e-6)
    
    # Update W_out toward matching the target for level below
    d_W_out = (target_below[None, :] - jnp.take(level.W_out, ids, axis=0)) * lr * gates[:, None]
    new_W_out = level.W_out.at[ids].add(d_W_out)
    
    # Update W_latent toward matching target for its own workspace
    d_W_latent = (target_latent[None, :] - jnp.take(level.W_latent, ids, axis=0)) * lr * gates[:, None]
    new_W_latent = level.W_latent.at[ids].add(d_W_latent)
    
    # Track usage (decaying)
    new_usage = level.usage.at[ids].add(gates) * 0.99
    
    return level._replace(W_in=new_W_in, W_out=new_W_out, W_latent=new_W_latent, usage=new_usage)

@partial(jit, static_argnums=(4,))
def step(state: State, input_vec, target_vec, key: jnp.ndarray, config: Config):
    """Full Hierarchical Step"""
    # 1. Settle bidirectional streams (Training: we know the target)
    keys = random.split(key, 3)
    settled_state = settle(state, input_vec, config, keys[0], target_output=target_vec)
    
    # 2. Extract Bottom-Level Output Prediction
    # (Level 0 expert output in the 'output' slots)
    l0_pred, _, _, _, _ = forward_level(settled_state.levels[0], settled_state.levels[0].workspace, config, keys[1], is_bottom=True)
    output_pred = l0_pred[config.n_symbols : 2 * config.n_symbols]
    
    # 3. Compute Surprisal (Arousal)
    output_pred = jnp.nan_to_num(output_pred)
    error_mag = jnp.mean((output_pred - target_vec)**2)
    error_mag = jnp.nan_to_num(error_mag)
    
    new_arousal = settled_state.arousal * config.arousal_decay + error_mag * config.arousal_gain
    new_arousal = jnp.clip(new_arousal, *config.arousal_clip)
    
    # 4. Update Self-Trust (Meta-Monitoring)
    was_accurate = error_mag < 0.1
    trust_delta = jnp.where(was_accurate, 0.01, -0.01)
    new_trust = settled_state.self_trust * config.self_trust_decay + trust_delta
    new_trust = jnp.clip(new_trust, 0.1, 1.0)
    
    # 5. Learning
    lr = config.base_lr * (1.0 + new_arousal * config.arousal_lr_boost)
    learn_keys = random.split(keys[2], config.n_levels)
    final_levels = []
    for i in range(config.n_levels):
        evidence = settled_state.levels[i-1].workspace if i > 0 else settled_state.levels[0].workspace
        
        if i == 0:
            target_0 = settled_state.levels[0].workspace.at[config.n_symbols : 2 * config.n_symbols].set(target_vec)
            final_levels.append(learn_level(settled_state.levels[i], evidence, target_0, target_0, lr, config, learn_keys[i], is_bottom=True))
        else:
            t_below = settled_state.levels[i-1].workspace
            t_self = settled_state.levels[i].workspace
            final_levels.append(learn_level(settled_state.levels[i], evidence, t_below, t_self, lr, config, learn_keys[i]))
            
    # 6. History
    new_hist = jnp.roll(settled_state.prediction_history, -1)
    new_hist = new_hist.at[-1].set(1.0 - error_mag)
    
    return State(
        levels=final_levels,
        arousal=new_arousal,
        self_trust=new_trust,
        prediction_history=new_hist
    ), error_mag

def predict(state: State, input_vec, config: Config, key: jnp.ndarray = None):
    """Pure Prediction Pass"""
    # Use provided key or create a deterministic one for reproducible inference
    if key is None:
        key = random.PRNGKey(0)
    keys = random.split(key, 2)
    settled = settle(state, input_vec, config, keys[0])
    l0_pred, _, _, _, _ = forward_level(settled.levels[0], settled.levels[0].workspace, config, keys[1], is_bottom=True)
    return l0_pred[config.n_symbols : 2 * config.n_symbols]
