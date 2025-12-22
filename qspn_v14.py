"""
QSPN v14b: The Holographic Swarm
================================

Philosophical Shifts from v14:
1. From "Router" to "Coincidence Detection":
   - We don't "lookup" indices. 
   - We simulate 'Active Dendrites'. A neuron only fires if Signal A 
     AND Signal B coincide. (The Product Key math is the same, but the semantics differ).

2. From "Retrieval" to "Resonance":
   - The Swarm doesn't return a value. It casts a 'prediction' into the workspace.
   - If the prediction matches Reality, the Swarm resonates (Weights strengthen).
   - If it fails, the dissonance (Error) drives Arousal.

3. From "Backprop" to "Predictive Hebbian":
   - We don't minimize loss functions.
   - We move the expert's 'Receptive Field' (W_down) towards the Input.
   - We move the expert's 'Action' (W_up) to cancel the Error.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax, vmap
from typing import NamedTuple
from functools import partial

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config(NamedTuple):
    d_model: int = 256
    
    # The Holographic Field (1M Neurons)
    n_dendrites: int = 1024 # sqrt(N)
    n_heads: int = 4        # Independent dendritic trees
    active_k: int = 16      # Sparsity
    
    n_symbols: int = 8
    
    # Dynamics
    settling_steps: int = 12
    settling_rate: float = 0.3
    
    # Plasticity (Agency)
    base_lr: float = 0.1
    weight_decay: float = 0.9999
    usage_dampening: float = 2.0
    
    # Arousal
    panic_threshold: float = 0.1
    arousal_decay: float = 0.9

# ============================================================================
# STATE
# ============================================================================

class NetworkState(NamedTuple):
    # The "Conscious" Workspace
    values: jnp.ndarray 
    prev_values: jnp.ndarray
    errors: jnp.ndarray
    
    # Dendritic Trees (Coincidence Detectors)
    # [n_heads, n_dendrites, d_model/2]
    dendrite_A: jnp.ndarray 
    dendrite_B: jnp.ndarray
    
    # Somatic/Axonal Weights (The Million Neurons)
    # Receptive Field (When do I fire?)
    W_receptive: jnp.ndarray 
    # Action Field (What do I say?)
    W_action: jnp.ndarray
    
    # Meta-Data
    usage: jnp.ndarray
    arousal: jnp.ndarray
    timestep: jnp.ndarray


@partial(jit, static_argnums=(1,))
def initialize_network(key: jnp.ndarray, config: Config) -> NetworkState:
    keys = random.split(key, 6)
    
    # 1. Dendrites (Normalized for Cosine Similarity)
    sub_dim = config.d_model // 2
    dA = random.normal(keys[0], (config.n_heads, config.n_dendrites, sub_dim))
    dB = random.normal(keys[1], (config.n_heads, config.n_dendrites, sub_dim))
    dA = dA / jnp.linalg.norm(dA, axis=-1, keepdims=True)
    dB = dB / jnp.linalg.norm(dB, axis=-1, keepdims=True)
    
    # 2. Neurons
    n_total = config.n_dendrites ** 2
    W_rec = random.normal(keys[2], (n_total, config.d_model)) * 0.02
    W_act = random.normal(keys[3], (n_total, config.d_model)) * 0.02
    
    return NetworkState(
        values=jnp.zeros(config.d_model),
        prev_values=jnp.zeros(config.d_model),
        errors=jnp.zeros(config.d_model),
        dendrite_A=dA, dendrite_B=dB,
        W_receptive=W_rec, W_action=W_act,
        usage=jnp.ones(n_total),
        arousal=jnp.array(0.0),
        timestep=jnp.array(0, dtype=jnp.int32)
    )

# ============================================================================
# HOLOGRAPHIC RESONANCE (The Forward Pass)
# ============================================================================

def resonance(signal, dendrite_A, dendrite_B, W_rec, W_act, config):
    """
    Detects coincidence between signal components on dendritic branches.
    If branches A and B both resonate, the neuron fires.
    """
    # 1. Signal splits down dendritic paths
    sub_dim = config.d_model // 2
    s_A = signal[:sub_dim]
    s_B = signal[sub_dim:]
    
    # Broadcast to heads
    s_A = jnp.tile(s_A, (config.n_heads, 1))
    s_B = jnp.tile(s_B, (config.n_heads, 1))
    
    # 2. Dendritic Resonance (Dot Product)
    # [n_heads, n_dendrites]
    res_A = jnp.einsum('hd,hnd->hn', s_A, dendrite_A)
    res_B = jnp.einsum('hd,hnd->hn', s_B, dendrite_B)
    
    import math
    # 3. Coincidence Detection (The Product Key)
    # Ensure active_k is treated as static
    ak = int(config.active_k)
    k_pre = int(math.sqrt(ak * 4))
    vals_A, idx_A = lax.top_k(res_A, k_pre)
    vals_B, idx_B = lax.top_k(res_B, k_pre)
    
    # Coincidence Score = A + B
    grid_scores = vals_A[:, :, None] + vals_B[:, None, :]
    
    # 4. Somatic Integration (Thresholding)
    flat_scores = grid_scores.reshape(config.n_heads, -1)
    # Winners take all
    activations, flat_indices = lax.top_k(flat_scores, config.active_k)
    
    # Decode global indices (Map sparse activation to 1M array)
    row_idx = flat_indices // k_pre
    col_idx = flat_indices % k_pre
    
    # For each head, compute global neuron indices
    def decode_head(a_head, b_head, r_head, c_head):
        # a_head, b_head: shape (k_pre,)
        # r_head, c_head: shape (active_k,)
        a_indices = a_head[r_head]  # shape: (active_k,)
        b_indices = b_head[c_head]  # shape: (active_k,)
        return a_indices * config.n_dendrites + b_indices
    
    # vmap over heads: map axis 0 of all 4 inputs
    global_ids = vmap(decode_head, in_axes=(0, 0, 0, 0))(idx_A, idx_B, row_idx, col_idx)  # shape: (n_heads, active_k)
    flat_ids = global_ids.reshape(-1)  # shape: (n_heads * active_k,)
    flat_acts = activations.reshape(-1)
    
    # Soft-masking (Firing Rate)
    gates = jax.nn.softmax(flat_acts)
    
    # 5. Axonal Projection
    # Retrieve specific neuron weights
    w_rec = jnp.take(W_rec, flat_ids, axis=0)
    w_act = jnp.take(W_act, flat_ids, axis=0)
    
    # Local Activation: Alignment of Receptive Field with Signal
    # [n_active] - dot product of each neuron's receptive field with signal
    local_excitation = jnp.sum(w_rec * signal[None, :], axis=1)
    local_excitation = jax.nn.relu(local_excitation)
    
    # Final Output = Gate * Excitation * Action
    # "If I detected the pattern, I push the workspace in my Action direction"
    weighted_out = (gates * local_excitation)[:, None] * w_act
    
    # Sum of all firing neurons (The Hologram)
    swarm_output = jnp.sum(weighted_out, axis=0)
    
    return swarm_output, flat_ids, gates

# ============================================================================
# SETTLING
# ============================================================================

@partial(jit, static_argnums=(2,))
def settle(state: NetworkState, target_input: jnp.ndarray, config: Config) -> NetworkState:
    
    def loop_fn(s, _):
        # 1. Swarm Prediction
        # The Swarm observes the Workspace and predicts the next state
        pred, _, _ = resonance(
            s.values, s.dendrite_A, s.dendrite_B, s.W_receptive, s.W_action, config
        )
        
        # 2. Temporal Context
        # Inertia from previous moment
        pred = pred + s.prev_values * 0.5
        
        # 3. Reality Interface
        # Output slots are forced to Reality (Target) if target is provided
        # If target is zeros (evaluation mode), let prediction flow through
        reality = pred
        
        # Construct target vector for I/O
        target_padded = jnp.zeros(config.d_model)
        target_padded = target_padded.at[config.n_symbols:2*config.n_symbols].set(target_input)
        
        out_mask = (jnp.arange(config.d_model) >= config.n_symbols) & \
                   (jnp.arange(config.d_model) < 2*config.n_symbols)
        
        # Only clamp if target has signal (sum > 0.5 means at least one slot is hot)
        has_target = jnp.sum(jnp.abs(target_input)) > 0.5
        reality = jnp.where(has_target & out_mask, target_padded, reality)
        
        # 4. Error (Dissonance)
        errors = reality - pred
        errors = errors.at[:config.n_symbols].set(0.0) # No error on raw input
        
        # 5. Update Workspace
        delta = pred * 0.3 + config.settling_rate * errors
        new_values = s.values + delta
        new_values = new_values / (jnp.linalg.norm(new_values) + 1e-6)
        
        return s._replace(values=new_values, errors=errors), None

    final_state, _ = lax.scan(loop_fn, state, None, length=config.settling_steps)
    return final_state

# ============================================================================
# PREDICTIVE LEARNING
# ============================================================================

@partial(jit, static_argnums=(4,))
def step(state: NetworkState, input_vec: jnp.ndarray, target_vec: jnp.ndarray, key: jnp.ndarray, config: Config):
    # 1. Sensory Input
    new_prev = state.values
    new_vals = state.values.at[:config.n_symbols].set(input_vec)
    state = state._replace(values=new_vals, prev_values=new_prev)
    
    # 2. Settle (Resonance)
    state = settle(state, target_vec, config)
    
    # 3. Identify Firing Neurons
    _, flat_ids, gates = resonance(
        state.values, state.dendrite_A, state.dendrite_B, 
        state.W_receptive, state.W_action, config
    )
    
    # 4. Arousal Update
    out_err = jnp.mean(jnp.abs(state.errors[config.n_symbols:2*config.n_symbols]))
    arousal_spike = jax.nn.relu(out_err - config.panic_threshold) * 5.0
    new_arousal = state.arousal * config.arousal_decay + out_err * 0.5 + arousal_spike
    new_arousal = jnp.clip(new_arousal, 0.0, 1.0)
    
    # 5. Plasticity (Agency)
    active_usage = jnp.take(state.usage, flat_ids, axis=0)
    stiffness = 1.0 + jnp.log(active_usage)
    plasticity = (1.0 + new_arousal * 10.0) / stiffness
    
    # 6. Predictive Hebbian Learning
    # We define learning not as Gradient Descent, but as Alignment.
    
    lr = config.base_lr * plasticity * gates
    lr = lr[:, None]
    
    # Receptive Field Update: "Better recognize this state next time"
    # Move W_rec towards the current Workspace State
    curr_rec = jnp.take(state.W_receptive, flat_ids, axis=0)
    d_rec = (state.values[None, :] - curr_rec) * lr
    
    # Action Field Update: "Cancel the error"
    # Move W_act to fill the gap between Prediction and Reality (Error)
    # This effectively makes the neuron output the missing signal.
    curr_act = jnp.take(state.W_action, flat_ids, axis=0)
    # Note: We move W_act in direction of Error. 
    # If Error > 0, we need more output. W_act increases.
    d_act = (state.errors[None, :] * 5.0) * lr
    
    # Apply
    new_W_rec = state.W_receptive.at[flat_ids].add(d_rec)
    new_W_action = state.W_action.at[flat_ids].add(d_act)
    new_usage = state.usage.at[flat_ids].add(1.0)
    
    return state._replace(
        W_receptive=new_W_rec, W_action=new_W_action,
        usage=new_usage, arousal=new_arousal,
        timestep=state.timestep + 1
    )

# ============================================================================
# EXPERIMENT
# ============================================================================

def run_v14b_experiment():
    print("="*70)
    print("QSPN v14b: The Holographic Swarm")
    print("Philosophy: Resonance, Coincidence, and Predictive Alignment")
    print("="*70)
    
    config = Config()
    key = random.PRNGKey(42)
    state = initialize_network(key, config)
    
    print(f"Neurons: {config.n_dendrites**2:,}")
    print(f"Mechanism: Coincidence Detection on {config.n_heads} Dendritic Trees")
    
    seq = [0, 1, 2, 3]
    print("\n[Phase 1] Learning 0->1->2->3")
    
    for epoch in range(50):
        for i in range(len(seq)):
            k, key = random.split(key)
            inp = jax.nn.one_hot(seq[i], 8, dtype=jnp.float32)
            tgt = jax.nn.one_hot(seq[(i+1)%4], 8, dtype=jnp.float32)
            state = step(state, inp, tgt, k, config)
            
    print(f"Final Arousal: {float(state.arousal):.4f}")
    
    # Test
    print("\n[Phase 2] Testing Resonance")
    correct = 0
    for i in range(len(seq)):
        inp = jax.nn.one_hot(seq[i], 8, dtype=jnp.float32)
        
        # Settle
        new_vals = state.values.at[:8].set(inp)
        test_s = state._replace(values=new_vals, prev_values=state.values)
        test_s = settle(test_s, jnp.zeros(8), config)
        
        pred = jnp.argmax(test_s.values[8:16])
        print(f"  {seq[i]} -> {pred}")
        if pred == seq[(i+1)%4]: correct += 1
        
    print(f"Accuracy: {correct/4:.1%}")

if __name__ == "__main__":
    run_v14b_experiment()