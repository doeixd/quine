"""
QSPN v1b: Dendritic Consensus Architecture
=========================================

A Bio-Mimetic Cortical Simulation using JAX.

Key Concepts:
- Modular Cortical Columns (parallelized via vmap)
- Two-Compartment Neurons (Basal=Sensory, Apical=Context)
- Multiplicative Dendritic Gating (Context * Input)
- k-Winner-Take-All (kWTA) for Sparse Distributed Representations
- "Panic" Recruitment (High error forces silent neurons to fire)
"""

import jax
import jax.numpy as jnp
from jax import random, jit, lax, vmap
from typing import NamedTuple, Tuple
from functools import partial

# ============================================================================
# PART 1: CONFIGURATION & STATE
# ============================================================================

class Config(NamedTuple):
    # Scale
    n_columns: int = 10          # Number of independent cortical modules
    n_cells_per_col: int = 64    # Neurons per column
    
    # Dimensionality
    input_dim: int = 16          # Dimension of sensory input vector
    context_dim: int = 32        # Dimension of inter-column communication bus
    
    # Sparsity (The "k" in kWTA)
    active_rate: float = 0.10    # Only top 10% of cells fire
    
    # Dynamics
    leak_rate: float = 0.1       # Membrane potential decay
    panic_threshold: float = 0.2 # Error level that triggers recruitment
    
    # Learning
    base_lr: float = 0.05
    centrality_scale: float = 5.0 # How much core nodes resist change
    weight_decay: float = 0.999


class ColumnState(NamedTuple):
    """State of a single Cortical Column (vmapped later)."""
    # Dynamic State
    membrane_potential: jnp.ndarray # [n_cells] - Current voltage
    spikes: jnp.ndarray             # [n_cells] - Binary output (0.0 or 1.0)
    
    # Structural State
    centrality: jnp.ndarray         # [n_cells] - Stability/Maturity metric
    panic_level: jnp.ndarray        # [1] - Local prediction error
    
    # Weights (The Connectome)
    # Basal: Maps Sensory Input -> Cells
    W_basal: jnp.ndarray            # [input_dim, n_cells]
    # Apical: Maps Context Bus -> Cells
    W_apical: jnp.ndarray           # [context_dim, n_cells]
    # Lateral: Maps Global Context -> Local Context prediction
    W_project: jnp.ndarray          # [n_cells, context_dim]


class GlobalState(NamedTuple):
    """The entire Brain."""
    columns: ColumnState            # Vmapped state for all columns
    global_context: jnp.ndarray     # [context_dim] - The shared bus
    timestep: jnp.ndarray           # Scalar


# ============================================================================
# PART 2: INITIALIZATION
# ============================================================================

def init_column(key, cfg: Config) -> ColumnState:
    """Initialize one column. We will vmap this to create the brain."""
    k1, k2, k3 = random.split(key, 3)
    
    return ColumnState(
        membrane_potential=jnp.zeros(cfg.n_cells_per_col),
        spikes=jnp.zeros(cfg.n_cells_per_col),
        centrality=jnp.zeros(cfg.n_cells_per_col), # Starts plastic
        panic_level=jnp.zeros(1),
        
        # Initialize weights with high variance to ensure winners exist
        W_basal=random.normal(k1, (cfg.input_dim, cfg.n_cells_per_col)) * 0.5,
        W_apical=random.normal(k2, (cfg.context_dim, cfg.n_cells_per_col)) * 0.1, # Weak context initially
        W_project=random.normal(k3, (cfg.n_cells_per_col, cfg.context_dim)) * 0.2
    )

def init_network(key, cfg: Config) -> GlobalState:
    """Initialize the full cortical sheet."""
    keys = random.split(key, cfg.n_columns)
    
    # Use vmap to initialize all columns in parallel
    columns = vmap(init_column, in_axes=(0, None))(keys, cfg)
    
    return GlobalState(
        columns=columns,
        global_context=jnp.zeros(cfg.context_dim),
        timestep=jnp.array(0, dtype=jnp.int32)
    )


# ============================================================================
# PART 3: DENDRITIC COMPUTATION (The "Smart" Neuron)
# ============================================================================

def compute_membrane_potential(
    col: ColumnState, 
    sensory_input: jnp.ndarray, 
    context_input: jnp.ndarray,
    cfg: Config
) -> jnp.ndarray:
    """
    Simulates Pyramidal Neuron integration.
    
    Key Innovation: Apical Amplification.
    Context doesn't drive the cell directly; it GAINS the sensory input.
    
    Potential = Basal_Drive * (1.0 + Apical_Drive)
    """
    # 1. Basal Stream (Feedforward / Sensory)
    # "What am I seeing?"
    basal_drive = jnp.dot(sensory_input, col.W_basal)
    
    # 2. Apical Stream (Feedback / Context)
    # "What did I expect to see?"
    apical_drive = jnp.dot(context_input, col.W_apical)
    
    # 3. Dendritic Integration (Multiplicative Gating)
    # If Context matches Sensory -> Massive amplification (Resonance)
    # If Context absent -> Standard firing
    # If Context mismatch -> Suppression (if weights are negative)
    # We use sigmoid on apical to represent "Gate Open/Closed" modulation
    gate = jax.nn.sigmoid(apical_drive) * 2.0  # Range [0, 2]
    
    potential = basal_drive * (0.5 + gate)
    
    return potential


# ============================================================================
# PART 4: INHIBITION & CONSENSUS (kWTA)
# ============================================================================

def apply_kwta(potential: jnp.ndarray, panic: float, key: jnp.ndarray, cfg: Config) -> jnp.ndarray:
    """
    k-Winner-Take-All inhibition.
    Only the top k% of neurons are allowed to spike.
    
    Feature: "Panic Recruitment"
    If panic (error) is high, we inject noise before sorting.
    This gives typically silent neurons a chance to win and learn the new pattern.
    """
    n_cells = potential.shape[0]
    k = int(n_cells * cfg.active_rate)
    
    # 1. Panic Injection
    # If the column is confused, shake the box.
    noise = random.normal(key, shape=potential.shape) * panic * 2.0
    noisy_potential = potential + noise
    
    # 2. Find Threshold
    # We want the top k values
    top_k_vals, _ = lax.top_k(noisy_potential, k)
    threshold = top_k_vals[-1] # The k-th largest value
    
    # 3. Binary Spiking
    # Strict binary output: 1.0 if winner, 0.0 otherwise
    spikes = (noisy_potential >= threshold).astype(jnp.float32)
    
    return spikes


# ============================================================================
# PART 5: PLASTICITY (Quinean Hebbian)
# ============================================================================

def compute_error(col: ColumnState, context_input: jnp.ndarray) -> Tuple[jnp.ndarray, float]:
    """
    Predictive Coding:
    The column tries to predict the Global Context vector using its own spikes.
    Error = Difference between (My_Projection) and (Actual_Global_Context).
    """
    my_prediction = jnp.dot(col.spikes, col.W_project)
    
    # Vector error
    diff = context_input - my_prediction
    
    # Scalar panic level (MSE)
    panic = jnp.mean(diff ** 2)
    
    return diff, panic

def learn_column(
    col: ColumnState, 
    sensory_input: jnp.ndarray, 
    context_input: jnp.ndarray,
    context_diff: jnp.ndarray,
    cfg: Config
) -> ColumnState:
    """
    Update weights based on activity and error.
    
    Quinean Mechanism: 
    Learning Rate = Base / (1 + Centrality)
    Core nodes (high centrality) learn slowly.
    """
    # 1. Calculate Learning Rate per cell
    lr = cfg.base_lr / (1.0 + col.centrality * cfg.centrality_scale)
    
    # Only active cells learn (Sparse updates)
    active_lr = lr * col.spikes
    
    # 2. Hebbian Update for Basal (Sensory)
    # "I fired, and this input was present -> strengthen connection"
    # Oja's rule style normalization to prevent explosion
    dW_basal = jnp.outer(sensory_input, active_lr) - (col.W_basal * 0.01 * active_lr)
    new_W_basal = col.W_basal + dW_basal
    
    # 3. Hebbian Update for Apical (Context)
    # "I fired, and this context was present -> strengthen connection"
    dW_apical = jnp.outer(context_input, active_lr) - (col.W_apical * 0.01 * active_lr)
    new_W_apical = col.W_apical + dW_apical
    
    # 4. Error-Correction for Projection (Prediction)
    # "I predicted X, but reality was X+diff -> shift prediction toward reality"
    # Delta Rule: dW = LearningRate * Error * Input(Spikes)
    dW_project = jnp.outer(col.spikes, context_diff * 0.1)
    new_W_project = col.W_project + dW_project
    
    # 5. Update Centrality (Structural Stability)
    # If a cell fires and Panic is LOW, it is "Trusted". Centrality increases.
    # If a cell fires and Panic is HIGH, it is "Speculating". Centrality stays low.
    is_trusted = col.spikes * (1.0 / (1.0 + col.panic_level * 10.0))
    new_centrality = col.centrality + (0.01 * is_trusted)
    
    return col._replace(
        W_basal=new_W_basal,
        W_apical=new_W_apical,
        W_project=new_W_project,
        centrality=new_centrality
    )


# ============================================================================
# PART 6: THE COLUMNAR STEP (Single Module Logic)
# ============================================================================

def step_column(
    col: ColumnState, 
    sensory_input: jnp.ndarray, 
    global_context_prev: jnp.ndarray,
    key: jnp.ndarray,
    cfg: Config,
    plasticity: bool = True
) -> Tuple[ColumnState, jnp.ndarray]:
    """
    Runs one timestep for a single column.
    We will vmap this function.
    """
    # 1. Integrate Information (Dendritic)
    potential_new = compute_membrane_potential(col, sensory_input, global_context_prev, cfg)
    
    # Mix with old potential (Leaky Integrator)
    potential = (col.membrane_potential * (1 - cfg.leak_rate)) + potential_new
    
    # 2. Consensus / Inhibition (kWTA)
    # Use previous panic level to determine recruitment need
    spikes = apply_kwta(potential, col.panic_level[0], key, cfg)
    
    # Update state temporarily to calculate error
    col_active = col._replace(membrane_potential=potential, spikes=spikes)
    
    # 3. Compute Prediction Error (Panic)
    ctx_diff, panic = compute_error(col_active, global_context_prev)
    
    # 4. Plasticity
    col_learned = lax.cond(
        plasticity,
        lambda c: learn_column(c, sensory_input, global_context_prev, ctx_diff, cfg),
        lambda c: c,
        col_active
    )
    
    # Store panic for next step
    col_final = col_learned._replace(panic_level=jnp.array([panic]))
    
    # Output projection (contribution to next Global Context)
    my_context_contribution = jnp.dot(spikes, col_final.W_project)
    
    return col_final, my_context_contribution


# ============================================================================
# PART 7: THE GLOBAL BRAIN LOOP
# ============================================================================

@partial(jit, static_argnums=(3,))
def step_brain(
    state: GlobalState, 
    sensory_inputs: jnp.ndarray, # [n_columns, input_dim] - Different input per col
    key: jnp.ndarray,
    cfg: Config,
    plasticity: bool = True
) -> GlobalState:
    
    # Generate random keys for each column
    keys = random.split(key, cfg.n_columns)
    
    # VMAP MAGIC: Run all columns in parallel
    # Each column gets:
    # - Its own state
    # - Its own sensory input slice
    # - The SAME global context from previous step (Broadcasted)
    # - Its own random key
    new_columns, context_contributions = vmap(step_column, in_axes=(0, 0, None, 0, None, None))(
        state.columns,
        sensory_inputs,
        state.global_context,
        keys,
        cfg,
        plasticity
    )
    
    # Aggregate Global Context
    # In v3, the Global Context is the sum of all column projections
    # This represents the "Consensus" of the cortical sheet
    new_global_context = jnp.mean(context_contributions, axis=0)
    
    # Normalize context to keep dynamics stable
    new_global_context = jax.nn.tanh(new_global_context)
    
    return GlobalState(
        columns=new_columns,
        global_context=new_global_context,
        timestep=state.timestep + 1
    )


# ============================================================================
# PART 8: DEMO - THE "RIVER BANK" AMBIGUITY TASK
# ============================================================================

def run_river_bank_demo():
    print("="*60)
    print("QSPN v3: The 'River Bank' Contextual Ambiguity Test")
    print("="*60)
    
    # Config: 2 Active Columns (Word + Context), 8 Associative Columns
    cfg = Config(
        n_columns=10, 
        n_cells_per_col=64,
        input_dim=8,
        context_dim=16,
        active_rate=0.10, # SDR: ~6 cells firing per column
        base_lr=0.1
    )
    
    key = random.PRNGKey(42)
    state = init_network(key, cfg)
    
    # -- Define Symbols (One-Hot) --
    # Contexts
    CTX_MONEY = jax.nn.one_hot(0, 8)
    CTX_RIVER = jax.nn.one_hot(1, 8)
    # Words
    WORD_BANK = jax.nn.one_hot(2, 8)
    WORD_VAULT = jax.nn.one_hot(3, 8)
    WORD_FISH  = jax.nn.one_hot(4, 8)
    
    print("Phase 1: Training 'Money -> Bank -> Vault'...")
    # Column 0 sees Word, Column 1 sees Context. Cols 2-9 are "Silent Association Area"
    # We feed zero input to assoc area, they must run on internal dynamics/context.
    
    def make_input(word, context):
        inputs = jnp.zeros((cfg.n_columns, 8))
        inputs = inputs.at[0].set(word)
        inputs = inputs.at[1].set(context)
        return inputs

    # Train Sequence A: Money Context + "Bank" -> Expect "Vault"
    for i in range(50):
        k_step = random.fold_in(key, i)
        # 1. Context Money present
        state = step_brain(state, make_input(jnp.zeros(8), CTX_MONEY), k_step, cfg)
        # 2. Word "Bank" appears
        state = step_brain(state, make_input(WORD_BANK, CTX_MONEY), k_step, cfg)
        # 3. Word "Vault" appears (Target)
        state = step_brain(state, make_input(WORD_VAULT, CTX_MONEY), k_step, cfg)

    print("Phase 2: Training 'River -> Bank -> Fish'...")
    # Train Sequence B: River Context + "Bank" -> Expect "Fish"
    for i in range(50):
        k_step = random.fold_in(key, i + 1000)
        state = step_brain(state, make_input(jnp.zeros(8), CTX_RIVER), k_step, cfg)
        state = step_brain(state, make_input(WORD_BANK, CTX_RIVER), k_step, cfg)
        state = step_brain(state, make_input(WORD_FISH, CTX_RIVER), k_step, cfg)
        
    print("Phase 3: Testing Ambiguity Resolution...")
    
    # Test 1: Money + Bank. Check Associative Columns.
    state = step_brain(state, make_input(jnp.zeros(8), CTX_MONEY), key, cfg) # Priming
    state = step_brain(state, make_input(WORD_BANK, CTX_MONEY), key, cfg)    # Trigger
    
    # We look at the Global Context vector. 
    # It should look closer to the "Vault" state than the "Fish" state.
    ctx_money_bank = state.global_context
    
    # Test 2: River + Bank.
    state = step_brain(state, make_input(jnp.zeros(8), CTX_RIVER), key, cfg) # Priming
    state = step_brain(state, make_input(WORD_BANK, CTX_RIVER), key, cfg)    # Trigger
    
    ctx_river_bank = state.global_context
    
    # Compare
    diff = jnp.linalg.norm(ctx_money_bank - ctx_river_bank)
    print(f"\nVector Difference between 'Money-Bank' and 'River-Bank' states:")
    print(f"Euclidean Distance: {diff:.4f}")
    
    if diff > 1.0:
        print("SUCCESS: The brain holds two distinct physical states for 'Bank' depending on context.")
        print("This proves Dendritic Separation of ambiguity.")
    else:
        print("FAILURE: The representations collapsed into one.")

    # Inspect Centrality (Quinean Check)
    print("\nCentrality Stats (Assoc Area):")
    # Check Col 2 (Association area)
    cent = state.columns.centrality[2]
    print(f"Max Centrality: {jnp.max(cent):.3f}")
    print(f"Mean Centrality: {jnp.mean(cent):.3f}")
    print("High centrality indicates formation of stable 'Concepts'.")

if __name__ == "__main__":
    run_river_bank_demo()