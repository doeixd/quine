import jax
import jax.numpy as jnp
from jax import random, jit, lax
from typing import NamedTuple, Tuple
import optax
from functools import partial

class RNNConfig(NamedTuple):
    """Hyperparameters for the RNN/LSTM."""
    vocab_size: int = 8
    hidden_size: int = 64
    n_layers: int = 2
    max_seq_len: int = 64
    dropout: float = 0.0

# ============================================================================
# OPTIMIZATION 1: Fused LSTM Cell
# Concatenate inputs and hidden state to do 1 matmul instead of 2.
# ============================================================================

def init_lstm_cell_fused(key: jnp.ndarray, input_size: int, hidden_size: int) -> dict:
    """Initialize fused LSTM cell parameters."""
    # We combine input weights and hidden weights into one matrix [input+hidden, 4*hidden]
    # This allows a single GEMM (General Matrix Multiply) operation.
    k_w, k_b = random.split(key)
    scale = 1.0 / jnp.sqrt(hidden_size)
    
    # Shape: [Input + Hidden, 4 * Hidden]
    W = random.normal(k_w, (input_size + hidden_size, 4 * hidden_size)) * scale
    b = jnp.zeros(4 * hidden_size)
    
    # Forget gate bias = 1.0
    b = b.at[hidden_size:2*hidden_size].set(1.0)
    
    return {'W': W, 'b': b}

def lstm_cell_fused_forward(params: dict, h: jnp.ndarray, c: jnp.ndarray, 
                            x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fused LSTM cell forward pass."""
    # x shape: [batch, input_size]
    # h shape: [batch, hidden_size]
    # combined: [batch, input+hidden]
    combined = jnp.concatenate([x, h], axis=-1)
    
    # Single Matrix Multiplication
    gates = combined @ params['W'] + params['b']
    
    # Split into four gates
    i, f, g, o = jnp.split(gates, 4, axis=-1)
    
    i = jax.nn.sigmoid(i)
    f = jax.nn.sigmoid(f)
    g = jnp.tanh(g)
    o = jax.nn.sigmoid(o)
    
    new_c = f * c + i * g
    new_h = o * jnp.tanh(new_c)
    
    return new_h, new_c

def init_rnn(key: jnp.ndarray, config: RNNConfig) -> dict:
    """Initialize all optimized RNN parameters."""
    keys = random.split(key, config.n_layers + 2)
    embed = random.normal(keys[0], (config.vocab_size, config.hidden_size)) * 0.02
    
    layers = []
    current_input_size = config.hidden_size
    
    for i in range(config.n_layers):
        layers.append(init_lstm_cell_fused(keys[1 + i], current_input_size, config.hidden_size))
        current_input_size = config.hidden_size 
        
    scale = 1.0 / jnp.sqrt(config.hidden_size)
    output_W = random.normal(keys[-1], (config.hidden_size, config.vocab_size)) * scale
    output_b = jnp.zeros(config.vocab_size)
    
    return {'embed': embed, 'layers': layers, 'output_W': output_W, 'output_b': output_b}

# ============================================================================
# OPTIMIZATION 2: lax.scan for Time Dimension
# Replaces Python loop unrolling with a compiled loop
# ============================================================================

def rnn_layer_scan(params: dict, hidden_state: Tuple, x_seq: jnp.ndarray):
    """
    Scans a single LSTM layer over the sequence.
    Returns (final_state, output_sequence)
    """
    h_init, c_init = hidden_state
    
    def step_fn(carrier, x_t):
        h, c = carrier
        new_h, new_c = lstm_cell_fused_forward(params, h, c, x_t)
        return (new_h, new_c), new_h # Emit new_h as output
        
    # lax.scan is the magic. It compiles a loop logic in XLA.
    final_carry, h_seq = lax.scan(step_fn, (h_init, c_init), x_seq)
    
    return final_carry, h_seq

@partial(jit, static_argnums=(2,))
def rnn_forward(params: dict, x: jnp.ndarray, config: RNNConfig) -> jnp.ndarray:
    """Forward pass through RNN using optimized scan.
    
    Args:
        x: [batch, seq_len] tokens or [seq_len] tokens
    """
    if x.ndim == 1:
        x = x[None, :]
        is_batched = False
    else:
        is_batched = True
        
    batch_size, seq_len = x.shape
    
    # 1. Embed inputs: [batch, seq_len, hidden]
    x_emb = params['embed'][x]
    # Transpose to [seq_len, batch, hidden] to scan over time (axis 0)
    x_seq = jnp.swapaxes(x_emb, 0, 1) 
    
    # 2. Process layers
    curr_seq = x_seq
    for layer_params in params['layers']:
        h_init = jnp.zeros((batch_size, config.hidden_size))
        c_init = jnp.zeros((batch_size, config.hidden_size))
        _, curr_seq = rnn_layer_scan(layer_params, (h_init, c_init), curr_seq)
        
    # 3. Output Projection
    output_flat = curr_seq.reshape(-1, config.hidden_size)
    logits_flat = output_flat @ params['output_W'] + params['output_b']
    
    # Reshape back to [seq_len, batch, vocab] -> transpose to [batch, seq_len, vocab]
    logits = logits_flat.reshape(seq_len, batch_size, config.vocab_size)
    logits = jnp.swapaxes(logits, 0, 1)
    
    if not is_batched:
        logits = logits[0]
        
    return logits

# ============================================================================
# OPTIMIZATION 3: Vectorized Window Generation
# Replaces slow list comprehensions
# ============================================================================

def make_windows_vectorized(data: jnp.ndarray, window_len: int):
    """
    Creates sliding windows using JAX array manipulation.
    O(1) python overhead vs O(N) loop.
    """
    n_steps = len(data)
    n_windows = n_steps - window_len + 1
    
    if n_windows <= 0:
        return data[None, :]
        
    # Create a grid of indices
    start_indices = jnp.arange(n_windows)[:, None]
    window_offsets = jnp.arange(window_len)[None, :]
    indices = start_indices + window_offsets
    
    return data[indices]

@partial(jit, static_argnums=(3,))
def rnn_loss(params: dict, x: jnp.ndarray, y: jnp.ndarray, config: RNNConfig):
    """Compute cross-entropy loss."""
    logits = rnn_forward(params, x, config)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.sum(y * log_probs, axis=-1))

def train_rnn(key: jnp.ndarray, inputs: jnp.ndarray, targets: jnp.ndarray,
              config: RNNConfig, n_epochs: int = 20,
              learning_rate: float = 0.001, batch_size: int = 32):
    """Train RNN on sequence prediction task using full JAX optimizations."""
    
    key, init_key = random.split(key)
    params = init_rnn(init_key, config)
    input_indices = jnp.argmax(inputs, axis=-1)
    
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)
    
    # Vectorized Window Creation
    n_steps = len(input_indices)
    window_len = min(n_steps, config.max_seq_len)
    
    windows_x = make_windows_vectorized(input_indices, window_len)
    windows_y = make_windows_vectorized(targets, window_len)
    
    n_windows = windows_x.shape[0]
    n_batches = n_windows // batch_size
    if n_batches == 0:
        n_batches = 1
        batch_size = n_windows
        
    usable = n_batches * batch_size
    windows_x = windows_x[:usable]
    windows_y = windows_y[:usable]
    
    @jit
    def train_step(params, opt_state, bx, by):
        loss, grads = jax.value_and_grad(rnn_loss)(params, bx, by, config)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    history = {'loss': [], 'accuracy': []}
    
    print(f"Starting optimized training on {n_batches} batches...")
    
    for epoch in range(n_epochs):
        key, subkey = random.split(key)
        
        # Shuffle batches
        perm = random.permutation(subkey, usable)
        x_shuf = windows_x[perm].reshape(n_batches, batch_size, window_len)
        y_shuf = windows_y[perm].reshape(n_batches, batch_size, window_len, config.vocab_size)
        
        def batch_scan_fn(carry, batch_data):
            p, o = carry
            bx, by = batch_data
            p, o, l = train_step(p, o, bx, by)
            return (p, o), l
            
        (params, opt_state), losses = lax.scan(batch_scan_fn, (params, opt_state), (x_shuf, y_shuf))
        
        avg_loss = jnp.mean(losses)
        history['loss'].append(float(avg_loss))
        
        if (epoch + 1) % 5 == 0:
            # Quick accuracy check
            logits = rnn_forward(params, x_shuf[0], config)
            pred = jnp.argmax(logits, axis=-1)
            tgt = jnp.argmax(y_shuf[0], axis=-1)
            acc = float(jnp.mean(pred == tgt))
            history['accuracy'].append(acc)
            print(f"  Epoch {epoch+1}/{n_epochs}: Loss={float(avg_loss):.4f}, BatchAcc={acc:.3f}")
            
    return params, history

def evaluate_rnn(params: dict, test_inputs: jnp.ndarray,
                 test_targets: jnp.ndarray, config: RNNConfig) -> Tuple[float, float]:
    """Evaluate RNN on test data."""
    test_indices = jnp.argmax(test_inputs, axis=-1)
    
    n_steps = len(test_indices)
    window_len = min(n_steps, config.max_seq_len)
    
    windows_x = make_windows_vectorized(test_indices, window_len)
    windows_y = make_windows_vectorized(test_targets, window_len)
    
    n_windows = windows_x.shape[0]
    batch_size = min(64, n_windows)
    n_batches = n_windows // batch_size
    
    if n_batches == 0:
        return 0.0, 0.0
        
    usable = n_batches * batch_size
    x_batched = windows_x[:usable].reshape(n_batches, batch_size, window_len)
    y_batched = windows_y[:usable].reshape(n_batches, batch_size, window_len, config.vocab_size)
    
    @jit
    def eval_batch(carry, batch_data):
        bx, by = batch_data
        l = rnn_loss(params, bx, by, config)
        logits = rnn_forward(params, bx, config)
        pred = jnp.argmax(logits, axis=-1)
        tgt = jnp.argmax(by, axis=-1)
        acc = jnp.mean(pred == tgt)
        return None, (l, acc)
        
    _, (losses, accs) = lax.scan(eval_batch, None, (x_batched, y_batched))
    
    return float(jnp.mean(accs)), float(jnp.mean(losses))

def count_rnn_parameters(params: dict) -> int:
    """Count total number of parameters in RNN."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(params):
        total += leaf.size
    return total

def match_rnn_to_qspn(n_qspn_params: int, vocab_size: int, seq_len: int) -> RNNConfig:
    """Create RNNConfig with approximately matching parameter count."""
    best_config = None
    best_diff = float('inf')
    
    for hidden_size in [16, 32, 48, 64, 96, 128]:
        for n_layers in [1, 2, 3]:
            # Calculate parameter count
            n_params = (
                vocab_size * hidden_size +  # Embedding
                n_layers * (8 * hidden_size * hidden_size + 4 * hidden_size) +  # LSTM layers
                hidden_size * vocab_size + vocab_size  # Output
            )
            
            diff = abs(n_params - n_qspn_params)
            if diff < best_diff:
                best_diff = diff
                best_config = RNNConfig(
                    vocab_size=vocab_size,
                    hidden_size=hidden_size,
                    n_layers=n_layers,
                    max_seq_len=seq_len,
                    dropout=0.0
                )
    
    print(f"QSPN params: {n_qspn_params}")
    print(f"Matched RNN params: {n_qspn_params - best_diff} (diff: {best_diff})")
    print(f"Config: hidden_size={best_config.hidden_size}, n_layers={best_config.n_layers}")
    
    return best_config
