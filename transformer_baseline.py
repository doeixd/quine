"""
Minimal Transformer implementation in JAX for sequence prediction baseline.

Provides a fair comparison to QSPN by matching parameter count.
"""

import jax
import jax.numpy as jnp
from jax import random, jit
from typing import NamedTuple, Tuple
import optax
from functools import partial


class TransformerConfig(NamedTuple):
    """Hyperparameters for the transformer."""
    vocab_size: int = 8
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 64
    dropout: float = 0.0


def init_linear(key: jnp.ndarray, in_dim: int, out_dim: int) -> dict:
    """Initialize linear layer parameters."""
    k1, k2 = random.split(key)
    scale = jnp.sqrt(2.0 / in_dim)
    W = random.normal(k1, (in_dim, out_dim)) * scale
    b = jnp.zeros(out_dim)
    return {'W': W, 'b': b}


def linear(x: jnp.ndarray, params: dict) -> jnp.ndarray:
    """Apply linear transformation."""
    return x @ params['W'] + params['b']


def layer_norm(x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    """Layer normalization."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps)


def init_attention(key: jnp.ndarray, d_model: int, n_heads: int) -> dict:
    """Initialize multi-head attention parameters."""
    keys = random.split(key, 4)
    return {
        'q': init_linear(keys[0], d_model, d_model),
        'k': init_linear(keys[1], d_model, d_model),
        'v': init_linear(keys[2], d_model, d_model),
        'out': init_linear(keys[3], d_model, d_model),
    }


def attention(x: jnp.ndarray, params: dict, config: TransformerConfig,
              mask: jnp.ndarray = None) -> jnp.ndarray:
    """
    Multi-head self-attention.

    Args:
        x: [seq_len, d_model]
        params: Attention parameters
        config: Configuration
        mask: Causal mask [seq_len, seq_len]

    Returns:
        [seq_len, d_model]
    """
    # Handle batch dimension
    if x.ndim == 3:
        batch_size, seq_len, d_model = x.shape
        # Flatten batch for linear projections, then reshape back
        # Or better: use dot_general. But here we just used dense matricies.
        # Simplest fix: Just allow linear to broadcast? 
        # linear() defined as x @ W + b.
        # If x is [B, L, D] and W is [D, Out], then [B, L, Out] works automatically in JAX.
        
        # BUT we need to handle reshaping logic below.
    else:
        seq_len, d_model = x.shape
        batch_size = None
    head_dim = d_model // config.n_heads

    # Project to Q, K, V
    Q = linear(x, params['q'])  # [seq_len, d_model]
    K = linear(x, params['k'])
    V = linear(x, params['v'])

    # Reshape to [n_heads, seq_len, head_dim]
    # Reshape to [n_heads, seq_len, head_dim] OR [batch, n_heads, seq_len, head_dim]
    if batch_size is None:
        Q = Q.reshape(seq_len, config.n_heads, head_dim).transpose(1, 0, 2)
        K = K.reshape(seq_len, config.n_heads, head_dim).transpose(1, 0, 2)
        V = V.reshape(seq_len, config.n_heads, head_dim).transpose(1, 0, 2)
        
        # Scaled dot-product attention
        scores = jnp.einsum('hqd,hkd->hqk', Q, K) / jnp.sqrt(head_dim)
        
        if mask is not None:
             scores = jnp.where(mask[None, :, :], scores, -1e9)
             
        attn_weights = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum('hqk,hkd->hqd', attn_weights, V)
        out = out.transpose(1, 0, 2).reshape(seq_len, d_model)
        
    else:
        # [Batch, Seq, Heads, Dim] -> [Batch, Heads, Seq, Dim]
        Q = Q.reshape(batch_size, seq_len, config.n_heads, head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, config.n_heads, head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, config.n_heads, head_dim).transpose(0, 2, 1, 3)
        
        # [Batch, Heads, Query, Key]
        scores = jnp.einsum('bhqd,bhkd->bhqk', Q, K) / jnp.sqrt(head_dim)
        
        if mask is not None:
            # Mask: [Seq, Seq] -> Broadcast to [Batch, Heads, Seq, Seq]
            scores = jnp.where(mask[None, None, :, :], scores, -1e9)
            
        attn_weights = jax.nn.softmax(scores, axis=-1)
        
        # [Batch, Heads, Seq, Dim]
        out = jnp.einsum('bhqk,bhkd->bhqd', attn_weights, V)
        
        # Back to [Batch, Seq, D_model]
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model)

    # Output projection
    out = linear(out, params['out'])

    return out


def init_feedforward(key: jnp.ndarray, d_model: int, d_ff: int) -> dict:
    """Initialize feedforward layer parameters."""
    k1, k2 = random.split(key)
    return {
        'w1': init_linear(k1, d_model, d_ff),
        'w2': init_linear(k2, d_ff, d_model),
    }


def feedforward(x: jnp.ndarray, params: dict) -> jnp.ndarray:
    """Feedforward network with GELU activation."""
    h = linear(x, params['w1'])
    h = jax.nn.gelu(h)
    return linear(h, params['w2'])


def init_transformer_layer(key: jnp.ndarray, config: TransformerConfig) -> dict:
    """Initialize one transformer layer."""
    k1, k2 = random.split(key)
    return {
        'attn': init_attention(k1, config.d_model, config.n_heads),
        'ff': init_feedforward(k2, config.d_model, config.d_ff),
    }


def transformer_layer(x: jnp.ndarray, params: dict, config: TransformerConfig,
                     mask: jnp.ndarray) -> jnp.ndarray:
    """One transformer layer with residual connections and layer norm."""
    # Self-attention with residual
    attn_out = attention(x, params['attn'], config, mask)
    x = layer_norm(x + attn_out)

    # Feedforward with residual
    ff_out = feedforward(x, params['ff'])
    x = layer_norm(x + ff_out)

    return x


def init_transformer(key: jnp.ndarray, config: TransformerConfig) -> dict:
    """Initialize all transformer parameters."""
    keys = random.split(key, config.n_layers + 3)

    # Token embeddings
    token_embed = random.normal(keys[0], (config.vocab_size, config.d_model)) * 0.02

    # Positional embeddings
    pos_embed = random.normal(keys[1], (config.max_seq_len, config.d_model)) * 0.02

    # Transformer layers
    layers = []
    for i in range(config.n_layers):
        layers.append(init_transformer_layer(keys[2 + i], config))

    # Output head
    output_head = init_linear(keys[-1], config.d_model, config.vocab_size)

    return {
        'token_embed': token_embed,
        'pos_embed': pos_embed,
        'layers': layers,
        'output': output_head,
    }


@partial(jit, static_argnums=(2,))
def transformer_forward(params: dict, x: jnp.ndarray, config: TransformerConfig) -> jnp.ndarray:
    """
    Forward pass through transformer.

    Args:
        params: Model parameters
        x: [seq_len] integer tokens
        config: Configuration

    Returns:
        [seq_len, vocab_size] logits
    """
    seq_len = x.shape[0]

    # Embed tokens
    token_embeds = params['token_embed'][x]  # [seq_len, d_model]

    # Add positional embeddings
    # pos_embed: [max_seq_len, d_model]
    # token_embeds: [batch_size, seq_len, d_model] OR [seq_len, d_model] (if unbatched)
    
    # Handle batch dimension if present
    if x.ndim == 2: # [batch_size, seq_len]
        batch_size, seq_len = x.shape
        pos_embeds = params['pos_embed'][:seq_len] # [seq_len, d_model]
        pos_embeds = pos_embeds[None, :, :] # Broadcast: [1, seq_len, d_model]
    else: # [seq_len]
        seq_len = x.shape[0]
        pos_embeds = params['pos_embed'][:seq_len] # [seq_len, d_model]

    h = token_embeds + pos_embeds

    # Create causal mask (can only attend to past)
    mask = jnp.tril(jnp.ones((seq_len, seq_len)))

    # Apply transformer layers
    for layer_params in params['layers']:
        h = transformer_layer(h, layer_params, config, mask)

    # Output projection
    logits = linear(h, params['output'])  # [seq_len, vocab_size]

    return logits


@partial(jit, static_argnums=(3,))
def transformer_loss(params: dict, x: jnp.ndarray, y: jnp.ndarray,
                    config: TransformerConfig) -> jnp.ndarray:
    """
    Compute cross-entropy loss.

    Args:
        params: Model parameters
        x: [seq_len] input tokens
        y: [seq_len] target tokens
        config: Configuration

    Returns:
        Scalar loss
    """
    logits = transformer_forward(params, x, config)
    log_probs = jax.nn.log_softmax(logits, axis=-1)

    # Cross-entropy: -sum(y * log(pred))
    # y is one-hot, so we can just index
    loss = -jnp.mean(jnp.sum(y * log_probs, axis=-1))

    return loss


def train_transformer(key: jnp.ndarray, inputs: jnp.ndarray, targets: jnp.ndarray,
                     config: TransformerConfig, n_epochs: int = 20,
                     learning_rate: float = 0.001, batch_size: int = 32) -> Tuple[dict, dict]:
    """
    Train transformer on sequence prediction task.

    Args:
        key: Random key
        inputs: [n_steps, vocab_size] one-hot inputs
        targets: [n_steps, vocab_size] one-hot targets
        config: Transformer configuration
        n_epochs: Number of training epochs
        learning_rate: Adam learning rate
        batch_size: Batch size for training

    Returns:
        (final_params, history)
    """
    # Initialize model
    key, init_key = random.split(key)
    params = init_transformer(init_key, config)

    # Convert one-hot to indices for transformer input
    input_indices = jnp.argmax(inputs, axis=-1)

    # Initialize optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    # Training loop
    history = {
        'loss': [],
        'accuracy': []
    }

    # Compute gradients and update
    @jit
    def train_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(transformer_loss)(params, x, y, config)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    n_steps = len(input_indices)
    window_len = min(n_steps, config.max_seq_len)
    
    # 1. Create sliding windows FIRST (Preserve temporal structure)
    # This fixes the "Bag of Words" bug where we shuffled indices before windowing.
    windows_x = []
    windows_y = []
    
    # If sequence is shorter than window, just take one window
    if n_steps <= window_len:
        windows_x.append(input_indices)
        windows_y.append(targets)
    else:
        # Sliding window with stride 1 for maximum data efficiency
        for i in range(n_steps - window_len + 1):
            windows_x.append(input_indices[i : i + window_len])
            windows_y.append(targets[i : i + window_len])
            
    windows_x = jnp.stack(windows_x) # [n_windows, window_len]
    windows_y = jnp.stack(windows_y) # [n_windows, window_len, vocab_size]
    
    n_windows = windows_x.shape[0]

    for epoch in range(n_epochs):
        key, subkey = random.split(key)

        # 2. Shuffle the WINDOWS, not the time steps inside them
        perm = random.permutation(subkey, n_windows)
        shuffled_inputs = windows_x[perm]
        shuffled_targets = windows_y[perm]

        epoch_losses = []

        # Train on batches of windows
        for start_idx in range(0, n_windows, batch_size):
            end_idx = min(start_idx + batch_size, n_windows)
            
            x_batch = shuffled_inputs[start_idx:end_idx]
            y_batch = shuffled_targets[start_idx:end_idx]

            params, opt_state, loss = train_step(params, opt_state, x_batch, y_batch)
            epoch_losses.append(float(loss))

        # Evaluate on full sequence (in batches to avoid OOM/Shape errors)
        final_loss = 0.0
        accuracy = 0.0
        eval_steps = 0
        
        # Validation: We can just stream the Sliding Windows sequentially without shuffle
        # to get a smooth estimate, or better yet, evaluate on the continuous sequence
        # batched as we did before.
        # Ideally, we check generalization. But here we check "train/test" consistency.
        # We'll use the sliding windows for validation too to be consistent.
        
        for start_idx in range(0, n_windows, batch_size):
            end_idx = min(start_idx + batch_size, n_windows)
            
            x_batch = windows_x[start_idx:end_idx]
            y_batch = windows_y[start_idx:end_idx]
            
            # Loss
            l = transformer_loss(params, x_batch, y_batch, config)
            final_loss += float(l)
            
            # Acc
            logits = transformer_forward(params, x_batch, config)
            pred_indices = jnp.argmax(logits, axis=-1)
            target_indices = jnp.argmax(y_batch, axis=-1)
            acc = jnp.mean(pred_indices == target_indices)
            accuracy += float(acc)
            
            eval_steps += 1
            
        final_loss /= max(1, eval_steps)
        accuracy /= max(1, eval_steps)

        history['loss'].append(float(final_loss))
        history['accuracy'].append(float(accuracy))

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs}: Loss={final_loss:.4f}, Acc={accuracy:.3f}")

    return params, history


def evaluate_transformer(params: dict, test_inputs: jnp.ndarray,
                        test_targets: jnp.ndarray, config: TransformerConfig) -> Tuple[float, float]:
    """Evaluate transformer on test data (separate from training).

    Returns: (accuracy, loss)
    """
    # Create windows from test data
    test_indices = jnp.argmax(test_inputs, axis=-1)

    n_steps = len(test_indices)
    window_len = min(n_steps, config.max_seq_len)

    windows_x = []
    windows_y = []

    if n_steps <= window_len:
        windows_x.append(test_indices)
        windows_y.append(test_targets)
    else:
        for i in range(n_steps - window_len + 1):
            windows_x.append(test_indices[i : i + window_len])
            windows_y.append(test_targets[i : i + window_len])

    windows_x = jnp.stack(windows_x)
    windows_y = jnp.stack(windows_y)
    n_windows = windows_x.shape[0]

    # Evaluate in batches
    batch_size = 32
    total_loss = 0.0
    total_accuracy = 0.0
    eval_steps = 0

    for start_idx in range(0, n_windows, batch_size):
        end_idx = min(start_idx + batch_size, n_windows)

        x_batch = windows_x[start_idx:end_idx]
        y_batch = windows_y[start_idx:end_idx]

        # Loss
        l = transformer_loss(params, x_batch, y_batch, config)
        total_loss += float(l)

        # Accuracy
        logits = transformer_forward(params, x_batch, config)
        pred_indices = jnp.argmax(logits, axis=-1)
        target_indices = jnp.argmax(y_batch, axis=-1)
        acc = jnp.mean(pred_indices == target_indices)
        total_accuracy += float(acc)

        eval_steps += 1

    final_loss = total_loss / max(1, eval_steps)
    final_accuracy = total_accuracy / max(1, eval_steps)

    return final_accuracy, final_loss


def count_transformer_parameters(params: dict) -> int:
    """Count total number of parameters in transformer."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(params):
        total += leaf.size
    return total


def match_transformer_to_qspn(n_qspn_params: int, vocab_size: int, seq_len: int) -> TransformerConfig:
    """
    Create TransformerConfig with approximately matching parameter count.

    Args:
        n_qspn_params: Number of parameters in QSPN
        vocab_size: Vocabulary size

    Returns:
        Matched TransformerConfig
    """
    # Binary search for best matching config
    # Try different d_model values
    best_config = None
    best_diff = float('inf')

    for d_model in [8, 16, 24, 32, 48, 64]:
        for n_layers in [1, 2, 3]:
            for n_heads in [1, 2, 4]:
                if d_model % n_heads != 0:
                    continue

                d_ff = d_model * 2

                config = TransformerConfig(
                     vocab_size=vocab_size,
                     d_model=d_model,
                     n_heads=n_heads,
                     n_layers=n_layers,
                     d_ff=d_ff,
                     max_seq_len=seq_len,
                     dropout=0.0
                 )

                n_params = (
                    vocab_size * d_model +  # Token embed
                    config.max_seq_len * d_model +  # Pos embed
                    n_layers * (4 * d_model * d_model + 2 * d_model * d_ff) +  # Layers
                    d_model * vocab_size  # Output
                )

                diff = abs(n_params - n_qspn_params)
                if diff < best_diff:
                    best_diff = diff
                    best_config = config

    print(f"QSPN params: {n_qspn_params}")
    print(f"Matched Transformer params: {n_qspn_params - best_diff} (diff: {best_diff})")
    print(f"Config: d_model={best_config.d_model}, n_layers={best_config.n_layers}, "
          f"n_heads={best_config.n_heads}, d_ff={best_config.d_ff}")

    return best_config
