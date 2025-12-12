"""Debug: Why does learning B hurt A when they use different nodes?"""

from qspn_v7_weight_protection import Config, initialize_network, step, settle, get_output_predictions
from jax import random
import jax.numpy as jnp

config = Config(max_nodes=50, n_symbols=8, n_initial_core=8, importance_protection=0.0)
key = random.PRNGKey(42)
key, init_key = random.split(key)
state = initialize_network(init_key, config)

# Train A (input 0,1,2,3 -> output 1,2,3,0)
for i in range(200):
    key, step_key = random.split(key)
    pos = i % 4
    c = jnp.zeros(8).at[pos].set(1.0)
    t = jnp.zeros(8).at[(pos+1)%4].set(1.0)
    state = step(state, c, t, jnp.array([0.5, 0.5]), config, step_key)

# Test A: input 0 should predict output 1
c = jnp.zeros(8).at[0].set(1.0)
t = jnp.zeros(8).at[1].set(1.0)
new_values = state.values.at[:8].set(c)
new_values = new_values.at[16:18].set(jnp.array([0.5, 0.5]))
test_state = state._replace(values=new_values, prev_values=state.values)
test_state = settle(test_state, t, config)

output_preds = get_output_predictions(test_state, config)
print("After phase A, input 0:")
print(f"  All outputs: {' '.join([f'{float(x):.3f}' for x in output_preds])}")
print(f"  Predicted: {int(jnp.argmax(output_preds))}, Target: 1")

# Save weights for A's internal->output connections
W_after_a = state.W_td.copy()

# Train B (input 4,5,6,7 -> output 5,6,7,4)
for i in range(200):
    key, step_key = random.split(key)
    pos = i % 4
    c = jnp.zeros(8).at[pos + 4].set(1.0)
    t = jnp.zeros(8).at[((pos+1)%4) + 4].set(1.0)
    state = step(state, c, t, jnp.array([0.5, 0.5]), config, step_key)

# Test A again: input 0 should still predict output 1
c = jnp.zeros(8).at[0].set(1.0)
t = jnp.zeros(8).at[1].set(1.0)
new_values = state.values.at[:8].set(c)
new_values = new_values.at[16:18].set(jnp.array([0.5, 0.5]))
test_state = state._replace(values=new_values, prev_values=state.values)
test_state = settle(test_state, t, config)

output_preds_after_b = get_output_predictions(test_state, config)
print("\nAfter phase B, input 0:")
print(f"  All outputs: {' '.join([f'{float(x):.3f}' for x in output_preds_after_b])}")
print(f"  Predicted: {int(jnp.argmax(output_preds_after_b))}, Target: 1")

# Check what changed in the weights
print("\n\nWeight changes in internal->output (internal nodes 18-25 -> outputs 8-15):")
for i in range(18, 26):
    for o in range(8, 16):
        before = float(W_after_a[i, o])
        after = float(state.W_td[i, o])
        change = abs(after - before)
        if change > 0.05:
            print(f"  {i}->{o}: {before:.3f} -> {after:.3f} (change={change:.3f})")

# Check which internals activate for input 0 vs input 4
print("\n\nInternal node activations:")
for inp in [0, 4]:
    c = jnp.zeros(8).at[inp].set(1.0)
    new_values = state.values.at[:8].set(c)
    new_values = new_values.at[16:18].set(jnp.array([0.5, 0.5]))
    test_state = state._replace(values=new_values, prev_values=state.values)
    test_state = settle(test_state, jnp.zeros(8), config)
    internals = test_state.values[18:26]
    active = [i+18 for i, v in enumerate(internals) if v > 0.1]
    print(f"  Input {inp}: active internals = {active}")
