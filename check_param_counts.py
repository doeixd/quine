#!/usr/bin/env python3
"""Check actual param counts for each version."""
import jax
import jax.numpy as jnp
from jax import random
import sys

# Import versions
import qspn_v12 as v12
import qspn_v12b as v12b
import qspn_v13 as v13
import qspn_v13b as v13b
import qspn_v14 as v14

def count_params(state, version_name):
    """Estimate parameter count."""
    if version_name in ["v12", "v12b", "v13", "v13b"]:
        return state.W_td.size + state.W_bu.size
    if version_name == "v14":
        return state.W_receptive.size + state.W_action.size + \
               state.dendrite_A.size + state.dendrite_B.size
    return 0

# Create states with comparable configs
key = random.PRNGKey(42)

print("Parameter Counts (comparable configs):")
print("=" * 50)

# v12: total_nodes=128, active_k=32
config_v12 = v12.Config(total_nodes=128, n_symbols=8, active_k=32)
key, k = random.split(key)
state_v12 = v12.initialize_network(k, config_v12)
params_v12 = count_params(state_v12, "v12")
print(f"v12 (128 nodes, active_k=32):      {params_v12:,} params")

# v12b: total_nodes=128, base_k=32
config_v12b = v12b.Config(total_nodes=128, n_symbols=8, base_k=32)
key, k = random.split(key)
state_v12b = v12b.initialize_network(k, config_v12b)
params_v12b = count_params(state_v12b, "v12b")
print(f"v12b (128 nodes, base_k=32):       {params_v12b:,} params")

# v13: active_k=32
config_v13 = v13.Config(active_k=32, n_symbols=8)
key, k = random.split(key)
state_v13 = v13.initialize_network(k, config_v13)
params_v13 = count_params(state_v13, "v13")
print(f"v13 (active_k=32):                 {params_v13:,} params")

# v13b: n_columns=8, nodes_per_col=16, active_k_per_col=4
config_v13b = v13b.Config(n_columns=8, nodes_per_col=16, n_symbols=8, active_k_per_col=4)
key, k = random.split(key)
state_v13b = v13b.initialize_network(k, config_v13b)
params_v13b = count_params(state_v13b, "v13b")
print(f"v13b (8 cols x 16 nodes, k=4):     {params_v13b:,} params")

# v14: scaled down to match 128 nodes
config_v14 = v14.Config(
    d_model=128,
    n_dendrites=8,
    n_heads=2,
    active_k=16,
    n_symbols=8
)
key, k = random.split(key)
state_v14 = v14.initialize_network(k, config_v14)
params_v14 = count_params(state_v14, "v14")
print(f"v14 (8x8 dendrites, 2 heads):      {params_v14:,} params")

print("=" * 50)
avg_params = (params_v12 + params_v12b + params_v13 + params_v13b + params_v14) / 5
print(f"Average:                           {avg_params:,.0f} params")
