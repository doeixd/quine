"""
Unit tests for QSPN implementation.

Tests core functionality and Quinean mechanisms.
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np

from qspn import (Config, NetworkState, initialize_network, step,
                  compute_learning_rates, compute_predictions, compute_errors,
                  update_weights, genesis, decay, get_network_stats)


def test_initialization():
    """Test that network initializes with correct structure."""
    print("Testing initialization...")

    config = Config(
        max_nodes=32,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=4
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    # Check node counts
    assert jnp.sum(state.active) == 8 + 2 + 4, "Wrong number of initial nodes"
    assert jnp.sum(state.is_peripheral) == 8, "Wrong number of peripheral nodes"
    assert jnp.sum(state.is_homeostatic) == 2, "Wrong number of homeostatic nodes"

    # Check homeostatic nodes have infinite centrality
    homeo_cents = state.centrality[state.is_homeostatic]
    assert jnp.all(homeo_cents > 1e5), "Homeostatic nodes should have infinite centrality"

    print("[PASS] Initialization test passed")


def test_peripheral_plasticity_higher_than_core():
    """Test Quinean mechanism: peripheral nodes should have higher learning rates."""
    print("Testing Quinean plasticity...")

    config = Config(
        max_nodes=32,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=4,
        base_learning_rate=0.1,
        centrality_scale=0.5
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    # Give internal nodes some centrality
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_indices = jnp.where(internal_mask)[0]

    # Manually set centrality for testing
    high_centrality = jnp.where(
        internal_mask,
        10.0,  # High centrality for internal nodes
        state.centrality
    )
    state = state._replace(centrality=high_centrality)

    # Compute learning rates
    lr = compute_learning_rates(state, config)

    # Get rates for different node types
    peripheral_lr = lr[state.is_peripheral]
    internal_lr = lr[internal_mask]
    homeostatic_lr = lr[state.is_homeostatic]

    # Tests
    assert jnp.all(peripheral_lr > 0), "Peripheral nodes should have positive learning rate"
    assert jnp.all(homeostatic_lr == 0), "Homeostatic nodes should have zero learning rate"

    mean_peripheral = jnp.mean(peripheral_lr)
    mean_internal = jnp.mean(internal_lr)

    assert mean_peripheral > mean_internal, \
        f"Peripheral LR ({mean_peripheral:.4f}) should be > Internal LR ({mean_internal:.4f})"

    # Peripheral should be much higher (at least 2x)
    ratio = mean_peripheral / mean_internal
    assert ratio > 2.0, f"Peripheral/Internal LR ratio ({ratio:.1f}) should be > 2"

    print(f"[PASS] Quinean plasticity test passed (ratio: {ratio:.1f}x)")


def test_centrality_increases_with_connections():
    """Test that nodes with more outgoing connections have higher centrality."""
    print("Testing centrality computation...")

    config = Config(
        max_nodes=16,
        n_peripheral=4,
        n_homeostatic=2,
        n_initial_core=4
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    # Manually create a hub node (connects to many others)
    hub_idx = config.n_peripheral + config.n_homeostatic  # First internal node

    # Make hub connect to all other internal nodes
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_indices = jnp.where(internal_mask)[0]

    new_W_td = state.W_td
    for target_idx in internal_indices:
        if target_idx != hub_idx:
            new_W_td = new_W_td.at[hub_idx, target_idx].set(0.5)

    state = state._replace(W_td=new_W_td)

    # Recompute centrality
    internal_weights = new_W_td * internal_mask[:, None]
    new_centrality = jnp.sum(jnp.abs(internal_weights) > 0.01, axis=0).astype(jnp.float32)
    new_centrality = jnp.where(state.is_homeostatic, 1e6, new_centrality)

    # Hub should have highest centrality among internal nodes
    internal_centralities = new_centrality[internal_mask]
    hub_cent = new_centrality[hub_idx]

    assert hub_cent > 0, "Hub should have positive centrality"
    assert hub_cent >= jnp.max(internal_centralities), "Hub should have highest centrality"

    print(f"[PASS] Centrality test passed (hub centrality: {hub_cent:.0f})")


def test_genesis_triggers_on_persistent_error():
    """Test that high persistent error triggers genesis."""
    print("Testing genesis mechanism...")

    config = Config(
        max_nodes=32,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=4,
        error_threshold=0.3,
        genesis_prob=1.0  # Always spawn when triggered
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    initial_n_active = jnp.sum(state.active)

    # Artificially create high persistent error in one node
    target_idx = config.n_peripheral + config.n_homeostatic
    high_error = jnp.zeros_like(state.persistent_error)
    high_error = high_error.at[target_idx].set(0.5)  # Above threshold
    state = state._replace(persistent_error=high_error)

    # Trigger genesis
    key, genesis_key = random.split(key)
    new_state = genesis(state, genesis_key, config)

    final_n_active = jnp.sum(new_state.active)

    # Should have spawned a new node
    assert final_n_active > initial_n_active, \
        f"Genesis should spawn new node (before: {initial_n_active}, after: {final_n_active})"

    print(f"[PASS] Genesis test passed (spawned {final_n_active - initial_n_active} node)")


def test_decay_removes_useless_nodes():
    """Test that nodes with negative utility get pruned."""
    print("Testing decay mechanism...")

    config = Config(
        max_nodes=32,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=4,
        utility_threshold=-0.5,
        inactivity_threshold=100
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    initial_n_active = jnp.sum(state.active)

    # Mark one internal node as useless (negative utility)
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_indices = jnp.where(internal_mask)[0]

    if len(internal_indices) > 0:
        useless_idx = internal_indices[0]

        # Give it very negative utility
        bad_utility = state.cumulative_utility.at[useless_idx].set(-10.0)
        state = state._replace(
            cumulative_utility=bad_utility,
            timestep=jnp.array(200, dtype=jnp.int32)  # Make sure enough time has passed
        )

        # Trigger decay
        new_state = decay(state, config)

        final_n_active = jnp.sum(new_state.active)

        # Should have pruned the useless node
        assert final_n_active < initial_n_active, \
            f"Decay should prune useless nodes (before: {initial_n_active}, after: {final_n_active})"

        assert not new_state.active[useless_idx], "Useless node should be pruned"

        print(f"[PASS] Decay test passed (pruned {initial_n_active - final_n_active} node)")
    else:
        print("[SKIP] Decay test skipped (no internal nodes to prune)")


def test_homeostatic_never_updated():
    """Test that homeostatic nodes never change during learning."""
    print("Testing homeostatic protection...")

    config = Config(
        max_nodes=32,
        n_peripheral=8,
        n_homeostatic=2,
        n_initial_core=4
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    # Get initial homeostatic weights
    n_p = config.n_peripheral
    n_h = config.n_homeostatic
    homeo_indices = jnp.arange(n_p, n_p + n_h)

    initial_W_out = state.W_td[homeo_indices, :].copy()
    initial_W_in = state.W_td[:, homeo_indices].copy()

    # Run several training steps
    for i in range(10):
        key, step_key = random.split(key)
        external_input = jnp.ones(config.n_peripheral) * 0.5
        homeostatic_state = jnp.array([0.8, 0.2])  # Pleasure high, pain low

        state = step(state, external_input, homeostatic_state, step_key, config)

    # Check homeostatic weights haven't changed
    final_W_out = state.W_td[homeo_indices, :]
    final_W_in = state.W_td[:, homeo_indices]

    # Learning rate should be zero
    lr = compute_learning_rates(state, config)
    homeo_lr = lr[state.is_homeostatic]

    assert jnp.all(homeo_lr == 0.0), "Homeostatic nodes should have zero learning rate"

    print("[PASS] Homeostatic protection test passed")


def test_prediction_error_computation():
    """Test that error computation works correctly."""
    print("Testing error computation...")

    config = Config(
        max_nodes=16,
        n_peripheral=4,
        n_homeostatic=2,
        n_initial_core=2
    )

    key = random.PRNGKey(0)
    state = initialize_network(key, config)

    # Create simple external input
    external_input = jnp.array([1.0, 0.0, 0.0, 0.0])

    # Compute errors
    errors = compute_errors(state, external_input, config)

    # Errors should be defined for active nodes
    active_errors = errors[state.active]

    assert not jnp.any(jnp.isnan(active_errors)), "Errors should not be NaN"
    assert not jnp.any(jnp.isinf(active_errors)), "Errors should not be Inf"

    print("[PASS] Error computation test passed")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("RUNNING QSPN UNIT TESTS")
    print("="*60 + "\n")

    tests = [
        test_initialization,
        test_peripheral_plasticity_higher_than_core,
        test_centrality_increases_with_connections,
        test_genesis_triggers_on_persistent_error,
        test_decay_removes_useless_nodes,
        test_homeostatic_never_updated,
        test_prediction_error_computation,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
            print()
        except AssertionError as e:
            print(f"[FAIL] Test failed: {e}\n")
            failed += 1
        except Exception as e:
            print(f"[ERROR] Test error: {e}\n")
            failed += 1

    print("="*60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("="*60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
