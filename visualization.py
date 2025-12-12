"""
Visualization utilities for QSPN.

Provides functions to visualize:
- Weight matrices
- Network graphs with centrality-based layout
- Centrality evolution over time
- Training dynamics dashboard
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np
import jax.numpy as jnp
from dataclasses import dataclass
from typing import List, Optional
import networkx as nx

# Import from qspn
import sys
sys.path.append('.')
from qspn import NetworkState, Config


@dataclass
class TrainingSnapshot:
    """Snapshot of network state during training."""
    timestep: int
    centralities: jnp.ndarray  # All node centralities
    active_mask: jnp.ndarray   # Which nodes are active
    mean_error: float
    n_active: int
    state: Optional[NetworkState] = None  # Full state for detailed analysis


def visualize_weights(state: NetworkState, config: Config, save_path: str):
    """
    Heatmap of top-down weight matrix showing:
    - Peripheral → Internal connections
    - Internal → Internal connections
    - Connections to Homeostatic nodes

    Args:
        state: Current network state
        config: Network configuration
        save_path: Path to save figure
    """
    # Extract weight matrix (only active nodes for cleaner visualization)
    W = np.array(state.W_td)
    active = np.array(state.active)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot heatmap with diverging colormap
    vmax = np.abs(W).max()
    im = ax.imshow(W, cmap='RdBu_r', aspect='auto',
                   vmin=-vmax, vmax=vmax, interpolation='nearest')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Weight Value')

    # Mark regions
    n_p = config.n_peripheral
    n_h = config.n_homeostatic
    n_core_start = n_p + n_h

    # Draw boundary boxes
    # Peripheral region
    rect1 = patches.Rectangle((0, 0), n_p, n_p, linewidth=2,
                               edgecolor='green', facecolor='none',
                               label='Peripheral')
    ax.add_patch(rect1)

    # Homeostatic region
    rect2 = patches.Rectangle((n_p, n_p), n_h, n_h, linewidth=2,
                               edgecolor='orange', facecolor='none',
                               label='Homeostatic')
    ax.add_patch(rect2)

    # Internal region
    n_internal = int(np.sum(active)) - n_p - n_h
    rect3 = patches.Rectangle((n_core_start, n_core_start),
                               n_internal, n_internal, linewidth=2,
                               edgecolor='purple', facecolor='none',
                               label='Internal')
    ax.add_patch(rect3)

    # Add grid lines at region boundaries
    ax.axhline(y=n_p, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(y=n_p + n_h, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=n_p, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=n_p + n_h, color='orange', linestyle='--', linewidth=1, alpha=0.5)

    # Labels
    ax.set_xlabel('Target Node', fontsize=12)
    ax.set_ylabel('Source Node', fontsize=12)
    ax.set_title('Top-Down Weight Matrix (W_td)\nGreen=Peripheral, Orange=Homeostatic, Purple=Internal',
                 fontsize=14, pad=20)

    # Add legend
    ax.legend(loc='upper left', bbox_to_anchor=(1.15, 1))

    # Add text annotations for regions
    ax.text(n_p/2, -2, 'Peripheral', ha='center', fontsize=10, color='green', weight='bold')
    ax.text(n_p + n_h/2, -2, 'H', ha='center', fontsize=10, color='orange', weight='bold')
    ax.text(n_core_start + n_internal/2, -2, 'Internal', ha='center', fontsize=10, color='purple', weight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def track_centrality_evolution(snapshots: List[TrainingSnapshot], save_path: str):
    """
    Plot centrality distribution evolution over time.
    Shows stacked histograms and tracks top-5 most central nodes.

    Args:
        snapshots: List of training snapshots
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Extract data
    timesteps = [s.timestep for s in snapshots]

    # Top plot: Centrality distribution over time (violin plot)
    centrality_data = []
    positions = []
    for i, snap in enumerate(snapshots):
        internal_mask = snap.active_mask & ~snap.state.is_peripheral & ~snap.state.is_homeostatic
        internal_cents = snap.centralities[internal_mask]
        if len(internal_cents) > 0:
            centrality_data.append(np.array(internal_cents))
            positions.append(snap.timestep)

    # Create violin plot
    if len(centrality_data) > 0:
        parts = ax1.violinplot(centrality_data, positions=positions, widths=max(timesteps)/len(timesteps)*0.8,
                               showmeans=True, showextrema=True)
        ax1.set_xlabel('Timestep', fontsize=12)
        ax1.set_ylabel('Centrality', fontsize=12)
        ax1.set_title('Centrality Distribution Evolution', fontsize=14)
        ax1.grid(True, alpha=0.3)

    # Bottom plot: Track top-5 most central nodes
    # Find top-5 nodes from final snapshot
    final_snap = snapshots[-1]
    internal_mask = final_snap.active_mask & ~final_snap.state.is_peripheral & ~final_snap.state.is_homeostatic
    internal_indices = np.where(internal_mask)[0]
    internal_cents = final_snap.centralities[internal_mask]

    if len(internal_cents) >= 5:
        top5_indices = internal_indices[np.argsort(internal_cents)[-5:]]

        # Track these nodes through time
        colors = plt.cm.viridis(np.linspace(0, 1, 5))
        for i, node_idx in enumerate(top5_indices):
            trajectory = []
            times = []
            for snap in snapshots:
                if snap.active_mask[node_idx]:
                    trajectory.append(snap.centralities[node_idx])
                    times.append(snap.timestep)
            if len(trajectory) > 0:
                ax2.plot(times, trajectory, 'o-', color=colors[i],
                        label=f'Node {node_idx}', linewidth=2, markersize=4)

        ax2.set_xlabel('Timestep', fontsize=12)
        ax2.set_ylabel('Centrality', fontsize=12)
        ax2.set_title('Top-5 Most Central Nodes (Trajectories)', fontsize=14)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_graph(state: NetworkState, config: Config, save_path: str):
    """
    Graph visualization with radial layout based on centrality.
    Core nodes at center, peripheral at edges.

    Args:
        state: Current network state
        config: Network configuration
        save_path: Path to save figure
    """
    # Build networkx graph
    G = nx.DiGraph()

    # Get active nodes
    active_indices = np.where(state.active)[0]
    W = np.array(state.W_td)
    centralities = np.array(state.centrality)

    # Add nodes
    for idx in active_indices:
        G.add_node(idx)

    # Add edges (only significant weights)
    weight_threshold = 0.05
    for i in active_indices:
        for j in active_indices:
            if abs(W[i, j]) > weight_threshold:
                G.add_edge(i, j, weight=W[i, j])

    # Calculate positions
    pos = {}
    n_p = config.n_peripheral
    n_h = config.n_homeostatic

    # Peripheral nodes: evenly spaced on outer circle
    for i in range(n_p):
        if i in active_indices:
            angle = 2 * np.pi * i / n_p
            pos[i] = (2.0 * np.cos(angle), 2.0 * np.sin(angle))

    # Homeostatic nodes: at top
    for i in range(n_h):
        idx = n_p + i
        if idx in active_indices:
            pos[idx] = (-0.3 + 0.6 * i / max(n_h - 1, 1), 2.5)

    # Internal nodes: radial position based on centrality
    internal_mask = state.active & ~state.is_peripheral & ~state.is_homeostatic
    internal_indices = np.where(internal_mask)[0]

    if len(internal_indices) > 0:
        internal_cents = centralities[internal_indices]
        max_cent = internal_cents.max() if len(internal_cents) > 0 else 1.0

        # Position internal nodes in spiral based on centrality
        for i, idx in enumerate(internal_indices):
            cent = centralities[idx]
            # Radius: higher centrality = closer to center
            radius = 1.8 * (1.0 - cent / max(max_cent, 1.0)) + 0.2
            # Angle: spread evenly
            angle = 2 * np.pi * i / len(internal_indices)
            pos[idx] = (radius * np.cos(angle), radius * np.sin(angle))

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 14))

    # Node colors based on type and centrality
    node_colors = []
    node_sizes = []
    for idx in G.nodes():
        if state.is_peripheral[idx]:
            node_colors.append('lightgreen')
            node_sizes.append(300)
        elif state.is_homeostatic[idx]:
            node_colors.append('gold')
            node_sizes.append(500)
        else:
            # Internal: color by centrality
            cent = centralities[idx]
            max_cent = centralities[internal_indices].max() if len(internal_indices) > 0 else 1.0
            intensity = cent / max(max_cent, 1.0)
            node_colors.append(plt.cm.YlOrRd(intensity))
            node_sizes.append(200 + 300 * intensity)

    # Edge colors and widths
    edges = G.edges()
    edge_colors = []
    edge_widths = []
    for (i, j) in edges:
        w = W[i, j]
        edge_colors.append('blue' if w > 0 else 'red')
        edge_widths.append(abs(w) * 3)

    # Draw
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                          ax=ax, alpha=0.8, edgecolors='black', linewidths=1.5)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                          ax=ax, alpha=0.4, arrows=True, arrowsize=10,
                          connectionstyle='arc3,rad=0.1')

    # Labels for peripheral and homeostatic only
    labels = {}
    for idx in active_indices:
        if state.is_peripheral[idx]:
            labels[idx] = f'P{idx}'
        elif state.is_homeostatic[idx]:
            labels[idx] = 'H' + ('plea' if idx == n_p else 'pain')

    nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightgreen', edgecolor='black', label='Peripheral'),
        Patch(facecolor='gold', edgecolor='black', label='Homeostatic'),
        Patch(facecolor='yellow', edgecolor='black', label='Internal (low centrality)'),
        Patch(facecolor='darkred', edgecolor='black', label='Internal (high centrality)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    ax.set_title(f'Network Graph (n={len(active_indices)} nodes)\nLayout: Centrality-based Radial',
                fontsize=16, pad=20)
    ax.axis('off')
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-2.8, 3.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_dashboard(history: dict, save_path: str):
    """
    Create 2x3 subplot figure showing training dynamics.

    Args:
        history: Dictionary containing training metrics
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    epochs = range(len(history['error']))

    # 1. Top-left: Error over time
    ax = axes[0, 0]
    ax.plot(epochs, history['error'], 'o-', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean Squared Error')
    ax.set_title('Error Over Time')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # 2. Top-middle: Node count
    ax = axes[0, 1]
    ax.plot(epochs, history['n_nodes'], 'o-', linewidth=2, markersize=4, color='green')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Active Nodes')
    ax.set_title('Network Size (Growth/Decay)')
    ax.grid(True, alpha=0.3)

    # 3. Top-right: Centrality stats
    ax = axes[0, 2]
    ax.plot(epochs, history['mean_centrality'], 'o-', label='Mean', linewidth=2, markersize=4)
    ax.plot(epochs, history['max_centrality'], 's--', label='Max', linewidth=2, markersize=4)
    if 'std_centrality' in history:
        ax.fill_between(epochs,
                        np.array(history['mean_centrality']) - np.array(history.get('std_centrality', [0]*len(epochs))),
                        np.array(history['mean_centrality']) + np.array(history.get('std_centrality', [0]*len(epochs))),
                        alpha=0.3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Centrality')
    ax.set_title('Centrality Statistics')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Bottom-left: Learning rate distribution
    ax = axes[1, 0]
    if 'peripheral_lr' in history and 'internal_lr' in history:
        positions = [1, 2]
        data = [history['peripheral_lr'], history['internal_lr']]
        bp = ax.boxplot(data, positions=positions, labels=['Peripheral', 'Internal'],
                       patch_artist=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        bp['boxes'][1].set_facecolor('lightcoral')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Distribution')
        ax.grid(True, alpha=0.3, axis='y')

    # 5. Bottom-middle: Weight magnitude distribution
    ax = axes[1, 1]
    if 'weight_magnitudes' in history:
        # Plot histogram for first, middle, and last epoch
        n_epochs = len(epochs)
        for i, epoch_idx in enumerate([0, n_epochs//2, n_epochs-1]):
            if epoch_idx < len(history['weight_magnitudes']):
                weights = history['weight_magnitudes'][epoch_idx]
                ax.hist(weights, bins=30, alpha=0.5, label=f'Epoch {epoch_idx}')
        ax.set_xlabel('|Weight|')
        ax.set_ylabel('Count')
        ax.set_title('Weight Magnitude Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 6. Bottom-right: Activation sparsity
    ax = axes[1, 2]
    if 'activation_sparsity' in history:
        ax.plot(epochs, history['activation_sparsity'], 'o-', linewidth=2, markersize=4, color='purple')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Fraction Active (>0.1)')
        ax.set_title('Activation Sparsity')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])

    plt.suptitle('QSPN Training Dynamics Dashboard', fontsize=18, y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def animate_training(snapshots: List[TrainingSnapshot], save_path: str, fps: int = 5):
    """
    Create animation showing network evolution over time.

    Args:
        snapshots: List of training snapshots
        save_path: Path to save animation (MP4 or GIF)
        fps: Frames per second
    """
    print(f"Creating animation with {len(snapshots)} frames...")

    fig, ax = plt.subplots(figsize=(12, 12))

    def update(frame_idx):
        ax.clear()
        snap = snapshots[frame_idx]

        # Similar to visualize_graph but for current snapshot
        # (Implementation simplified - reuse visualize_graph logic here)
        ax.set_title(f'Network Evolution - Timestep {snap.timestep}\n' +
                    f'Active Nodes: {snap.n_active} | Mean Error: {snap.mean_error:.4f}',
                    fontsize=14)
        ax.axis('off')

    anim = FuncAnimation(fig, update, frames=len(snapshots), interval=1000/fps)

    if save_path.endswith('.gif'):
        anim.save(save_path, writer='pillow', fps=fps)
    else:
        anim.save(save_path, writer='ffmpeg', fps=fps)

    plt.close()
    print(f"Animation saved to {save_path}")
