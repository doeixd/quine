"""
Visualize QSPN Benchmark History
================================

Generates plots from the benchmark JSON results.
"""

import json
import matplotlib
matplotlib.use('Agg') # Force headless backend
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

def main():
    if not os.path.exists("results_benchmark/all_versions.json"):
        print("No results found. Run benchmark_all.py first.")
        return

    with open("results_benchmark/all_versions.json", "r") as f:
        data = json.load(f)
        
    df = pd.DataFrame(data)
    
    # Ensure order of versions
    version_order = ["v1", "v2", "v3", "v6", "v9", "v10", "v12", "v12b", "v13", "v13b", "v14", "Transformer"]
    df['version'] = pd.Categorical(df['version'], categories=version_order, ordered=True)
    
    os.makedirs("results_benchmark/plots", exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    
    # 1. Accuracy Comparison
    plt.figure(figsize=(14, 8))
    sns.barplot(data=df, x="version", y="final_accuracy", hue="task", palette="viridis")
    plt.title("Final Accuracy by Version and Task")
    plt.ylim(0, 1.05)
    plt.axhline(1/8, color='red', linestyle='--', label="Random Chance")
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()
    plt.savefig("results_benchmark/plots/accuracy.png", dpi=150)
    plt.close()
    
    # 2. Node/Parameter Efficiency
    # Parameters can be huge, so use log scale or separate plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.barplot(data=df, x="version", y="node_count", hue="task", ax=axes[0], palette="magma")
    axes[0].set_title("Active Node Count")
    axes[0].set_ylabel("Active Nodes")
    
    sns.barplot(data=df, x="version", y="training_time", hue="task", ax=axes[1], palette="coolwarm")
    axes[1].set_title("Training Time (s)")
    axes[1].set_ylabel("Seconds")
    
    plt.tight_layout()
    plt.savefig("results_benchmark/plots/efficiency.png", dpi=150)
    plt.close()
    
    # 3. Evolution Line Plot (Aggregated)
    plt.figure(figsize=(12, 6))
    # Filter out Transformer for the "Evolution" plot to focus on QSPN architecture
    qspn_df = df[df['version'] != 'Transformer']
    sns.lineplot(data=qspn_df, x="version", y="final_accuracy", hue="task", marker="o", linewidth=2.5)
    
    # Add Transformer as dashed lines
    tasks = df['task'].unique()
    colors = sns.color_palette()
    for i, task in enumerate(tasks):
        tf_acc = df[(df['version'] == 'Transformer') & (df['task'] == task)]['final_accuracy'].mean()
        plt.axhline(tf_acc, color=colors[i], linestyle='--', alpha=0.5, label=f"Transformer ({task})")
        
    plt.title("Evolution of QSPN Accuracy")
    plt.ylim(0, 1.05)
    # plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results_benchmark/plots/evolution.png", dpi=150)
    plt.close()
    
    print("Plots saved to results_benchmark/plots/")

if __name__ == "__main__":
    main()
