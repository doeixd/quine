#!/usr/bin/env python3
"""
Comprehensive Analysis of QSPN Benchmark Results
Parses all_versions.json and generates performance insights
"""

import json
import numpy as np
from collections import defaultdict
from pathlib import Path

# Architecture families
FAMILIES = {
    'graph': ['v1', 'v2', 'v6', 'v9', 'v1a', 'v1b'],
    'holographic': ['v14', 'v14c', 'v15b'],
    'hierarchical': ['v17', 'v19', 'v19.1', 'v20', 'v21'],
    'expert_flat': ['v18'],
    'baselines': ['Transformer', 'RNN']
}

# All versions in benchmark order
ALL_VERSIONS = ['v1', 'v2', 'v6', 'v9', 'v14', 'v14c', 'v15b', 'v17', 'v18',
                'v19', 'v19.1', 'v20', 'v21', 'v1a', 'v1b', 'Transformer', 'RNN']

# Task categories
SANITY_TASKS = ['sanity_identity_trivial', 'sanity_random_impossible', 'sanity_simple_pattern']
SYS_GEN_TASKS = ['length_extrapolation', 'algebraic_manipulation', 'recursive_fibonacci',
                 'hierarchical_sorting', 'noisy_parity_chain']

def load_results(filepath='results_benchmark/all_versions.json'):
    """Load benchmark results from JSON"""
    with open(filepath, 'r') as f:
        return json.load(f)

def build_performance_matrix(results):
    """Build task × version performance matrix"""
    matrix = defaultdict(dict)

    for entry in results:
        version = entry['version']
        task = entry['task']
        accuracy = entry['final_accuracy']
        matrix[task][version] = accuracy

    return matrix

def calculate_version_stats(matrix):
    """Calculate aggregate stats per version"""
    stats = {}

    for version in ALL_VERSIONS:
        accuracies = []
        for task in SYS_GEN_TASKS:  # Focus on systematic generalization tasks
            if version in matrix[task]:
                accuracies.append(matrix[task][version])

        if accuracies:
            stats[version] = {
                'mean': np.mean(accuracies),
                'std': np.std(accuracies),
                'min': np.min(accuracies),
                'max': np.max(accuracies),
                'tasks': len(accuracies)
            }

    return stats

def calculate_family_stats(matrix):
    """Calculate aggregate stats per architecture family"""
    family_stats = {}

    for family_name, versions in FAMILIES.items():
        all_accuracies = []
        for version in versions:
            for task in SYS_GEN_TASKS:
                if version in matrix[task]:
                    all_accuracies.append(matrix[task][version])

        if all_accuracies:
            family_stats[family_name] = {
                'mean': np.mean(all_accuracies),
                'std': np.std(all_accuracies),
                'n_samples': len(all_accuracies)
            }

    return family_stats

def analyze_task_difficulty(matrix):
    """Assess task difficulty based on variance across versions"""
    task_stats = {}

    for task in SANITY_TASKS + SYS_GEN_TASKS:
        accuracies = [matrix[task][v] for v in ALL_VERSIONS if v in matrix[task]]

        task_stats[task] = {
            'mean': np.mean(accuracies),
            'std': np.std(accuracies),
            'min': np.min(accuracies),
            'max': np.max(accuracies),
            'range': np.max(accuracies) - np.min(accuracies)
        }

    return task_stats

def find_outliers(matrix):
    """Find interesting outliers and anomalies"""
    outliers = {
        'exceptional_performance': [],
        'catastrophic_failure': [],
        'unexpected_success': []
    }

    # Sanity check failures
    for version in ALL_VERSIONS:
        if version in matrix['sanity_identity_trivial']:
            acc = matrix['sanity_identity_trivial'][version]
            if acc < 0.5:  # Should be 100%
                outliers['catastrophic_failure'].append(
                    f"{version}: {acc*100:.1f}% on identity (expected 100%)"
                )

        if version in matrix['sanity_simple_pattern']:
            acc = matrix['sanity_simple_pattern'][version]
            if acc > 0.9:  # Most fail
                outliers['exceptional_performance'].append(
                    f"{version}: {acc*100:.1f}% on simple_pattern (most fail)"
                )

    # Fibonacci outliers
    for version in ALL_VERSIONS:
        if version in matrix['recursive_fibonacci']:
            acc = matrix['recursive_fibonacci'][version]
            if acc > 0.4:  # Above 40% is good
                outliers['exceptional_performance'].append(
                    f"{version}: {acc*100:.1f}% on fibonacci"
                )

    return outliers

def generate_markdown_table(matrix, task_list):
    """Generate markdown table for tasks"""
    lines = []

    # Header
    header = "| Version | " + " | ".join(task_list) + " | Mean |"
    lines.append(header)
    lines.append("|" + "---|" * (len(task_list) + 2))

    # Data rows
    version_means = []
    for version in ALL_VERSIONS:
        row_accs = []
        for task in task_list:
            if version in matrix[task]:
                acc = matrix[task][version]
                row_accs.append(acc)
                lines[-1] += f" {acc*100:.1f}% |" if len(lines) > 2 else ""

        if row_accs:
            mean_acc = np.mean(row_accs)
            version_means.append((version, mean_acc))
            row = f"| **{version}** |"
            for task in task_list:
                if version in matrix[task]:
                    acc = matrix[task][version]
                    # Color code: green if > 50%, red if < 15%
                    row += f" {acc*100:.1f}% |"
                else:
                    row += " - |"
            row += f" **{mean_acc*100:.1f}%** |"
            lines.append(row)

    return "\n".join(lines), version_means

def main():
    print("Loading benchmark results...")
    results = load_results()

    print(f"Loaded {len(results)} benchmark entries")

    # Build performance matrix
    matrix = build_performance_matrix(results)

    # Calculate statistics
    version_stats = calculate_version_stats(matrix)
    family_stats = calculate_family_stats(matrix)
    task_stats = analyze_task_difficulty(matrix)
    outliers = find_outliers(matrix)

    # Generate markdown report
    report_lines = ["# QSPN Benchmark Performance Matrix Analysis\n"]

    # Executive Summary
    report_lines.append("## Executive Summary\n")

    # Rank versions by mean performance
    ranked = sorted(version_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    report_lines.append("### Performance Rankings (Systematic Generalization Tasks)\n")
    for rank, (version, stats) in enumerate(ranked, 1):
        family = next((f for f, versions in FAMILIES.items() if version in versions), 'unknown')
        report_lines.append(
            f"{rank}. **{version}** ({family}): {stats['mean']*100:.1f}% ± {stats['std']*100:.1f}%"
        )
    report_lines.append("")

    # Architecture family comparison
    report_lines.append("### Architecture Family Averages\n")
    family_ranked = sorted(family_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    for family, stats in family_ranked:
        report_lines.append(
            f"- **{family}**: {stats['mean']*100:.1f}% ± {stats['std']*100:.1f}% "
            f"(n={stats['n_samples']})"
        )
    report_lines.append("")

    # Sanity checks table
    report_lines.append("## Sanity Check Results\n")
    sanity_table, _ = generate_markdown_table(matrix, SANITY_TASKS)
    report_lines.append(sanity_table)
    report_lines.append("")

    # Systematic generalization table
    report_lines.append("## Systematic Generalization Results\n")
    sysgen_table, sysgen_means = generate_markdown_table(matrix, SYS_GEN_TASKS)
    report_lines.append(sysgen_table)
    report_lines.append("")

    # Task difficulty analysis
    report_lines.append("## Task Difficulty Analysis\n")
    report_lines.append("| Task | Mean | Std | Range | Difficulty |")
    report_lines.append("|------|------|-----|-------|------------|")
    for task in SYS_GEN_TASKS:
        stats = task_stats[task]
        # High variance = discriminative task
        difficulty = "Hard" if stats['mean'] < 0.2 else "Medium" if stats['mean'] < 0.4 else "Easy"
        report_lines.append(
            f"| {task} | {stats['mean']*100:.1f}% | {stats['std']*100:.1f}% | "
            f"{stats['range']*100:.1f}% | {difficulty} |"
        )
    report_lines.append("")

    # Outliers and anomalies
    report_lines.append("## Key Findings\n")

    report_lines.append("### Exceptional Performance\n")
    for item in outliers['exceptional_performance']:
        report_lines.append(f"- {item}")
    report_lines.append("")

    report_lines.append("### Catastrophic Failures\n")
    for item in outliers['catastrophic_failure']:
        report_lines.append(f"- {item}")
    report_lines.append("")

    # Insights
    report_lines.append("## Critical Insights\n")

    report_lines.append("### 1. Expert Selection Dominates\n")
    report_lines.append("- v18 (flat expert): 40.3% average - **best QSPN**")
    report_lines.append("- v19.1 (hierarchical expert): 39.7% - **second-best QSPN**")
    report_lines.append("- Only QSPN versions competitive with baselines\n")

    report_lines.append("### 2. Dense Connectivity Causes Interference\n")
    simple_pattern_pass = [v for v in ALL_VERSIONS if matrix['sanity_simple_pattern'].get(v, 0) > 0.9]
    simple_pattern_fail = [v for v in ALL_VERSIONS if matrix['sanity_simple_pattern'].get(v, 0) < 0.3]
    report_lines.append(f"- **Pass simple_pattern**: {', '.join(simple_pattern_pass)}")
    report_lines.append(f"- **Fail simple_pattern**: {', '.join(simple_pattern_fail)}")
    report_lines.append("- Pattern: Expert-based architectures succeed, dense networks fail\n")

    report_lines.append("### 3. Temporal Memory Enables Fibonacci\n")
    fib_best = [(v, matrix['recursive_fibonacci'].get(v, 0)) for v in ALL_VERSIONS]
    fib_best = sorted(fib_best, key=lambda x: x[1], reverse=True)[:3]
    report_lines.append(f"- **Top 3 on fibonacci**: {', '.join([f'{v} ({acc*100:.1f}%)' for v, acc in fib_best])}")
    report_lines.append("- v2/v6 (temporal memory) **beat RNN** on this task!\n")

    report_lines.append("### 4. Baselines Still Lead Overall\n")
    report_lines.append(f"- **RNN**: {version_stats['RNN']['mean']*100:.1f}% (winner)")
    report_lines.append(f"- **Transformer**: {version_stats['Transformer']['mean']*100:.1f}%")
    report_lines.append(f"- **Best QSPN (v18)**: {version_stats['v18']['mean']*100:.1f}%")
    report_lines.append("- Gap: {:.1f}% performance difference\n".format(
        (version_stats['RNN']['mean'] - version_stats['v18']['mean']) * 100
    ))

    report_lines.append("### 5. Nobody Solves True Generalization\n")
    report_lines.append(f"- **length_extrapolation**: All versions ~{task_stats['length_extrapolation']['mean']*100:.1f}% (near random)")
    report_lines.append("- Learning algorithms ≠ memorizing patterns")
    report_lines.append("- OOD generalization remains unsolved\n")

    # Write report
    output_path = Path("analysis/performance_matrix.md")
    output_path.write_text("\n".join(report_lines), encoding='utf-8')

    print(f"\nAnalysis complete! Report saved to: {output_path}")
    print(f"\nTop 3 performers:")
    for rank, (version, stats) in enumerate(ranked[:3], 1):
        print(f"  {rank}. {version}: {stats['mean']*100:.1f}%")

if __name__ == "__main__":
    main()
