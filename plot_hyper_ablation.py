#!/usr/bin/env python3
"""Plot hypernetwork hidden/layer/activation/gamma ablation summaries."""

import argparse
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_review_results import collect_summary, read_manifest, to_float, write_summary_csv


TASKS = ('phys', 'ic', 'bc', 'data')


def save_loss_vs_hidden(summary, out_dir):
    rows = sorted(summary, key=lambda r: (to_float(r.get('hyper_layers')), r.get('hyper_activation', ''), to_float(r.get('hyper_barrier_gamma')), to_float(r.get('hyper_hidden'))))
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    activations = sorted({r.get('hyper_activation', '') for r in rows})
    markers = ['o', 's', '^', 'D', 'v']
    for idx, activation in enumerate(activations):
        subset = [r for r in rows if r.get('hyper_activation') == activation]
        x = [to_float(r.get('hyper_hidden')) for r in subset]
        y = [to_float(r.get('final_loss')) for r in subset]
        c = [to_float(r.get('hyper_barrier_gamma')) for r in subset]
        sc = ax.scatter(x, y, c=c, marker=markers[idx % len(markers)], s=55, label=activation, cmap='viridis')
    ax.set_xlabel('Hypernetwork hidden width')
    ax.set_ylabel('Final training loss')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.25)
    ax.legend(title='Activation', fontsize=8)
    fig.colorbar(sc, ax=ax, label='Barrier gamma')
    fig.tight_layout()
    path = os.path.join(out_dir, 'ablation_loss_vs_hidden.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_activation_summary(summary, out_dir):
    grouped = defaultdict(list)
    for row in summary:
        grouped[row.get('hyper_activation', '')].append(to_float(row.get('final_loss')))
    labels = sorted(grouped)
    data = [np.array(grouped[label], dtype=float) for label in labels]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel('Final training loss')
    ax.set_yscale('log')
    ax.set_title('Activation function sensitivity')
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    path = os.path.join(out_dir, 'ablation_activation_boxplot.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_gamma_sensitivity(summary, out_dir):
    grouped = defaultdict(list)
    for row in summary:
        key = (row.get('hyper_hidden'), row.get('hyper_layers'), row.get('hyper_activation'))
        grouped[key].append(row)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    for key, rows in grouped.items():
        rows = sorted(rows, key=lambda r: to_float(r.get('hyper_barrier_gamma')))
        x = [to_float(r.get('hyper_barrier_gamma')) for r in rows]
        y = [to_float(r.get('final_loss')) for r in rows]
        ax.plot(x, y, marker='o', linewidth=1.1, label=f'H={key[0]},L={key[1]},{key[2]}')
    ax.set_xlabel('Barrier gamma')
    ax.set_ylabel('Final training loss')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    path = os.path.join(out_dir, 'ablation_gamma_sensitivity.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_weight_spread(summary, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    x = []
    y = []
    colors = []
    for row in summary:
        scales = np.array([to_float(row.get(f'final_scale_{task}')) for task in TASKS], dtype=float)
        scales = scales[np.isfinite(scales) & (scales > 0)]
        if scales.size == 0:
            continue
        x.append(to_float(row.get('hyper_barrier_gamma')))
        y.append(float(np.std(scales)))
        colors.append(to_float(row.get('hyper_hidden')))
    sc = ax.scatter(x, y, c=colors, cmap='plasma', s=65)
    ax.set_xlabel('Barrier gamma')
    ax.set_ylabel('Std. of final normalized weights')
    ax.set_title('Weight-collapse sensitivity')
    ax.grid(True, alpha=0.25)
    fig.colorbar(sc, ax=ax, label='Hidden width')
    fig.tight_layout()
    path = os.path.join(out_dir, 'ablation_weight_spread.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Plot hypernetwork ablation figures')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out_dir', default='')
    args = parser.parse_args(argv)

    manifest = os.path.abspath(args.manifest)
    out_dir = args.out_dir or os.path.join(os.path.dirname(manifest), 'figures')
    os.makedirs(out_dir, exist_ok=True)
    summary, _ = collect_summary(read_manifest(manifest))
    paths = [write_summary_csv(summary, out_dir)]
    paths.append(save_loss_vs_hidden(summary, out_dir))
    paths.append(save_activation_summary(summary, out_dir))
    paths.append(save_gamma_sensitivity(summary, out_dir))
    paths.append(save_weight_spread(summary, out_dir))
    print('Saved hypernetwork ablation figures:')
    for path in paths:
        print('  ', path)


if __name__ == '__main__':
    main()
