#!/usr/bin/env python3
"""
从 TensorBoard event 文件读取训练/验证 loss，绘制对比曲线图。

用法:
  # 绘制单个实验 train + val loss
  python3 tools/plot_experiment.py -e s11_lr1e-3 -o exp1.png

  # 对比多个实验的 val loss
  python3 tools/plot_experiment.py -e s11_lr1e-3 s11_large_1e-3 -m eval/l1_distance -o compare.png

  # 全自动：扫描 surrogate_output/ 下所有子目录，批量生成
  python3 tools/plot_experiment.py --all
"""
import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def extract_scalar(logdir, tag):
    ea = EventAccumulator(logdir)
    ea.Reload()
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def plot_single_experiment(logdir, out_path):
    """绘制单个实验的 train loss + val loss"""
    name = os.path.basename(logdir)
    
    train_steps, train_vals = extract_scalar(logdir, 'train/l1_distance')
    eval_steps, eval_vals = extract_scalar(logdir, 'eval/l1_distance')

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_steps, train_vals, label='train L1', linewidth=1.5)
    ax.plot(eval_steps, eval_vals, label='val L1', linewidth=1.5)
    
    best_idx = np.argmin(eval_vals)
    ax.scatter(eval_steps[best_idx], eval_vals[best_idx],
               color='red', s=50, zorder=5,
               label=f'best val={eval_vals[best_idx]:.4f} @ epoch {eval_steps[best_idx]}')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('L1 Distance')
    ax.set_title(f'{name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')
    return eval_vals[best_idx]


def plot_multi_experiment(experiments, metric, out_path, title=None):
    """对比多个实验的指定 metric"""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))

    for (name, logdir), color in zip(experiments, colors):
        steps, vals = extract_scalar(logdir, metric)
        ax.plot(steps, vals, label=name, linewidth=1.5, color=color)
        
        best_idx = np.argmin(vals)
        ax.scatter(steps[best_idx], vals[best_idx],
                   color=color, s=40, zorder=5,
                   label=f'{name} best={vals[best_idx]:.4f}')

    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric)
    ax.set_title(title or f'Comparison: {metric}')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


def find_experiments(root):
    """扫描 surrogate_output/ 下的实验目录"""
    root = Path(root)
    experiments = []
    for d in sorted(root.iterdir()):
        if d.is_dir():
            event_files = list(d.rglob('events.out.tfevents.*'))
            if event_files:
                experiments.append(d)
    return experiments


def main():
    parser = argparse.ArgumentParser(description='生成训练曲线图')
    parser.add_argument('-e', '--experiments', nargs='*', default=[],
                        help='实验目录名（相对于 surrogate_output/）')
    parser.add_argument('-m', '--metric', default='eval/l1_distance',
                        help='对比的 metric (默认 eval/l1_distance)')
    parser.add_argument('-o', '--output', default='surrogate_output/plots/compare.png')
    parser.add_argument('--all', action='store_true', help='扫描所有实验并批量生成')
    args = parser.parse_args()

    root = Path('surrogate_output')

    if args.all:
        # 每个实验单独画图
        experiments = find_experiments(root)
        for d in experiments:
            name = d.name
            out = root / 'plots' / f'{name}.png'
            plot_single_experiment(str(d), str(out))
        
        # 按前缀分组对比（如 s11_lr 一组, s11_large 一组）
        groups = {}
        for d in experiments:
            prefix = re.sub(r'_\d+e[_-]\d+$', '', d.name)
            prefix = re.sub(r'_\d+e-\d+$', '', prefix)
            groups.setdefault(prefix, []).append(d)
        
        for prefix, dirs in groups.items():
            if len(dirs) >= 2:
                exps = [(d.name, str(d)) for d in dirs]
                out = root / 'plots' / f'{prefix}_comparison.png'
                plot_multi_experiment(exps, args.metric, str(out),
                                      title=f'{prefix} comparison ({args.metric})')
        return

    if not args.experiments:
        print('请指定实验目录名（-e）或使用 --all')
        return

    exps = []
    for name in args.experiments:
        d = root / name
        if d.exists():
            exps.append((name, str(d)))
        else:
            print(f'警告: 目录不存在 {d}')

    if len(exps) == 1:
        plot_single_experiment(exps[0][1], args.output)
    elif len(exps) >= 2:
        plot_multi_experiment(exps, args.metric, args.output)


if __name__ == '__main__':
    main()
