#!/usr/bin/env python3
"""
读取 TensorBoard event 文件，提取 loss/accuracy 等标量指标。
用法:
  python3 tools/read_tb_metrics.py surrogate_output/s11_lr1e-3
  python3 tools/read_tb_metrics.py surrogate_output  # 扫描所有子目录
"""
import sys
import os
import re
from pathlib import Path
from collections import defaultdict

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    print("需要安装 tensorboard: pip install tensorboard")
    sys.exit(1)


def extract_metrics(logdir):
    ea = EventAccumulator(logdir)
    ea.Reload()
    tags = ea.Tags().get('scalars', [])
    if not tags:
        return {}
    
    result = {}
    for tag in tags:
        events = ea.Scalars(tag)
        values = [e.value for e in events]
        steps = [e.step for e in events]
        result[tag] = {
            'steps': steps,
            'values': values,
            'best': min(values),
            'best_step': steps[values.index(min(values))],
            'final': values[-1] if values else None,
        }
    return result


def print_report(logdir, indent=0):
    prefix = '  ' * indent
    metrics = extract_metrics(logdir)
    if not metrics:
        print(f"{prefix}[空] {logdir}")
        return
    
    name = os.path.basename(logdir)
    print(f"{prefix}=== {name} ===")
    
    for tag in sorted(metrics.keys()):
        m = metrics[tag]
        print(f"{prefix}  {tag}")
        print(f"{prefix}    best:  {m['best']:.5f} @ step {m['best_step']}")
        print(f"{prefix}    final: {m['final']:.5f} @ step {m['steps'][-1]}")
    
    # Compare train vs eval if both exist
    train_key = [k for k in metrics if 'train' in k.lower() and 'loss' in k.lower()]
    eval_key = [k for k in metrics if 'eval' in k.lower() and 'loss' in k.lower()]
    if train_key and eval_key:
        gap = metrics[eval_key[0]]['best'] - metrics[train_key[0]]['best']
        print(f"{prefix}  >> gap (best_eval - best_train): {gap:.5f}")
    print()


def main():
    paths = sys.argv[1:]
    if not paths:
        print("用法: python3 tools/read_tb_metrics.py <logdir> [logdir ...]")
        sys.exit(1)
    
    for path in paths:
        p = Path(path)
        if not p.exists():
            print(f"路径不存在: {path}")
            continue
        
        if p.is_dir():
            subdirs = [d for d in p.iterdir() if d.is_dir()]
            if subdirs:
                for d in sorted(subdirs):
                    event_files = list(d.rglob("events.out.tfevents.*"))
                    if event_files:
                        print_report(str(d))
            else:
                print_report(str(p))
        else:
            print_report(str(p.parent))


if __name__ == "__main__":
    main()
