#!/usr/bin/env python3
"""
加载训练好的模型，对 5 个测试样本做预测，绘制预测 vs 真实 S11 曲线对比图。
"""
import os
import sys
import argparse
import numpy as np
import torch
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import src.models
from src.registry import MODEL


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt['model']

    # CifarResNet: in_channels=2, out_dim=181, base_channels=16, layers=[2,2,2]
    model = MODEL.build_from({
        'type_': 'EMResnet',
        'layers': [2, 2, 2],
        'in_channels': 2,
        'out_dim': 181,
    })
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='surrogate_output/s11_lr1e-2/best_checkpoint.pt')
    parser.add_argument('--test', default='data/test_mosaic_s11.parquet')
    parser.add_argument('--out', default='surrogate_output/plots/test_comparison.png')
    parser.add_argument('--conf', default='conf/surrogate_mosaic_s11.conf')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.ckpt, device)

    table = pq.read_table(args.test)
    topo_col = table.column('topology_mosaic')
    s11_col = table.column('s11_mag')
    n = table.num_rows

    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        topo = np.array(topo_col[i].as_py(), dtype=np.int8).reshape(1, 2, 23, 23)
        s11_true = np.array(s11_col[i].as_py(), dtype=np.float32)

        with torch.no_grad():
            inp = torch.from_numpy(topo.astype(np.float32))
            inp = inp * 2.0 - 1.0  # scale to [-1, 1]
            inp = inp.to(device)
            pred = model(inp).cpu().numpy().flatten()

        l1 = np.mean(np.abs(pred - s11_true))

        ax = axes[i]
        freq = np.linspace(0, 90, 181)
        ax.plot(freq, s11_true, 'b-', linewidth=1.5, label='true S11')
        ax.plot(freq, pred, 'r--', linewidth=1.5, alpha=0.8, label='pred S11')
        ax.fill_between(freq, s11_true, pred, alpha=0.15, color='red')
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('|S11|')
        ax.set_title(f'Sample {i}  —  L1 = {l1:.4f}', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
