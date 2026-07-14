# EMDesignNet

电磁拓扑结构 → S 参数代理模型（Surrogate Model）

## 项目概述

从电磁拓扑结构（2×23×23 二值矩阵）预测 S 参数曲线（S11/S22/S21 幅度），替代 HFSS 全波仿真，加速电磁设计优化流程。

**数据来源**：Mosaic 数据集，15000+ 个拓扑结构经 HFSS 仿真得到 S2P 文件

**核心技术栈**：PyTorch + ResNet + TensorBoard + TMUX

## 快速开始

### 依赖安装

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install pyhocon tensorboard pandas pyarrow numpy matplotlib
```

### 数据预处理

```bash
python data/prepare_mosaic_s11.py
```

生成 `train_mosaic_s11.parquet` / `val_mosaic_s11.parquet` / `test_mosaic_s11.parquet`

### 训练

```bash
# 记得在 TMUX session 中运行
tmux new -s mosaic_s11

CUDA_VISIBLE_DEVICES=0 python -m src.surrogate_model_training.main \
    --conf conf/surrogate_mosaic_s11.conf \
    -o surrogate_output/exp_name
```

### 监控

```bash
# 单独开一个 tmux session
tmux new -s tb
tensorboard --logdir surrogate_output --port 6006
```

浏览器访问 `http://<IP>:6006`

### 测试集预测对比

```bash
python tools/predict_test.py \
    --ckpt surrogate_output/exp_name/best_checkpoint.pt \
    --out surrogate_output/plots/test_comparison.png
```

## 项目结构

```
EMDesignNet/
├── conf/                          # 训练配置文件（HOCON 格式）
│   ├── surrogate_mosaic_s11.conf       # 原始模型 (base_channels=16)
│   └── surrogate_mosaic_s11_large.conf # 大模型 (base_channels=32)
├── data/
│   ├── prepare_mosaic_s11.py      # 数据预处理脚本
│   └── *_mosaic_s11.parquet       # 处理后的 Parquet 数据集
├── src/
│   ├── models/resnet.py           # CifarResNet（支持 base_channels、stride 配置）
│   ├── data/parquet_dataset.py    # Parquet 数据集加载
│   ├── surrogate_model_training/  # 训练流程（engine + main）
│   └── torchutils/                # 框架工具库
├── tools/
│   ├── plot_experiment.py         # 从 TensorBoard 生成图表
│   ├── predict_test.py            # 预测 vs 仿真对比
│   └── read_tb_metrics.py         # 提取 TB 指标数据
├── surrogate_output/              # 输出目录（模型权重 + 图表）
├── AGENTS.md                      # 训练规范
└── EXPERIMENTS.md                 # 实验报告归档
```

## 实验进展

| 实验 | 修改 | Best Val L1 | 结论 |
|------|------|-------------|------|
| Exp1 | stride=1→2 | 0.0554 | 下采样略有帮助 |
| Exp2 | base_channels=16→32 | 0.0557 | 增大容量没用 |
| Exp3 | CNN→MLP | 0.0553 | 架构不是瓶颈 |

**当前最佳**：val L1 ≈ 0.055（均值基线 0.062），4/5 测试样本误差 < 3%

详细报告见 `EXPERIMENTS.md`

## 训练规范

详见 `AGENTS.md`：
- 所有长时训练任务必须在 **TMUX session** 中运行
- 双卡并行时平均分配到 `CUDA_VISIBLE_DEVICES=0` 和 `=1`
- 训练时必须启动 **TensorBoard** 实时监控
- 每次实验后记录到 `EXPERIMENTS.md`

## License

MIT
