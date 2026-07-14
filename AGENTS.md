# Training Guidelines

## 1. 使用 TMUX
所有长时间训练任务必须在 TMUX session 中运行，防止 SSH 断连导致训练中断。

## 2. 多模型并行训练
- 本机有 2 张 GPU
- 同时训练多个模型（如不同 lr 的消融实验）时，平均分配到两张卡上
- 使用 `CUDA_VISIBLE_DEVICES=0` 和 `CUDA_VISIBLE_DEVICES=1` 分别指定
- 并行启动多个 TMUX session，每个 session 跑一个模型

### 示例
```bash
# Session 1: GPU 0, lr=0.001
tmux new -s mosaic_lr1e-3
CUDA_VISIBLE_DEVICES=0 python -m src.surrogate_model_training.main \
    --conf conf/surrogate_mosaic_s11.conf \
    -o surrogate_output/mosaic_s11_lr1e-3 \
    -M optimizer.lr=0.001

# Session 2: GPU 1, lr=0.0001
tmux new -s mosaic_lr1e-4
CUDA_VISIBLE_DEVICES=1 python -m src.surrogate_model_training.main \
    --conf conf/surrogate_mosaic_s11.conf \
    -o surrogate_output/mosaic_s11_lr1e-4 \
    -M optimizer.lr=0.0001
```

## 3. TensorBoard 监测
训练期间必须通过 TensorBoard 实时监控 loss / L1 distance 等曲线。

```bash
# 启动 TensorBoard（在单独 tmux session 中运行）
tmux new -s tb
tensorboard --logdir surrogate_output --port 6006
```

然后在浏览器访问 `http://<服务器IP>:6006` 查看。

## 4. 实验记录
每次修改代码或配置进行训练后，必须在 `EXPERIMENTS.md` 中记录实验报告，包括：
- 实验目的
- 实验设置（模型、数据、超参数、修改点）
- 实验结果（读取 TensorBoard 数据填入表格）
- 实验结论（学到了什么、下一步计划）

提取 TensorBoard 数据的工具：
```bash
python3 tools/read_tb_metrics.py surrogate_output
```

## 5. 数据拆分规范
- 固定 5 个样本作为测试集（seed=42，shuffle 后取前 5 个）
- 剩余样本按 8:2 划分训练集和验证集
- 测试集仅用于最终预测 vs 仿真对比，不参与训练
