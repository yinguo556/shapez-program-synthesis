# Checkpoints（模型卡）

每个思路的**最终版**模型，由 `ml/` 中的代码训练产出。评估指标均为**执行准确率**
（程序经 executor 复跑，产出图形与目标比对；同一图形存在多个正确程序，故优于 exact match）。
多配置对照实验（如 grokking 的 wd 扫参四档、Transformer 欠训练版）的完整轨迹见
`docs/EXPERIMENTS.md`，此处只保留各思路的代表模型。

## 命名一览

| 文件 | 思路 | 训练配置 | 关键结果 |
| --- | --- | --- | --- |
| `gru_iid_best.pt` | GRU+attention seq2seq 基线 | data/iid（深度 1-20 混合），15ep | beam5：iid test 89.1%；深度 6-7 集 81.6% |
| `gru_shallow_best.pt` | 同上（组合泛化断崖基线） | data/depth（仅深度 ≤5） | 深度 8-21 集 **6.3%**（10-11 层仅 0.8%） |
| `gru_iid_mrt_best.pt` | 基线 + REINFORCE 执行奖励微调 20 步 | 自 gru_iid 微调 | 深度 6-7 85.7% / 8-21 90.0% / 战役 67.9% |
| `transformer_iid_best.pt` | Transformer + T5 相对位置 | data/iid，150ep | iid valid 58.5%（同算力下逊于 GRU 的 77.6%） |
| `stacknn_depth_best.pt` | GRU + 执行状态回喂（结构派首战） | data/depth | 深度 8-21 集 6.3%（断崖未动；iid 对照 59.9% < 77.6%） |
| `gru_curriculum_best.pt` | 课程学习（2→5→8→all 四阶段） | data/iid | iid valid 65.6%（对照：iid 混训 77.6%） |
| `gru_aug_best.pt` | 高冗余数据增强（identity 35%） | data/aug | iid valid 63.3%（对照 77.6%） |
| `gru_grokking_best.pt` | grokking 配方（长训练+权重衰减） | data/depth，800ep，wd=1e-3 扫参最优档 | 深度 6-7 最优 42.9%，**无回悟跳变**（wd∈{0,1e-3,1e-2,0.05} 全部无跳变，轨迹见 EXPERIMENTS.md） |

## 使用

GRU 系列（seq2seq / MRT 微调产物）：

```bash
python -m ml.seq2seq eval --ckpt checkpoints/gru_iid_best.pt \
    --data data/iid --beam 5 --by-depth          # 分桶执行准确率
python -m ml.seq2seq eval --ckpt checkpoints/gru_iid_best.pt \
    --data data/depth --beam 5 --sample-k 16     # pass@k 验证搜索
```

Transformer：`python -m ml.transformer eval --ckpt checkpoints/transformer_iid_best.pt --data data/iid --by-depth`
状态回喂：`python -m ml.stacknn eval --ckpt checkpoints/stacknn_depth_best.pt --data data/depth --beam 5 --by-depth`
收官搜索（消费 GRU 编码器做启发式，无需另外训练）：

```bash
python -m ml.planner eval --heuristic neural --ckpt checkpoints/gru_iid_best.pt \
    --data data/depth --bidirectional --beam 96 --iters 8
```

程序化加载：各模块提供 `_load_ckpt` / `_load`（见 `ml/seq2seq.py`、`ml/transformer.py`、
`ml/stacknn.py`），checkpoint 内含权重、词表与训练配置。

## 备注

- 所有 checkpoint 可用 `python -m ml.dataset selftest` 的数据管线直接复评；
- 文件体积约 11MB/个（hidden 256 / emb 128 的小模型）。
