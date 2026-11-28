# shapez-program-synthesis

用《异形工场》(shapez.io) 的图形生产系统搭建的一个**封闭沙盒**，研究深度学习中最著名
的开放问题之一：**组合泛化（systematic generalization）**——并给出一个完整的解决方案。

一个 shapez 图形 = 最多 4 层 × 4 象限 × (4 种子图形 × 8 种颜色)，可用短代码表示
（如终局图形 `RuCw--Cw:----Ru--`）。任务：**给定图形，预测生产它的程序**
（挖矿 → 切割/旋转/上色 → 堆叠 的生产树）。词表封闭、输入 ≤35 字符、程序长度有界——
小模型、CPU/GPU 都能跑，但足够承载严肃的研究问题。

## 核心发现（两天实验的完整结论）

| | 随机深测（深度 8-21 层） | 26 关战役集 |
| --- | --- | --- |
| GRU seq2seq（训练含各深度） | 87.3%（分布内泛化） | 64.3% |
| GRU seq2seq（仅训练深度 ≤5） | **6.3%** ← 组合泛化断崖 | 46.4% |
| 神经启发式 + 双向符号搜索 + 执行器验证 | **89%** | **93%** |

1. **纯端到端学习是训练分布覆盖轴上的插值器**：断崖的签名是"程序合法率 96%
   而执行正确率 6%"——语法学会、语义没学会；pass@k 实验证明瓶颈是知识缺失而非排序。
2. **单点补丁全部有界**：课程学习/数据增强/grokking/小 Transformer 均为负；
   验证搜索 +10pp 封顶；奖励微调小幅为正（需锚定）。
3. **答案是正确的计算分工**：神经网络做相似度指南针与验证器（它学得会的东西），
   符号搜索做规划器（按构造任意深度正确），白盒执行器做裁判（免费、完备）——
   AlphaZero 式分工在微型沙盒的完整复现。

逆向工程彩蛋：堆叠对齐定理与可生产性定理（见 `docs/shape-system.md`）推出了一个
真实的游戏谜题——26 关"火箭"图形纯堆叠体系**不可生产**，它诞生于电线层拆层器。

## 快速开始

```bash
# 数据层自检（编解码/操作语义/逆分解覆盖率/回环验证）
python -m ml.dataset selftest

# 基线：GRU+attention seq2seq（数据已含在 data/，训练约 20 分钟@RTX 4080）
python -m ml.seq2seq train --data data/iid --epochs 15 --batch 128 --hidden 256 --emb 128
python -m ml.seq2seq eval  --ckpt <ckpt> --data data/iid --beam 5 --by-depth

# 收官方案：神经启发式 + 双向符号搜索（无需训练，加载 GRU 编码器即可）
python -m ml.planner eval --heuristic neural --ckpt <gru_ckpt> \
    --data data/depth --bidirectional --beam 96 --iters 8 --limit 200
```

完整实验编年史与全部数字溯源见 `docs/EXPERIMENTS.md`；项目报告见 `docs/report.md`。

## 仓库结构

```
ml/               数据层 + 四个模型/搜索器（纯 Python + PyTorch）
checkpoints/      全部实验训练出的模型（含模型卡）
data/iid          深度 1-20 混合（3 万训练）
data/depth        深度切分（训练仅 ≤5 层；组合泛化基准）
data/aug          高冗余增强对照集
docs/             图形系统（白盒语义）、项目报告、实验编年史
```

## 环境

- Python 3.12+，PyTorch ≥2.x（CPU 可跑全部数据层与搜索；训练建议 GPU）
- 零第三方依赖（数据层）；模型侧仅 torch

## 许可与致谢

- 代码与数据：MIT License
- shapez.io 是 tobspr Games 的作品，本仓库仅使用其图形编码的**事实性规则**进行
  研究，不包含任何游戏资产；游戏本体语义经独立逆向核实（见 docs）。

## 延伸方向（未做，每个都是一条新主线）

宏动作学习化（迷你 DreamCoder）· 树解码器（神经版目标导向分解）·
视觉编码器（逆图形学阶段）· pass@k 与 MRT 的稳定化
