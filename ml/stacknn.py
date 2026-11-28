"""结构派首战：执行状态回喂的 seq2seq（"把定理装进架构"第一版）。

诊断（P0-1）：断崖 = 知识缺失——vanilla 解码器把全部组合历史压在固定维度隐状态上，
深度外推时记不住。本架构给解码器外挂一个**白盒执行状态跟踪器**：

  ExecTracker 用精确的 ops.py 语义，逐 token 维护"程序前缀的执行状态"：
    - 待完成操作栈（前缀式语法：参数没凑齐的操作，如 stack 已收 1/2 个参数）
    - 最近完成的子树值（Shape/Color）
  状态编码成固定 342 维向量，与 [上一个token嵌入; 注意力上下文] 一起喂进 GRU。

关键性质：状态向量尺寸与程序深度**无关**（图形最多 4 层 × 4 象限；栈深截断），
深度只体现为"状态演化的步数"——归纳偏置从"模式匹配"换成"显式状态机"。

用法:
    python -m ml.stacknn train --data data_depth --epochs 20 --batch 128
    python -m ml.stacknn eval  --ckpt ckpt_stack/best.pt --data data_depth --beam 5 --by-depth
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ops
from .program import ARG_KINDS
from .seq2seq import (PAD, SOS, EOS, Attention, Encoder, _by_depth_lines,
                      _grammar_allowed, build_output_vocab, char_vocab,
                      encode_row, execution_accuracy, greedy_decode,
                      load_jsonl, prepare_rows)
from .shapes import (COLORS, SUBSHAPES, Shape, mix_colors, shape_from_shortkey,
                     shape_to_shortkey)

FEAT_SHAPE = 4 * 4 * 13          # 层×象限 × (4子图形+8色+空)
FEAT_EXTRA = 2                   # has_value, n_complete/20
PENDING_DEPTH = 12               # 待完成操作栈最大深度（截断）
N_OPS = len(ARG_KINDS) + 1       # 10 个图形操作 + mix
OP_INDEX = {op: i for i, op in enumerate(list(ARG_KINDS) + ["mix"])}
ARITY = {**ARG_KINDS, "mix": ("color", "color")}
FEAT_PENDING = PENDING_DEPTH * N_OPS
FEAT_DIM = FEAT_SHAPE + FEAT_EXTRA + FEAT_PENDING


# ------------------------------------------------------------ 白盒执行状态跟踪器

class ExecTracker:
    """逐 token 跟踪程序前缀的执行状态（语义来自 ops.py，白盒精确）。"""

    def __init__(self):
        self.op_stack = []       # [[op, [args...]], ...]
        self.last_value = None   # ("shape", Shape) | ("color", str) | None
        self.n_complete = 0

    def _top_kind(self):
        if not self.op_stack:
            return "shape"  # 顶层只接受图形操作
        op, args = self.op_stack[-1]
        return ARITY[op][len(args)]

    @staticmethod
    def _unwrap(v):
        return v[1] if isinstance(v, tuple) else v

    def _eval(self, op, args):
        a = [self._unwrap(x) for x in args]
        if op == "mine":
            return ("shape", ops.mine(a[0]))
        if op == "cut_left":
            return ("shape", ops.cut_left(a[0]))
        if op == "cut_right":
            return ("shape", ops.cut_right(a[0]))
        if op == "cut_quad":
            return ("shape", ops.cut_quad(a[0], int(a[1])))
        if op == "rot_cw":
            return ("shape", ops.rot_cw(a[0]))
        if op == "rot_ccw":
            return ("shape", ops.rot_ccw(a[0]))
        if op == "rot_180":
            return ("shape", ops.rot_180(a[0]))
        if op == "stack":
            return ("shape", ops.stack(a[0], a[1]))
        if op == "paint":
            return ("shape", ops.paint(a[0], a[1]))
        if op == "paint_quad":
            return ("shape", ops.paint_quad(a[0], int(a[1]), a[2]))
        if op == "mix":
            return ("color", mix_colors(a[0], a[1]))
        raise ValueError(f"未知操作 {op}")

    def update(self, tok: str):
        kind = self._top_kind()
        if kind == "shape":
            if tok in ARITY and tok != "mix":
                self.op_stack.append([tok, []])
            return
        # 字面量参数（color 可能是 mix，但 mix 会立即作为 op 入栈——见下）
        if tok == "mix" and kind == "color":
            self.op_stack.append([tok, []])
            return
        self.op_stack[-1][1].append(tok)
        self._close()

    def _close(self):
        """级联完成：栈顶参数凑齐 -> 求值 -> 弹栈 -> 若父操作也凑齐则继续。"""
        while self.op_stack:
            op, args = self.op_stack[-1]
            if len(args) < len(ARITY[op]):
                return
            value = self._eval(op, args)
            self.op_stack.pop()
            if self.op_stack:
                self.op_stack[-1][1].append(value)
            else:
                self.last_value = value
                self.n_complete += 1

    def feature(self) -> torch.Tensor:
        feat = torch.zeros(FEAT_DIM, dtype=torch.uint8)
        if self.last_value is not None:
            feat[FEAT_SHAPE] = 1
            if self.last_value[0] == "shape":
                shape = self.last_value[1]
                for l in range(min(4, len(shape))):
                    for q in range(4):
                        cell = shape[l][q]
                        base = (l * 4 + q) * 13
                        if cell is None:
                            feat[base + 12] = 1
                        else:
                            feat[base + SUBSHAPES.index(cell[0])] = 1
                            feat[base + 4 + COLORS.index(cell[1])] = 1
        feat[FEAT_SHAPE + 1] = min(self.n_complete, 20)
        for i, (op, _args) in enumerate(self.op_stack[:PENDING_DEPTH]):
            feat[FEAT_SHAPE + FEAT_EXTRA + i * N_OPS + OP_INDEX[op]] = 1
        return feat


def build_state_feats(tokens):
    """token 序列 -> 每步的状态特征矩阵 [T, FEAT_DIM]（uint8）。"""
    tracker = ExecTracker()
    feats = []
    for tok in tokens:
        tracker.update(tok)
        feats.append(tracker.feature())
    return torch.stack(feats) if feats else torch.zeros(0, FEAT_DIM, dtype=torch.uint8)


def attach_feats(rows):
    """prepare_rows 之后调用：给每行加 state_feats（依赖 program_tokens，与模型无关）。"""
    for r in rows:
        r["state_feats"] = build_state_feats(r["program_tokens"])
    return rows


# ------------------------------------------------------------ 模型

class StackDecoder(nn.Module):
    def __init__(self, vocab_size, emb, enc_dim, hidden, feat_dim=FEAT_DIM):
        super().__init__()
        self.hidden = hidden
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.att = Attention(enc_dim, hidden)
        self.gru = nn.GRUCell(emb + enc_dim + feat_dim, hidden)
        self.out = nn.Linear(hidden + enc_dim, vocab_size)

    def step(self, prev_tok, prev_h, ctx, enc_out, src_mask, feat):
        x = torch.cat([self.emb(prev_tok), ctx, feat.float()], dim=1)
        h = self.gru(x, prev_h)
        alpha = self.att(enc_out, h, src_mask)
        ctx = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)
        logits = self.out(torch.cat([h, ctx], dim=1))
        return logits, h, ctx

    def forward(self, tgt, feats, enc_out, src_mask, h0, ov):
        B, Ty = tgt.shape
        V = self.out.out_features
        logits = torch.zeros(B, Ty - 1, V, device=tgt.device)
        prev = torch.full((B,), ov[SOS], dtype=torch.long, device=tgt.device)
        ctx = torch.zeros(B, enc_out.shape[2], device=tgt.device)
        h = h0
        for t in range(Ty - 1):
            lg, h, ctx = self.step(prev, h, ctx, enc_out, src_mask, feats[:, t])
            logits[:, t] = lg
            prev = tgt[:, t + 1]
        return logits


class StackSeq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, emb=128, hidden=256):
        super().__init__()
        self.enc = Encoder(n_src, emb, hidden)
        self.dec = StackDecoder(n_tgt, emb, 2 * hidden, 2 * hidden)
        self.init_h = nn.Linear(2 * hidden, 2 * hidden)

    def forward(self, src, src_len, tgt, feats, ov):
        enc_out, h = self.enc(src, src_len)
        src_mask = (torch.arange(enc_out.shape[1], device=src.device)
                    .unsqueeze(0) < src_len.unsqueeze(1)).long()
        h0 = torch.tanh(self.init_h(h))
        return self.dec(tgt, feats, enc_out, src_mask, h0, ov)


# ------------------------------------------------------------ 解码

@torch.no_grad()
def greedy_decode(model, src, src_len, ov, max_len=180):
    device = src.device
    enc_out, h = model.enc(src, src_len)
    src_mask = (torch.arange(enc_out.shape[1], device=device)
                .unsqueeze(0) < src_len.unsqueeze(1)).long()
    h = torch.tanh(model.init_h(h))
    B = src.shape[0]
    prev = torch.full((B,), ov[SOS], dtype=torch.long, device=device)
    ctx = torch.zeros(B, enc_out.shape[2], device=device)
    trackers = [ExecTracker() for _ in range(B)]  # 每个样本独立跟踪器
    feats = torch.zeros(B, FEAT_DIM, dtype=torch.uint8, device=device)
    outs = [[] for _ in range(B)]
    frozen = [False] * B  # 语法出错后冻结该样本的状态特征
    done = torch.zeros(B, dtype=torch.bool, device=device)
    inv = {v: k for k, v in ov.items()}
    for _ in range(max_len):
        lg, h, ctx = model.dec.step(prev, h, ctx, enc_out, src_mask, feats)
        prev = lg.argmax(-1)
        tracker_feat = torch.zeros(B, FEAT_DIM, dtype=torch.uint8)
        for i in range(B):
            if done[i]:
                continue
            if prev[i].item() == ov[EOS]:
                done[i] = True
                continue
            tok = inv[prev[i].item()]
            outs[i].append(tok)
            if not frozen[i]:
                try:
                    trackers[i].update(tok)
                    tracker_feat[i] = trackers[i].feature()
                except (ValueError, IndexError, KeyError):
                    frozen[i] = True
        feats = tracker_feat.to(device)
        if done.all():
            break
    return outs


@torch.no_grad()
def beam_decode(model, src, src_len, ov, k=5, max_len=180):
    """单样本 beam。跟踪器随 beam 增量维护（O(T)），不做回放。"""
    import copy
    import heapq
    device = src.device
    src = src[:1]
    src_len = src_len[:1]
    enc_out, h = model.enc(src, src_len)
    src_mask = torch.ones(1, enc_out.shape[1], dtype=torch.long, device=device)
    h0 = torch.tanh(model.init_h(h))
    inv = {v: kk for kk, v in ov.items()}

    zero_ctx = torch.zeros(1, enc_out.shape[2], device=device)
    beams = [(0.0, [ov[SOS]], h0, zero_ctx,
              torch.zeros(1, FEAT_DIM, dtype=torch.uint8, device=device),
              ExecTracker())]
    for _ in range(max_len):
        cand = []
        all_done = True
        for score, toks, bh, bctx, bfeat, btr in beams:
            if toks[-1] == ov[EOS]:
                cand.append((score, toks, bh, bctx, bfeat, btr))
                continue
            all_done = False
            prev = torch.tensor([toks[-1]], device=device)
            lg, nh, nc = model.dec.step(prev, bh, bctx, enc_out, src_mask, bfeat)
            logp = F.log_softmax(lg, dim=-1).squeeze(0)
            top = torch.topk(logp, k)
            for val, idx in zip(top.values.tolist(), top.indices.tolist()):
                ntr = copy.deepcopy(btr)
                nfeat = bfeat.clone()
                tok_str = inv[idx]
                if idx != ov[EOS]:
                    try:
                        ntr.update(tok_str)
                        nfeat = ntr.feature().unsqueeze(0).to(device)
                    except (ValueError, IndexError, KeyError):
                        pass
                cand.append((score + val, toks + [idx], nh, nc, nfeat, ntr))
        if all_done:
            break
        beams = heapq.nsmallest(k, cand, key=lambda x: -x[0] / max(1, len(x[1])))
    best = beams[0][1][1:]
    return [inv[t] for t in best if t != ov[EOS]]


# ------------------------------------------------------------ 训练 / 评测

def collate_feat(samples, pad_id=0):
    """samples: [(src_ids, tgt_ids, state_feats)] -> 填充后的 batch。"""
    n = len(samples)
    sx = max(len(s) for s, _t, _f in samples)
    sy = max(len(t) for _s, t, _f in samples)
    src_b = torch.full((n, sx), pad_id, dtype=torch.long)
    tgt_b = torch.full((n, sy), pad_id, dtype=torch.long)
    feat_b = torch.zeros(n, sy, FEAT_DIM, dtype=torch.uint8)
    src_len_b = torch.zeros(n, dtype=torch.long)
    for i, (s, t, f) in enumerate(samples):
        src_b[i, :len(s)] = torch.tensor(s)
        tgt_b[i, :len(t)] = torch.tensor(t)
        src_len_b[i] = len(s)
        # 关键对齐：解码第 t 步（已消费 t 个 token）需要的特征 = 第 t-1 步之后的状态。
        # f[k] = 消费 tokens[0..k] 后的状态，因此整体右移一位，第 0 列留零（空状态）。
        feat_b[i, 1:1 + f.shape[0], :] = f
    return src_b, src_len_b, tgt_b, feat_b


def encode_row_feat(r, cv, ov):
    src, tgt = encode_row(r, cv, ov)
    return src, tgt, r["state_feats"]


def evaluate(model, rows, cv, ov, device, beam=0, limit=400, return_details=False):
    model.eval()
    decoded, targets, depths = [], [], []
    for i in range(0, min(limit, len(rows)), 64):
        chunk = rows[i:i + 64]
        samples = [encode_row_feat(r, cv, ov) for r in chunk]
        src, src_len, tgt, _f = collate_feat(samples)
        src, src_len = src.to(device), src_len.to(device)
        if beam:
            for b in range(len(chunk)):
                sb, sl = src[b:b + 1], src_len[b:b + 1]
                decoded.append(beam_decode(model, sb, sl, ov, k=beam))
        else:
            decoded.extend(greedy_decode(model, src, src_len, ov))
        targets.extend(r["shape"] for r in chunk)
        depths.extend(r.get("depth", 0) for r in chunk)
    acc, vr = execution_accuracy(decoded, targets)
    if return_details:
        return acc, vr, decoded, targets, depths
    return acc, vr


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    t0 = time.time()
    train_rows = attach_feats(prepare_rows(load_jsonl(data / "train.jsonl")))
    valid_rows = attach_feats(prepare_rows(load_jsonl(data / "valid.jsonl")))
    print(f"[stacknn] train={len(train_rows)} 特征预计算 {time.time()-t0:.0f}s", flush=True)
    cv, ov = char_vocab(), build_output_vocab(train_rows)

    model = StackSeq2Seq(len(cv) + 3, len(ov), args.emb, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pad_id = ov[PAD]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, metrics = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_rows)
        ep_t = time.time()
        tot_loss, tot_tok, hit = 0.0, 0, 0
        for i in range(0, len(train_rows), args.batch):
            chunk = train_rows[i:i + args.batch]
            src, src_len, tgt, feats = collate_feat(
                [encode_row_feat(r, cv, ov) for r in chunk])
            src, src_len = src.to(device), src_len.to(device)
            tgt, feats = tgt.to(device), feats.to(device)
            logits = model(src, src_len, tgt, feats, ov)
            mask = tgt[:, 1:] != pad_id
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   tgt[:, 1:].reshape(-1), reduction="none")
            loss = (loss * mask.reshape(-1).float()).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * mask.sum().item()
            tot_tok += mask.sum().item()
            hit += (logits.argmax(-1) == tgt[:, 1:]).masked_select(mask).sum().item()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            acc, vr = evaluate(model, valid_rows, cv, ov, device, limit=args.eval_size)
            metrics.append({"epoch": epoch, "loss": tot_loss / tot_tok,
                            "token_acc": hit / tot_tok, "exec_acc": acc,
                            "prog_valid": vr})
            print(f"epoch {epoch:3d} | loss {tot_loss/tot_tok:.4f} | token_acc "
                  f"{hit/tot_tok:.3f} | valid 执行准确率 {acc:.3f} | "
                  f"{time.time()-ep_t:.0f}s", flush=True)
            if acc >= best:
                best = acc
                torch.save({"model": model.state_dict(), "cv": cv, "ov": ov,
                            "config": vars(args)}, out_dir / "best.pt")
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        else:
            print(f"epoch {epoch:3d} | loss {tot_loss/tot_tok:.4f} | "
                  f"{time.time()-ep_t:.0f}s", flush=True)
    print(f"[stacknn] 最优 valid 执行准确率: {best:.3f} -> {out_dir/'best.pt'}")


def _load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cv, ov = ckpt["cv"], ckpt["ov"]
    model = StackSeq2Seq(len(cv) + 3, len(ov),
                         cfg.get("emb", 128), cfg.get("hidden", 256)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cv, ov


def eval_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cv, ov = _load(args.ckpt, device)
    rows = attach_feats(prepare_rows(load_jsonl(Path(args.data) / f"{n}.jsonl"))) \
        if False else None
    for name in ("valid", "test", "test_campaign"):
        p = Path(args.data) / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = attach_feats(prepare_rows(load_jsonl(p)))
        acc, vr, dec, tg, dp = evaluate(model, rows, cv, ov, device,
                                        beam=args.beam, limit=args.eval_size,
                                        return_details=True)
        print(f"{name:16s} {'beam'+str(args.beam) if args.beam else '贪心'}: "
              f"执行准确率 {acc:.3f}  合法率 {vr:.3f}")
        if args.by_depth and name in ("valid", "test"):
            for l in _by_depth_lines(dec, tg, dp):
                print(l)


def main(argv=None):
    p = argparse.ArgumentParser(description="结构派：执行状态回喂 seq2seq")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data_depth")
    t.add_argument("--out", default="ckpt_stack")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--emb", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--eval-every", type=int, default=2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--eval-size", type=int, default=800)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default="ckpt_stack/best.pt")
    e.add_argument("--data", default="data_depth")
    e.add_argument("--beam", type=int, default=0)
    e.add_argument("--by-depth", action="store_true")
    e.add_argument("--eval-size", type=int, default=2000)
    args = p.parse_args(argv)
    {"train": train, "eval": eval_cmd}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
