"""E4：Transformer 编码器-解码器 + T5 风格相对位置偏置（长度泛化友好的单项改动）。

对照实验：与 ml/seq2seq.py 相同的数据/指标/CLI，仅架构不同。
用法:
    python -m ml.transformer train --data data --epochs 12 --batch 256
    python -m ml.transformer eval  --ckpt ckpt_tf/best.pt --beam 5
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .program import parse_tokens
from .seq2seq import (PAD, SOS, EOS, build_output_vocab, char_vocab,
                      collate, encode_row, execution_accuracy, load_jsonl,
                      prepare_rows, _by_depth_lines)
from .shapes import shape_from_shortkey


def rel_pos_bucket(rel_pos, bidirectional=True, num_buckets=32, max_distance=128):
    """T5 式相对位置分桶。rel_pos: [q, k] 的相对距离矩阵（q 行 - k 列）。"""
    ret = 0
    n = -rel_pos  # 统一处理左右方向
    if bidirectional:
        num_buckets //= 2
        ret += (n > 0).long() * num_buckets
        n = n.abs()
    else:
        n = torch.clamp(n, min=0)
    max_exact = num_buckets // 2
    is_small = n < max_exact
    val_if_large = max_exact + (
        torch.log(n.float() / max_exact) / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)).long()
    val_if_large = torch.minimum(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
    return ret + torch.where(is_small, n, val_if_large)


class RelPosMultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, bidirectional=True, causal=False):
        super().__init__()
        self.h = heads
        self.dk = dim // heads
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.bidirectional = bidirectional
        self.causal = causal
        self.rel_bias = nn.Embedding(32, heads)

    def forward(self, x, context=None, kv_mask=None):
        B, T, C = x.shape
        S = context.shape[1] if context is not None else T
        src = x if context is None else context
        q = self.wq(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k = self.wk(src).view(B, S, self.h, self.dk).transpose(1, 2)
        v = self.wv(src).view(B, S, self.h, self.dk).transpose(1, 2)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        # 相对位置偏置（同一 batch 内位置一致，取 [0] 广播）
        q_pos = torch.arange(T, device=x.device)[:, None]
        k_pos = torch.arange(S, device=x.device)[None, :]
        bucket = rel_pos_bucket(q_pos - k_pos, bidirectional=self.bidirectional)
        bias = self.rel_bias(bucket).permute(2, 0, 1).unsqueeze(0)  # [1,H,T,S]
        att = att + bias
        if self.causal:
            att = att.masked_fill(
                torch.ones(T, S, device=x.device, dtype=torch.bool).triu(1),
                -1e9)
        if kv_mask is not None:  # [B, S] 的 padding mask
            att = att.masked_fill(kv_mask[:, None, None, :] == 0, -1e9)
        return self.out((F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, dim, heads, ff=1024, bidirectional=True, causal=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = RelPosMultiHeadAttention(dim, heads, bidirectional, causal)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))
        self.ln3 = nn.LayerNorm(dim)
        self.cross = RelPosMultiHeadAttention(dim, heads, bidirectional=True)

    def forward(self, x, encoder_out=None, kv_mask=None):
        # 编码器块：kv_mask 是源端 padding；解码器块：自注意力走 causal 标志，
        # kv_mask 只给交叉注意力（源端 padding）
        x = x + self.attn(self.ln1(x), kv_mask=kv_mask if encoder_out is None else None)
        if encoder_out is not None:
            x = x + self.cross(self.ln2(x), context=encoder_out, kv_mask=kv_mask)
        x = x + self.ff(self.ln3(x))
        return x


class Transformer(nn.Module):
    def __init__(self, n_src, n_tgt, dim=256, heads=8, layers=3, ff=1024, emb=128):
        super().__init__()
        self.src_emb = nn.Embedding(n_src, dim)
        self.tgt_emb = nn.Embedding(n_tgt, dim)
        self.register_buffer("scale", torch.tensor(math.sqrt(dim)))
        self.enc_blocks = nn.ModuleList(
            [Block(dim, heads, ff, bidirectional=True) for _ in range(layers)])
        self.dec_blocks = nn.ModuleList(
            [Block(dim, heads, ff, bidirectional=False, causal=True)
             for _ in range(layers)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_tgt, bias=False)
        self.pad_mask_src = None

    def encode(self, src, src_len):
        x = self.src_emb(src) * self.scale
        kv_mask = (torch.arange(src.shape[1], device=src.device)[None, :]
                   < src_len[:, None]).long()
        for b in self.enc_blocks:
            x = b(x, kv_mask=kv_mask)
        return x, kv_mask

    def decode(self, tgt, enc_out, kv_mask):
        x = self.tgt_emb(tgt) * self.scale
        for b in self.dec_blocks:
            x = b(x, encoder_out=enc_out, kv_mask=kv_mask)
        return self.head(self.ln(x))


@torch.no_grad()
def greedy_decode(model, src, src_len, ov, max_len=180):
    device = src.device
    enc_out, kv_mask = model.encode(src, src_len)
    B = src.shape[0]
    prev = torch.full((B, 1), ov[SOS], dtype=torch.long, device=device)
    outs = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=device)
    inv = {v: k for k, v in ov.items()}
    for _ in range(max_len):
        logits = model.decode(prev, enc_out, kv_mask)[:, -1]
        nxt = logits.argmax(-1)
        prev = torch.cat([prev, nxt[:, None]], dim=1)
        for i in range(B):
            if not done[i]:
                if nxt[i].item() == ov[EOS]:
                    done[i] = True
                else:
                    outs[i].append(nxt[i].item())
        if done.all():
            break
    return [[inv[t] for t in o] for o in outs]


def evaluate(model, rows, cv, ov, device, limit=400, return_details=False):
    model.eval()
    decoded, targets, depths = [], [], []
    for i in range(0, min(limit, len(rows)), 128):
        chunk = rows[i:i + 128]
        src, src_len, _ = collate([encode_row(r, cv, ov) for r in chunk])
        src, src_len = src.to(device), src_len.to(device)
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
    train_rows = prepare_rows(load_jsonl(data / "train.jsonl"))
    valid_rows = prepare_rows(load_jsonl(data / "valid.jsonl"))
    cv, ov = char_vocab(), build_output_vocab(train_rows)
    print(f"[TF] train={len(train_rows)} valid={len(valid_rows)} device={device}", flush=True)

    model = Transformer(len(cv) + 3, len(ov), args.dim, args.heads,
                        args.layers, args.ff).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pad_id = ov[PAD]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, metrics = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_rows)
        t0 = time.time()
        tot_loss, tot_tok, hit = 0.0, 0, 0
        for i in range(0, len(train_rows), args.batch):
            chunk = train_rows[i:i + args.batch]
            src, src_len, tgt = collate([encode_row(r, cv, ov) for r in chunk])
            src, src_len, tgt = src.to(device), src_len.to(device), tgt.to(device)
            enc_out, kv_mask = model.encode(src, src_len)
            logits = model.decode(tgt[:, :-1], enc_out, kv_mask)
            mask = tgt[:, 1:] != pad_id
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                reduction="none", label_smoothing=0.1)
            loss = (loss * mask.reshape(-1).float()).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * mask.sum().item()
            tot_tok += mask.sum().item()
            hit += (logits.argmax(-1) == tgt[:, 1:]).masked_select(mask).sum().item()
        sched.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            exec_acc, prog_valid = evaluate(model, valid_rows, cv, ov, device,
                                            limit=args.eval_size)
            metrics.append({"epoch": epoch, "loss": tot_loss / tot_tok,
                            "token_acc": hit / tot_tok, "exec_acc": exec_acc,
                            "prog_valid": prog_valid})
            print(f"epoch {epoch:3d} | loss {tot_loss/tot_tok:.4f} | token_acc "
                  f"{hit/tot_tok:.3f} | valid 执行准确率 {exec_acc:.3f} | "
                  f"{time.time()-t0:.0f}s", flush=True)
            if exec_acc >= best:
                best = exec_acc
                torch.save({"model": model.state_dict(), "cv": cv, "ov": ov,
                            "config": vars(args)}, out_dir / "best.pt")
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        else:
            print(f"epoch {epoch:3d} | loss {tot_loss/tot_tok:.4f} | "
                  f"{time.time()-t0:.0f}s", flush=True)
    print(f"[TF] 最优 valid 执行准确率: {best:.3f}")


def _load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cv, ov = ckpt["cv"], ckpt["ov"]
    model = Transformer(len(cv) + 3, len(ov), cfg.get("dim", 256),
                        cfg.get("heads", 8), cfg.get("layers", 3),
                        cfg.get("ff", 1024)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cv, ov


def eval_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cv, ov = _load(args.ckpt, device)
    for name in ("valid", "test", "test_campaign"):
        p = Path(args.data) / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = prepare_rows(load_jsonl(p))
        acc, vr, dec, tg, dp = evaluate(model, rows, cv, ov, device,
                                        limit=args.eval_size, return_details=True)
        print(f"{name:16s} 贪心: 执行准确率 {acc:.3f}  程序合法率 {vr:.3f}")
        if args.by_depth and name in ("valid", "test"):
            for l in _by_depth_lines(dec, tg, dp):
                print(l)


def main(argv=None):
    p = argparse.ArgumentParser(description="E4: Transformer + 相对位置")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--out", default="ckpt_tf")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--dim", type=int, default=256)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--ff", type=int, default=1024)
    t.add_argument("--lr", type=float, default=6e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--eval-every", type=int, default=2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--eval-size", type=int, default=800)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default="ckpt_tf/best.pt")
    e.add_argument("--data", default="data")
    e.add_argument("--by-depth", action="store_true")
    e.add_argument("--eval-size", type=int, default=2000)
    args = p.parse_args(argv)
    {"train": train, "eval": eval_cmd}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
