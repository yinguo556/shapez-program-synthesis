"""第 1 步基线：GRU 编码器 + Bahdanau(加法) attention 的 GRU 解码器。

教学向的经典 seq2seq 实现（Dong & Lapata 2016 风格），刻意保持简单：
- 输入：shape code 逐字符编码（词表 ~15）
- 输出：生产树压平的 token 序列（固定元数 => 无括号，词表 ~30）
- 注意力：additive，score = v·tanh(W_e·enc + W_d·dec)
- 指标：token 准确率 / 程序合法率 / **执行准确率**（程序跑出来的图形 == 目标图形）

用法：
    python -m ml.seq2seq train --data data --epochs 12
    python -m ml.seq2seq eval  --ckpt ckpt/best.pt --beam 5
    python -m ml.seq2seq demo --ckpt ckpt/best.pt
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

from .program import node_to_tokens, parse_tokens
from .shapes import COLOR_TO_SHORTCODE, SUBSHAPE_TO_SHORTCODE, shape_from_shortkey

PAD, SOS, EOS = "<pad>", "<sos>", "</s>"


# ------------------------------------------------------------ 数据

def char_vocab():
    chars = sorted(set(SUBSHAPE_TO_SHORTCODE.values())
                   | set(COLOR_TO_SHORTCODE.values()) | {"-", ":"})
    return {c: i + 3 for i, c in enumerate(chars)}  # 0/1/2 留给 PAD/SOS/EOS


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def build_output_vocab(rows):
    vocab = {PAD: 0, SOS: 1, EOS: 2}
    for r in rows:
        for tok in r["program_tokens"]:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def encode_row(r, cv, ov):
    src = [cv[c] for c in r["shape"]] + [EOS_]
    tgt = [ov[SOS]] + [ov[t] for t in r["program_tokens"]] + [ov[EOS]]
    return src, tgt


EOS_ = 2  # 输入端用 EOS 作终止符（与 PAD=0 区分）


def collate(samples, pad_id=0):
    n = len(samples)
    sx = max(len(s) for s, _ in samples)
    sy = max(len(t) for _, t in samples)
    src = torch.full((n, sx), pad_id, dtype=torch.long)
    tgt = torch.full((n, sy), pad_id, dtype=torch.long)
    src_len = torch.zeros(n, dtype=torch.long)
    for i, (s, t) in enumerate(samples):
        src[i, :len(s)] = torch.tensor(s)
        tgt[i, :len(t)] = torch.tensor(t)
        src_len[i] = len(s)
    return src, src_len, tgt


def prepare_rows(rows):
    """program 字符串 -> 扁平 token 序列（去括号），并回验可解析。保留深度等字段。"""
    out = []
    for r in rows:
        toks = [t for t in r["program"].replace("(", " ").replace(")", " ").split()]
        node = parse_tokens(toks)  # 数据合法性检查（失败即暴露生成器 bug）
        out.append({"shape": r["shape"], "program_tokens": node_to_tokens(node),
                    "depth": r.get("depth", 0), "split": r.get("split", "?")})
    return out


# ------------------------------------------------------------ 模型

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.hidden = hidden

    def forward(self, src, src_len):
        x = self.emb(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # h: [2, B, H] -> 拼接双向最后状态作为解码器初始隐状态
        h0 = torch.cat([h[0], h[1]], dim=1)  # [B, 2H]
        return out, h0


class Attention(nn.Module):
    """Bahdanau additive attention: score_t,i = v·tanh(W_e·enc_i + W_d·dec_t)"""

    def __init__(self, enc_dim, dec_dim, att_dim=128):
        super().__init__()
        self.w_e = nn.Linear(enc_dim, att_dim, bias=False)
        self.w_d = nn.Linear(dec_dim, att_dim)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def forward(self, enc_out, dec_h, src_mask):
        # enc_out [B,T,2H], dec_h [B,D] -> score [B,T]
        score = self.v(torch.tanh(self.w_e(enc_out) + self.w_d(dec_h).unsqueeze(1)))
        score = score.squeeze(-1).masked_fill(src_mask == 0, -1e9)
        return F.softmax(score, dim=1)  # alpha [B,T]


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb, enc_dim, hidden):
        super().__init__()
        self.hidden = hidden
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.att = Attention(enc_dim, hidden)
        self.gru = nn.GRUCell(emb + enc_dim, hidden)
        self.out = nn.Linear(hidden + enc_dim, vocab_size)

    def step(self, prev_tok, prev_h, ctx, enc_out, src_mask):
        x = torch.cat([self.emb(prev_tok), ctx], dim=1)
        h = self.gru(x, prev_h)
        B = prev_tok.shape[0]
        if enc_out.shape[0] != B:  # 采样搜索时多候选共享同一编码
            enc_out = enc_out.expand(B, -1, -1)
            src_mask = src_mask.expand(B, -1)
        alpha = self.att(enc_out, h, src_mask)
        ctx = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)
        logits = self.out(torch.cat([h, ctx], dim=1))
        return logits, h, ctx, alpha

    def forward(self, tgt, enc_out, src_mask, h0, ov):
        """训练用 teacher forcing。返回每个时间步的 logits [B,Ty,V]。"""
        B, Ty = tgt.shape
        V = self.out.out_features
        logits = torch.zeros(B, Ty - 1, V, device=tgt.device)
        prev = torch.full((B,), ov[SOS], dtype=torch.long, device=tgt.device)
        ctx = torch.zeros(B, enc_out.shape[2], device=tgt.device)
        h = h0
        for t in range(Ty - 1):
            lg, h, ctx, _ = self.step(prev, h, ctx, enc_out, src_mask)
            logits[:, t] = lg
            prev = tgt[:, t + 1]  # teacher forcing
        return logits


class Seq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, emb=64, hidden=128):
        super().__init__()
        self.enc = Encoder(n_src, emb, hidden)
        self.dec = Decoder(n_tgt, emb, 2 * hidden, 2 * hidden)
        self.init_h = nn.Linear(2 * hidden, 2 * hidden)

    def forward(self, src, src_len, tgt, ov):
        enc_out, h = self.enc(src, src_len)
        src_mask = (torch.arange(enc_out.shape[1], device=src.device)
                    .unsqueeze(0) < src_len.unsqueeze(1)).long()
        h0 = torch.tanh(self.init_h(h))
        return self.dec(tgt, enc_out, src_mask, h0, ov)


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
    outs = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len):
        lg, h, ctx, _ = model.dec.step(prev, h, ctx, enc_out, src_mask)
        prev = lg.argmax(-1)
        for i in range(B):
            if not done[i]:
                if prev[i].item() == ov[EOS]:
                    done[i] = True
                else:
                    outs[i].append(prev[i].item())
        if done.all():
            break
    inv = {v: k for k, v in ov.items()}
    return [[inv[t] for t in o] for o in outs]


@torch.no_grad()
def beam_decode(model, src, src_len, ov, k=5, max_len=180):
    """单样本 beam search。返回最优 token 序列（贪心作为后备）。"""
    device = src.device
    src = src[:1]
    src_len = src_len[:1]
    enc_out, h = model.enc(src, src_len)
    src_mask = torch.ones(1, enc_out.shape[1], dtype=torch.long, device=device)
    h0 = torch.tanh(model.init_h(h))
    inv = {v: kk for kk, v in ov.items()}

    beams = [(0.0, [ov[SOS]], h0, torch.zeros(1, enc_out.shape[2], device=device))]
    for _ in range(max_len):
        cand = []
        all_done = True
        for score, toks, bh, bc in beams:
            if toks[-1] == ov[EOS]:
                cand.append((score, toks, bh, bc))
                continue
            all_done = False
            prev = torch.tensor([toks[-1]], device=device)
            lg, nh, nc, _ = model.dec.step(prev, bh, bc, enc_out, src_mask)
            logp = F.log_softmax(lg, dim=-1).squeeze(0)
            top = torch.topk(logp, k)
            for val, idx in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((score + val, toks + [idx], nh, nc))
        if all_done:
            break
        beams = heapq_nsmallest(k, cand, key=lambda x: -x[0] / max(1, len(x[1])))
    best = beams[0][1][1:]  # 去掉 SOS
    return [inv[t] for t in best if t != ov[EOS]]


def heapq_nsmallest(k, items, key):
    import heapq
    return heapq.nsmallest(k, items, key=key)


# ------------------------------------------------------------ 语法掩码采样搜索
# 执行引导解码的轻量版：不需要重训，beam 每步按"下一个 token 的期望类别"
# （由固定元数语法推出）掩码非法词，采样 K 条候选后用 executor 验证。

def _grammar_allowed(prefix_tokens):
    """前缀 token（含已生成的）-> 下一个 token 允许的集合（字符串）。非法前缀返回 None。"""
    from .program import ARG_KINDS
    from .shapes import COLOR_TO_SHORTCODE, SUBSHAPE_TO_SHORTCODE
    stack = ["shape"]
    i = 0
    try:
        while i < len(prefix_tokens):
            tok = prefix_tokens[i]
            kind = stack.pop()
            if kind == "shape":
                if tok not in ARG_KINDS:
                    return None
                for k in reversed(ARG_KINDS[tok]):
                    stack.append(k)
            elif kind == "color" and tok == "mix":
                stack.append("color")
                stack.append("color")
            elif kind == "color" and tok in COLOR_TO_SHORTCODE:
                pass
            elif kind == "subshape" and tok in SUBSHAPE_TO_SHORTCODE:
                pass
            elif kind == "quadrant" and (tok.isdigit() or tok in NAME_TO_QUADRANT):
                pass
            else:
                return None
            i += 1
    except IndexError:
        return None
    if not stack:
        return {"</s>"}
    kind = stack[-1]
    if kind == "shape":
        return set(ARG_KINDS)
    if kind == "color":
        return set(COLOR_TO_SHORTCODE) | {"mix"}
    if kind == "subshape":
        return set(SUBSHAPE_TO_SHORTCODE)
    return {str(q) for q in range(4)}


@torch.no_grad()
def sample_search(model, src, src_len, ov, k=16, temp=1.0, max_len=200):
    """对单样本采样 K 条语法合法候选（去重），返回 token 列表的列表。"""
    device = src.device
    src = src[:1]
    src_len = src_len[:1]
    enc_out, h = model.enc(src, src_len)
    src_mask = torch.ones(1, enc_out.shape[1], dtype=torch.long, device=device)
    h0 = torch.tanh(model.init_h(h))
    B = k
    prev = torch.full((B,), ov[SOS], dtype=torch.long, device=device)
    h = h0.repeat(B, 1)
    ctx = torch.zeros(B, enc_out.shape[2], device=device)
    seqs = [[ov[SOS]] for _ in range(B)]
    done = [False] * B
    inv = {v: kk for kk, v in ov.items()}
    for _ in range(max_len):
        lg, h, ctx, _ = model.dec.step(prev, h, ctx, enc_out, src_mask)
        for b in range(B):
            if done[b]:
                continue
            allowed = _grammar_allowed([inv[t] for t in seqs[b][1:]])
            if allowed is None:
                done[b] = True
                continue
            ids = [ov[t] for t in allowed if t in ov]
            if not ids:
                done[b] = True
                continue
            mask = torch.full_like(lg[b], -1e9)
            mask[ids] = 0.0
            probs = F.softmax((lg[b] + mask) / temp, dim=-1)
            tok = torch.multinomial(probs, 1).item()
            seqs[b].append(tok)
            prev[b] = tok
            if tok == ov[EOS]:
                done[b] = True
        if all(done):
            break
    out = []
    seen = set()
    for s in seqs:
        toks = tuple(t for t in s[1:] if t != ov[EOS])
        if toks and toks not in seen:
            seen.add(toks)
            out.append([inv[t] for t in toks])
    return out


@torch.no_grad()
def pass_at_k(model, rows, cv, ov, device, k=16, temp=1.0, limit=500):
    """采样 K 条语法候选 + executor 验证：pass@k（任一候选执行结果==目标）。"""
    hit_any = hit_greedy = n = 0
    for i in range(0, min(limit, len(rows)), 1):
        r = rows[i]
        src, src_len, _ = collate([encode_row(r, cv, ov)])
        src, src_len = src.to(device), src_len.to(device)
        target = shape_from_shortkey(r["shape"])
        cands = sample_search(model, src, src_len, ov, k=k, temp=temp)
        ok = False
        for toks in cands:
            try:
                if parse_tokens(toks).shape == target:
                    ok = True
                    break
            except (ValueError, TypeError, IndexError):
                continue
        hit_any += ok
        n += 1
    return hit_any / max(1, n)


# ------------------------------------------------------------ 奖励微调（REINFORCE）

def soft_reward(tokens, target):
    """执行奖励：填充单元 F1（空-空不计）+ 精确命中大奖。"""
    from .planner import cell_f1
    try:
        shape = parse_tokens(tokens).shape
    except (ValueError, TypeError, IndexError):
        return 0.0
    return cell_f1(shape, target) + (1.0 if shape == target else 0.0)


def sample_with_logp(model, src, src_len, ov, k=8, temp=1.0, max_len=160):
    """采样 K 条语法合法候选，返回 [(tokens, sum_logp带梯度)]。"""
    device = src.device
    src = src[:1]
    src_len = src_len[:1]
    enc_out, h = model.enc(src, src_len)
    src_mask = torch.ones(1, enc_out.shape[1], dtype=torch.long, device=device)
    h0 = torch.tanh(model.init_h(h))
    B = k
    prev = torch.full((B,), ov[SOS], dtype=torch.long, device=device)
    h = h0.repeat(B, 1)
    ctx = torch.zeros(B, enc_out.shape[2], device=device)
    seqs = [[ov[SOS]] for _ in range(B)]
    logps = torch.zeros(B, device=device)
    done = [False] * B
    inv = {v: kk for kk, v in ov.items()}
    for _ in range(max_len):
        lg, h, ctx, _ = model.dec.step(prev, h, ctx, enc_out, src_mask)
        step_logp = F.log_softmax(lg, dim=-1)
        new_prev, new_logps = prev.clone(), logps.clone()
        for b in range(B):
            if done[b]:
                continue
            allowed = _grammar_allowed([inv[t] for t in seqs[b][1:]])
            ids = [ov[t] for t in allowed if t in ov] if allowed else []
            if not ids:
                done[b] = True
                continue
            mask = torch.full_like(lg[b], -1e9)
            mask[ids] = 0.0
            probs = F.softmax((lg[b] + mask) / temp, dim=-1)
            tok = torch.multinomial(probs, 1).item()
            seqs[b].append(tok)
            new_logps[b] = logps[b] + step_logp[b, tok]
            new_prev[b] = tok
            if tok == ov[EOS]:
                done[b] = True
        prev, logps = new_prev, new_logps
        if all(done):
            break
    out = []
    seen = set()
    for s, lp in zip(seqs, logps):
        toks = tuple(t for t in s[1:] if t != ov[EOS])
        if toks and toks not in seen:
            seen.add(toks)
            out.append(([inv[t] for t in toks], lp))
    return out


def mrt_train(args):
    """REINFORCE 奖励微调：以 executor 的软奖励直接优化执行准确率。"""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    train_rows = prepare_rows(load_jsonl(data / "train.jsonl"))
    valid_rows = prepare_rows(load_jsonl(data / "valid.jsonl"))
    model, cv, ov = _load_ckpt(args.ckpt, device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = 0.0
    for step in range(1, args.steps + 1):
        t0 = time.time()
        model.train()  # evaluate() 会切到 eval 模式，每步必须切回
        batch = random.sample(train_rows, args.batch)
        total_loss, nb = 0.0, 0
        for r in batch:
            src, src_len, _ = collate([encode_row(r, cv, ov)])
            src, src_len = src.to(device), src_len.to(device)
            target = shape_from_shortkey(r["shape"])
            cands = sample_with_logp(model, src, src_len, ov, k=args.k, temp=args.temp)
            if not cands:
                continue
            rewards = torch.tensor([soft_reward(t, target) for t, _ in cands],
                                   device=device)
            logps = torch.stack([lp for _, lp in cands])
            adv = rewards - rewards.mean()
            denom = adv.abs().sum().clamp(min=1e-8)
            loss = -((logps * adv).sum() / denom)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            nb += 1
        if step % args.eval_every == 0 or step == args.steps:
            acc, vr = evaluate(model, valid_rows, cv, ov, device, limit=args.eval_size)
            print(f"mrt step {step:4d} | loss {total_loss/max(1,nb):+.4f} "
                  f"| valid 执行准确率 {acc:.3f} | 合法率 {vr:.3f} | "
                  f"{time.time()-t0:.0f}s", flush=True)
            if acc >= best:
                best = acc
                torch.save({"model": model.state_dict(), "cv": cv, "ov": ov,
                            "config": {"emb": 128, "hidden": 256}},
                           out_dir / "best.pt")
    print(f"[MRT] 最优 valid 执行准确率: {best:.3f} -> {out_dir/'best.pt'}")


# ------------------------------------------------------------ 指标

def execution_accuracy(decoded_tokens, target_shapes):
    ok = valid = 0
    for toks, shape_key in zip(decoded_tokens, target_shapes):
        if not toks:
            continue
        try:
            node = parse_tokens(toks)
            valid += 1
            if node.shape == shape_from_shortkey(shape_key):
                ok += 1
        except (ValueError, TypeError, IndexError):
            continue
    return ok / max(1, len(target_shapes)), valid / max(1, len(target_shapes))


# ------------------------------------------------------------ 训练

def evaluate(model, rows, cv, ov, device, beam=0, limit=400, return_details=False):
    model.eval()
    idx = list(range(len(rows)))
    decoded, targets, depths = [], [], []
    for i in range(0, min(limit, len(rows)), 64):
        chunk = [rows[j] for j in idx[i:i + 64]]
        samples = [encode_row(r, cv, ov) for r in chunk]
        src, src_len, _ = collate(samples)
        src, src_len = src.to(device), src_len.to(device)
        if beam:
            for b in range(len(chunk)):
                decoded.append(beam_decode(model, src[b:b + 1], src_len[b:b + 1], ov, k=beam))
        else:
            decoded.extend(greedy_decode(model, src, src_len, ov))
        targets.extend(r["shape"] for r in chunk)
        depths.extend(r.get("depth", 0) for r in chunk)
    acc, valid_rate = execution_accuracy(decoded, targets)
    if return_details:
        return acc, valid_rate, decoded, targets, depths
    return acc, valid_rate


DEPTH_BANDS = [(0, 5), (6, 7), (8, 9), (10, 11), (12, 99)]


def _by_depth_lines(decoded, targets, depths):
    lines = []
    for lo, hi in DEPTH_BANDS:
        sel = [(dec, t) for dec, d, t in zip(decoded, depths, targets) if lo <= d <= hi]
        if not sel:
            continue
        dec, tg = zip(*sel)
        b_acc, b_vr = execution_accuracy(dec, list(tg))
        lines.append(f"  深度 {lo:2d}-{hi if hi < 99 else '∞'}: n={len(sel):4d} "
                     f"执行准确率 {b_acc:.3f}  合法率 {b_vr:.3f}")
    return lines


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    train_rows = prepare_rows(load_jsonl(data / "train.jsonl"))
    valid_rows = prepare_rows(load_jsonl(data / "valid.jsonl"))
    if args.train_size and args.train_size < len(train_rows):
        train_rows = random.Random(args.seed).sample(train_rows, args.train_size)
    cv = char_vocab()
    ov = build_output_vocab(train_rows)
    print(f"train={len(train_rows)} valid={len(valid_rows)} "
          f"src_vocab={len(cv) + 3} tgt_vocab={len(ov)} device={device}", flush=True)

    model = Seq2Seq(len(cv) + 3, len(ov), args.emb, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    pad_id = ov[PAD]

    # 课程：--curriculum "2:6,5:6,8:8" = (最大深度, epoch数) 分阶段
    phases = []
    if args.curriculum:
        for part in args.curriculum.split(","):
            md, ep = part.split(":")
            phases.append((int(md), int(ep)))
    else:
        phases = [(10 ** 9, args.epochs)]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = 0.0
    metrics = []
    epoch_no = 0
    for max_depth, n_epochs in phases:
        rows = [r for r in train_rows if r["depth"] <= max_depth] or train_rows
        print(f"[课程阶段] depth<={max_depth}: {len(rows)} 样本 × {n_epochs} epochs", flush=True)
        for _ in range(n_epochs):
            epoch_no += 1
            model.train()
            random.shuffle(rows)
            t0 = time.time()
            total_loss, total_tok, hit_tok = 0.0, 0, 0
            for i in range(0, len(rows), args.batch):
                chunk = rows[i:i + args.batch]
                src, src_len, tgt = collate([encode_row(r, cv, ov) for r in chunk])
                src, src_len, tgt = src.to(device), src_len.to(device), tgt.to(device)
                logits = model(src, src_len, tgt, ov)
                mask = tgt[:, 1:] != pad_id
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       tgt[:, 1:].reshape(-1),
                                       reduction="none")
                loss = (loss * mask.reshape(-1).float()).sum() / mask.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item() * mask.sum().item()
                total_tok += mask.sum().item()
                hit_tok += (logits.argmax(-1) == tgt[:, 1:]).masked_select(mask).sum().item()
            do_eval = (epoch_no % args.eval_every == 0) or epoch_no == args.epochs
            if do_eval:
                exec_acc, prog_valid = evaluate(model, valid_rows, cv, ov, device,
                                                limit=args.eval_size)
                metrics.append({"epoch": epoch_no, "phase_max_depth": max_depth,
                                "loss": total_loss / total_tok,
                                "token_acc": hit_tok / total_tok,
                                "exec_acc": exec_acc, "prog_valid": prog_valid})
                print(f"epoch {epoch_no:4d} | depth<={max_depth} "
                      f"| loss {total_loss/total_tok:.4f} "
                      f"| token_acc {hit_tok/total_tok:.3f} "
                      f"| valid 执行准确率 {exec_acc:.3f} "
                      f"| 程序合法率 {prog_valid:.3f} | {time.time()-t0:.0f}s", flush=True)
                if exec_acc >= best:
                    best = exec_acc
                    torch.save({"model": model.state_dict(), "cv": cv, "ov": ov,
                                "config": vars(args)}, out_dir / "best.pt")
                with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2)
            else:
                print(f"epoch {epoch_no:4d} | depth<={max_depth} "
                      f"| loss {total_loss/total_tok:.4f} "
                      f"| token_acc {hit_tok/total_tok:.3f} | {time.time()-t0:.0f}s",
                      flush=True)
    print(f"最优 valid 执行准确率: {best:.3f} -> {out_dir/'best.pt'}")


def _load_ckpt(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cv, ov = ckpt["cv"], ckpt["ov"]
    cfg = ckpt["config"]
    model = Seq2Seq(len(cv) + 3, len(ov), cfg.get("emb", 64), cfg.get("hidden", 128)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cv, ov


def eval_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cv, ov = _load_ckpt(args.ckpt, device)
    if args.sample_k:
        for name in ("valid", "test", "test_campaign"):
            p = Path(args.data) / f"{name}.jsonl"
            if not p.exists():
                continue
            rows = prepare_rows(load_jsonl(p))
            acc = pass_at_k(model, rows, cv, ov, device, k=args.sample_k,
                            temp=args.temp, limit=args.eval_size)
            print(f"{name:16s} pass@{args.sample_k} (语法掩码采样+执行验证): {acc:.3f}")
        return
    for name in ("valid", "test", "test_campaign"):
        p = Path(args.data) / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = prepare_rows(load_jsonl(p))
        if args.by_depth and name in ("valid", "test"):
            # 一次 beam 解码，同时出汇总与分桶
            acc, vr, decoded, targets, depths = evaluate(
                model, rows, cv, ov, device, beam=args.beam or 5,
                limit=args.eval_size, return_details=True)
            print(f"{name:16s} beam{args.beam or 5}: 执行准确率 {acc:.3f}  合法率 {vr:.3f}")
            for l in _by_depth_lines(decoded, targets, depths):
                print(l)
            continue
        g_acc, g_val = evaluate(model, rows, cv, ov, device, limit=args.eval_size)
        line = f"{name:16s} 贪心: 执行准确率 {g_acc:.3f}  程序合法率 {g_val:.3f}"
        if args.beam:
            b_acc, b_val = evaluate(model, rows, cv, ov, device, beam=args.beam,
                                    limit=args.eval_size)
            line += f" | beam{args.beam}: 执行准确率 {b_acc:.3f}  合法率 {b_val:.3f}"
        print(line)


def demo_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cv, ov = _load_ckpt(args.ckpt, device)
    rows = prepare_rows(load_jsonl(Path(args.data) / "test_campaign.jsonl"))
    random.shuffle(rows)
    for r in rows[: args.n]:
        src, src_len, _ = collate([encode_row(r, cv, ov)])
        src, src_len = src.to(device), src_len.to(device)
        toks = greedy_decode(model, src, src_len, ov)[0]
        try:
            prog = parse_tokens(toks).to_program()
            ok = parse_tokens(toks).shape == shape_from_shortkey(r["shape"])
        except ValueError:
            prog, ok = "（非法程序）", False
        print(f"目标: {r['shape']}\n预测: {prog[:160]}\n{'✓' if ok else '✗'}\n")


def main(argv=None):
    p = argparse.ArgumentParser(description="第 1 步：seq2seq + attention 基线")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--out", default="ckpt")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--train-size", type=int, default=0, help="子采样训练集大小（0=全部）")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--emb", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--eval-every", type=int, default=1, help="每 N 个 epoch 评估一次")
    t.add_argument("--curriculum", default="", help='课程式训练，如 "2:6,5:6,8:8"')
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--eval-size", type=int, default=400)

    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default="ckpt/best.pt")
    e.add_argument("--data", default="data")
    e.add_argument("--beam", type=int, default=0)
    e.add_argument("--eval-size", type=int, default=400)
    e.add_argument("--by-depth", action="store_true", help="按程序深度分桶报告执行准确率")
    e.add_argument("--sample-k", type=int, default=0, help="采样验证搜索的候选数 K（pass@k）")
    e.add_argument("--temp", type=float, default=1.0, help="采样温度")

    d = sub.add_parser("demo")
    d.add_argument("--ckpt", default="ckpt/best.pt")
    d.add_argument("--data", default="data")
    d.add_argument("-n", type=int, default=5)

    m = sub.add_parser("mrt", help="REINFORCE 奖励微调（执行准确率奖励）")
    m.add_argument("--ckpt", default="ckpt/best.pt")
    m.add_argument("--data", default="data")
    m.add_argument("--out", default="ckpt_mrt")
    m.add_argument("--steps", type=int, default=300)
    m.add_argument("--batch", type=int, default=16)
    m.add_argument("--k", type=int, default=8)
    m.add_argument("--temp", type=float, default=1.0)
    m.add_argument("--lr", type=float, default=5e-5)
    m.add_argument("--eval-every", type=int, default=25)
    m.add_argument("--eval-size", type=int, default=400)
    m.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    {"train": train, "eval": eval_cmd, "demo": demo_cmd, "mrt": mrt_train}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
