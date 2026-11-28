"""神经启发式 + 符号搜索（AlphaZero 式分工的极简版）。

搜索空间：状态 = 图形（短代码），动作 = 白盒操作（切割/旋转/上色/堆叠），
初始 = 4 种挖矿基形，终止 = 目标图形。按构造，搜到即正确（任意深度）。
启发式：学习版（GRU 编码器余弦相似度）/ 手工版（层×象限重合率）/ 无（纯波前）。

用法:
    python -m ml.planner eval --ckpt ckpt/best.pt --data data_depth --limit 200
    python -m ml.planner one --shape RuCw--Cw:----Ru-- --heuristic neural --ckpt ckpt/best.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from . import ops
from .program import parse_tokens
from .seq2seq import _load_ckpt, char_vocab
from .shapes import (COLORS, SUBSHAPES, shape_from_shortkey, shape_to_shortkey)

BASES = [ops.mine(s) for s in SUBSHAPES]
PAINT_COLORS = [c for c in COLORS if c != "uncolored"]


# ------------------------------------------------------------ 启发式

class NeuralHeuristic:
    """训练好的 GRU 编码器做相似度指南针：cosine(编码(中间形), 编码(目标))。"""

    def __init__(self, ckpt, device):
        self.model, self.cv, _ov = _load_ckpt(ckpt, device)
        self.model.eval()
        self.device = device
        self._tvec = None

    def _encode(self, shapes):
        ids = []
        for s in shapes:
            ids.append([self.cv[c] for c in shape_to_shortkey(s)] + [2])
        n = len(ids)
        mx = max(len(x) for x in ids)
        src = torch.zeros(n, mx, dtype=torch.long)
        ln = torch.zeros(n, dtype=torch.long)
        for i, x in enumerate(ids):
            src[i, :len(x)] = torch.tensor(x)
            ln[i] = len(x)
        with torch.no_grad():
            out, _ = self.model.enc(src.to(self.device), ln.to(self.device))
        mask = (torch.arange(mx, device=self.device)[None, :]
                < ln.to(self.device)[:, None]).unsqueeze(-1).float()
        vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return vec / vec.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def set_target(self, target):
        self._tvec = self._encode([target])[0]

    def score_batch(self, shapes, target):
        v = self._encode(shapes)
        cos = (v * self._tvec[None, :]).sum(1).tolist()
        return [f + 0.05 * c for f, c in zip(cell_match(shapes, target), cos)]


def cell_f1(partial, target):
    """填充单元上的 F1（空-空不算匹配——这是初版 cell_match 的致命缺陷）。"""
    correct = pred = tgt = 0
    for l in range(4):
        for q in range(4):
            a = partial[l][q] if l < len(partial) else None
            b = target[l][q] if l < len(target) else None
            if a is not None:
                pred += 1
            if b is not None:
                tgt += 1
            if a is not None and a == b:
                correct += 1
    if pred == 0 or tgt == 0 or correct == 0:
        return 0.0
    p, r = correct / pred, correct / tgt
    return 2 * p * r / (p + r)


def cell_match(shapes, target):
    """手工启发式：逐形状 F1。"""
    return [cell_f1(s, target) for s in shapes]


def none_h(shapes, _target):
    return [0.0] * len(shapes)


# ------------------------------------------------------------ 搜索器

class Searcher:
    def __init__(self, heuristic, beam=96, iters=60, depth_penalty=0.005,
                 max_gen=200000, time_budget=120.0):
        self.h = heuristic
        self.beam = beam
        self.iters = iters
        self.w = depth_penalty
        self.max_gen = max_gen
        self.time_budget = time_budget

    @staticmethod
    def _unary(shape):
        for name, f in (("cut_left", ops.cut_left), ("cut_right", ops.cut_right),
                        ("rot_cw", ops.rot_cw), ("rot_ccw", ops.rot_ccw),
                        ("rot_180", ops.rot_180)):
            r = f(shape)
            if r and r != shape:
                yield (name, (), r)
        for c in PAINT_COLORS:
            if ops.paint(shape, c) != shape:
                yield ("paint", (c,), ops.paint(shape, c))
        for q in range(4):
            for c in PAINT_COLORS:
                r = ops.paint_quad(shape, q, c)
                if r != shape:
                    yield ("paint_quad", (q, c), r)

    def solve(self, target):
        tkey = shape_to_shortkey(target)
        t0 = time.time()
        info = {}          # key -> (op, parent_keys, literals)
        depth = {}         # key -> int
        generated = set()

        def reg(shape, rec, d):
            k = shape_to_shortkey(shape)
            if not k or k in generated or len(generated) >= self.max_gen:
                return None
            generated.add(k)
            info[k] = rec
            depth[k] = d
            return k

        beam_keys = []
        for b in BASES:
            k = reg(b, ("mine", (), (b[0][0][0],)), 0)
            if k:
                beam_keys.append(k)
        # 宏动作：每个基形 × 可达象限子集（全层/4半块/4单块）一步直达，
        # 消除"先切后拼"路径上的暂时性 F1 回退。
        from .sampler import _SUBSET_PATHS, _run_ops
        from .program import Node
        for b in BASES:
            bkey = shape_to_shortkey(b)
            if bkey not in info:
                continue
            for subset, op_path in _SUBSET_PATHS.items():
                if subset == frozenset((0, 1, 2, 3)):
                    continue
                r = _run_ops(Node("mine", (b[0][0][0],)), op_path).shape
                k = reg(r, ("macro", (bkey,), (op_path,)), 1)
                if k:
                    beam_keys.append(k)
        if tkey in info:
            return self._reconstruct(tkey, info), 0, time.time() - t0

        shapes = {k: shape_from_shortkey(k) for k in beam_keys}
        pool = list(beam_keys)  # 可与基形互叠（满层电梯构造需要）
        for _it in range(self.iters):
            if time.time() - t0 > self.time_budget:
                return None, len(generated), time.time() - t0
            cand = {}
            for k in beam_keys:
                s = shapes[k]
                d = depth[k] + 1
                for op, lit, r in self._unary(s):
                    nk = shape_to_shortkey(r)
                    if nk and nk not in info and nk not in cand:
                        cand[nk] = ((op, (k,), lit), d)
                for k2 in pool:
                    r = ops.stack(s, shapes[k2])
                    nk = shape_to_shortkey(r)
                    if nk and nk not in info and nk not in cand:
                        cand[nk] = (("stack", (k, k2), ()), d)
            if not cand:
                break
            keys = list(cand)
            scores = self.h.score_batch([shape_from_shortkey(k) for k in keys],
                                        target)
            # 单调性剪枝：只保留 F1 不低于当前束内最高水平太多的候选
            # （切断"层数通货膨胀"，给"先切后拼"的暂时性回退留出 0.2 余量）
            import sys as _sys
            if getattr(_sys.modules[__name__], "PRUNE", True):
                beam_best = 0.0
                for bk in beam_keys:
                    sc = self.h.score_batch([shapes[bk]], target)[0]
                    beam_best = max(beam_best, sc)
                keep = [i for i, sc in enumerate(scores)
                        if sc >= max(0.4, beam_best - 0.2)]
                if keep:
                    keys = [keys[i] for i in keep]
                    scores = [scores[i] for i in keep]
            order = sorted(range(len(keys)),
                           key=lambda i: -(scores[i] - self.w * cand[keys[i]][1]))
            nxt = []
            for i in order[:self.beam]:
                k = keys[i]
                info[k] = cand[k][0]
                depth[k] = cand[k][1]
                generated.add(k)
                shapes[k] = shape_from_shortkey(k)
                nxt.append(k)
            beam_keys = nxt
            pool = list(dict.fromkeys(beam_keys + [shape_to_shortkey(b) for b in BASES]))
            if tkey in info:
                return self._reconstruct(tkey, info), len(generated), time.time() - t0
        return None, len(generated), time.time() - t0

    @staticmethod
    def _reconstruct(key, info):
        def emit(k):
            op, parents, lit = info[k]
            if op == "macro":
                base_prog = emit(parents[0])
                prog = base_prog
                for o in lit[0]:
                    prog = "(" + o + " " + prog + ")"
                return prog
            parts = [op]
            for p in parents:
                parts.append(emit(p))
            parts.extend(str(x) for x in lit)
            return "(" + " ".join(parts) + ")"
        return emit(key)


# ------------------------------------------------------------ 双向搜索

class BiSearcher:
    """前向（基形->中点，宏动作+启发式束）与后向（目标->中点，无损逆操作）会师。

    后向逆操作（全部可验证、可无损还原）：
      - 旋转 x3（双射）；剥顶/剥底/逐层切分（剥下的部分存进边里，会师后递归求解）。
    会师后组合程序并用 executor 终验；失败则继续搜索。
    """

    def __init__(self, heuristic, beam=96, fwd_iters=8, bwd_iters=12,
                 time_budget=90.0, w=0.005, memo=None):
        self.h = heuristic
        self.beam = beam
        self.fwd_iters = fwd_iters
        self.bwd_iters = bwd_iters
        self.w = w
        self.time_budget = time_budget
        self.memo = memo if memo is not None else {}
        self.fwd = Searcher(heuristic, beam=beam, iters=fwd_iters,
                            time_budget=time_budget, depth_penalty=w)

    @staticmethod
    def _backward(shape):
        out = []
        for name, inv in (("rot_cw", "rot_ccw"), ("rot_ccw", "rot_cw"),
                          ("rot_180", "rot_180")):
            f = getattr(ops, name)
            out.append((f(shape), ("rot", inv, None)))
        n = len(shape)
        if n >= 2:
            top = shape[n - 1:]
            if ops.stack(shape[:-1], top) == shape:
                out.append((shape[:-1], ("stack", None, top)))
            bot = shape[:1]
            if ops.stack(bot, shape[1:]) == shape:
                out.append((shape[1:], ("stack", None, bot)))
            for i in range(1, n):
                a, b = shape[:i], shape[i:]
                if ops.stack(a, b) == shape:
                    out.append((a, ("stack", None, b)))
                    out.append((b, ("stack", None, a)))
        return [(p, op) for p, op in out if shape_to_shortkey(p)]

    def _prog_for(self, key, finfo, bnode, binfo, depth=0):
        prog = Searcher._reconstruct(key, finfo)
        node = bnode
        while binfo[node][0] is not None:
            kind, data, parent_toward_target, _lit = binfo[node]
            if kind == "rot":
                prog = "(%s %s)" % (data, prog)
            else:
                lit_prog = self._solve_sub(_lit, depth + 1)
                if lit_prog is None:
                    return None
                prog = "(stack %s %s)" % (prog, lit_prog)
            node = parent_toward_target
        return prog

    def _solve_sub(self, shape, depth):
        key = shape_to_shortkey(shape)
        if key in self.memo:
            return self.memo[key]
        if depth > 3:
            self.memo[key] = None
            return None
        saved = (self.fwd.iters, self.fwd.time_budget, self.bwd_iters)
        self.fwd.iters, self.fwd.time_budget, self.bwd_iters = 5, 20.0, 6
        try:
            prog = self._solve(shape, time.time(), time.time() + 25.0)
        finally:
            self.fwd.iters, self.fwd.time_budget, self.bwd_iters = saved
        self.memo[key] = prog
        return prog

    def _solve(self, target, t0, deadline):
        tkey = shape_to_shortkey(target)
        if tkey in self.memo:
            return self.memo[tkey]
        self.h.set_target(target)

        finfo, fdepth, fgen = {}, {}, set()
        def freg(shape, rec, d):
            k = shape_to_shortkey(shape)
            if not k or k in fgen:
                return None
            fgen.add(k); finfo[k] = rec; fdepth[k] = d
            return k
        beam = []
        for b in BASES:
            k = freg(b, ("mine", (), (b[0][0][0],)), 0)
            if k:
                beam.append(k)
        from .sampler import _SUBSET_PATHS, _run_ops
        from .program import Node
        for b in BASES:
            bkey = shape_to_shortkey(b)
            for subset, op_path in _SUBSET_PATHS.items():
                if subset == frozenset((0, 1, 2, 3)):
                    continue
                r = _run_ops(Node("mine", (b[0][0][0],)), op_path).shape
                k = freg(r, ("macro", (bkey,), (op_path,)), 1)
                if k:
                    beam.append(k)
        fshapes = {k: shape_from_shortkey(k) for k in beam}
        pool = list(beam)

        binfo = {tkey: (None, None, None, None)}
        bfront = [tkey]
        bgen = {tkey}
        meet = tkey if tkey in finfo else None

        for rnd in range(max(self.fwd_iters, self.bwd_iters)):
            if time.time() > deadline:
                break
            newb = []
            for k in bfront:
                for pred, op in self._backward(shape_from_shortkey(k)):
                    pk = shape_to_shortkey(pred)
                    if pk in bgen:
                        continue
                    bgen.add(pk)
                    kind, inv, lit = op
                    binfo[pk] = (kind, inv if kind == "rot" else None,
                                 k, lit if kind == "stack" else None)
                    newb.append(pk)
                    if pk in finfo:
                        meet = pk
                        break
                if meet:
                    break
            bfront = newb[: self.beam * 2]
            if meet:
                prog = self._prog_for(meet, finfo, meet, binfo)
                if prog and self._verified(prog, target):
                    self.memo[tkey] = prog
                    return prog
                meet = None
            cand = {}
            for k in beam:
                shp = fshapes[k]
                d = fdepth[k] + 1
                for op, lit, r in Searcher._unary(shp):
                    nk = shape_to_shortkey(r)
                    if nk and nk not in finfo and nk not in cand:
                        cand[nk] = ((op, (k,), lit), d)
                for k2 in pool:
                    r = ops.stack(shp, fshapes[k2])
                    nk = shape_to_shortkey(r)
                    if nk and nk not in finfo and nk not in cand:
                        cand[nk] = (("stack", (k, k2), ()), d)
            if cand:
                keys = list(cand)
                scores = self.h.score_batch([shape_from_shortkey(k) for k in keys],
                                            target)
                order = sorted(range(len(keys)),
                               key=lambda i: -(scores[i] - self.w * cand[keys[i]][1]))
                nb = []
                for i in order[: self.beam]:
                    k = keys[i]
                    finfo[k] = cand[k][0]
                    fdepth[k] = cand[k][1]
                    fgen.add(k)
                    fshapes[k] = shape_from_shortkey(k)
                    nb.append(k)
                beam = nb
                pool = list(dict.fromkeys(beam + [shape_to_shortkey(b) for b in BASES]))
                for k in nb:
                    if k in bgen:
                        meet = k
                        break
            if meet:
                prog = self._prog_for(meet, finfo, meet, binfo)
                if prog and self._verified(prog, target):
                    self.memo[tkey] = prog
                    return prog
                meet = None
        self.memo[tkey] = None
        return None

    @staticmethod
    def _verified(prog, target):
        try:
            return parse_tokens(prog.replace("(", " ").replace(")", " ").split()).shape == target
        except Exception:
            return False

    def solve(self, target):
        t0 = time.time()
        prog = self._solve(target, t0, t0 + self.time_budget)
        if prog is None and time.time() - t0 < self.time_budget:
            # 双向未会师：回退纯前向宏动作搜索
            self.memo.pop(shape_to_shortkey(target), None)
            fwd = Searcher(self.h, beam=max(self.beam, 128), iters=40,
                           time_budget=self.time_budget - (time.time() - t0))
            prog, _gen, _dt = fwd.solve(target)
        return prog, 0, time.time() - t0


# ------------------------------------------------------------ 评测

def make_heuristic(name, ckpt, device):
    if name == "neural":
        return NeuralHeuristic(ckpt, device)
    if name == "hand":
        return type("H", (), {"set_target": lambda s, t: None,
                              "score_batch": lambda s, shapes, t: cell_match(shapes, t)})()
    return type("H", (), {"set_target": lambda s, t: None,
                          "score_batch": lambda s, shapes, t: none_h(shapes, t)})()


def eval_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in ("test", "test_campaign"):
        p = Path(args.data) / f"{name}.jsonl"
        if p.exists():
            file_rows = [json.loads(l) for l in open(p, encoding="utf-8")]
            if name == "test":
                file_rows = file_rows[:args.limit]
            rows += file_rows
    if args.bidirectional:
        searcher = BiSearcher(make_heuristic("none", None, device),
                              beam=args.beam, fwd_iters=args.iters,
                              bwd_iters=args.iters + 4, time_budget=args.budget)
    else:
        searcher = Searcher(make_heuristic("none", None, device),
                            beam=args.beam, iters=args.iters, time_budget=args.budget)
    ok = verified = n = 0
    expansions = []
    for r in rows:
        target = shape_from_shortkey(r["shape"])
        h = make_heuristic(args.heuristic, args.ckpt, device)
        h.set_target(target)
        searcher.h = h
        prog, gen, dt = searcher.solve(target)
        n += 1
        expansions.append(gen)
        if prog is None:
            continue
        ok += 1
        try:
            if parse_tokens(prog.replace("(", " ").replace(")", " ").split()).shape == target:
                verified += 1
            else:
                print("!! 回溯程序执行不一致:", r["shape"], prog[:120])
        except Exception:
            print("!! 回溯程序无法解析:", r["shape"], prog[:120])
        print(f"[{n}] {r['shape'][:28]:28s} depth={r.get('depth',0):2d} "
              f"{'OK ' if prog else 'FAIL'} 生成{gen:6d} {dt:5.1f}s "
              f"| 累计 {ok}/{n} = {ok/n:.1%}", flush=True)
    print(f"启发式={args.heuristic} | 成功 {ok}/{n} = {ok/max(1,n):.1%} "
          f"| 回溯程序执行验证 {verified}/{ok} "
          f"| 平均生成状态 {sum(expansions)/max(1,n):.0f}")


def one_cmd(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = shape_from_shortkey(args.shape)
    h = make_heuristic(args.heuristic, args.ckpt, device)
    h.set_target(target)
    searcher = Searcher(h, beam=args.beam, iters=args.iters)
    prog, gen, dt = searcher.solve(target)
    print(f"目标: {args.shape}")
    if prog:
        print(f"程序: {prog}")
        print(f"生成状态 {gen} | {dt:.2f}s")
    else:
        print(f"预算内未找到（生成 {gen}）")


def main(argv=None):
    p = argparse.ArgumentParser(description="符号搜索 + 学习启发式")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default="ckpt/best.pt")
    e.add_argument("--data", default="data_depth")
    e.add_argument("--heuristic", choices=("neural", "hand", "none"),
                   default="neural")
    e.add_argument("--limit", type=int, default=200)
    e.add_argument("--beam", type=int, default=64)
    e.add_argument("--iters", type=int, default=40)
    e.add_argument("--budget", type=float, default=90.0)
    e.add_argument("--bidirectional", action="store_true")
    o = sub.add_parser("one")
    o.add_argument("--shape", required=True)
    o.add_argument("--ckpt", default="ckpt/best.pt")
    o.add_argument("--heuristic", choices=("neural", "hand", "none"),
                   default="hand")
    o.add_argument("--beam", type=int, default=96)
    o.add_argument("--iters", type=int, default=60)
    args = p.parse_args(argv)
    {"eval": eval_cmd, "one": one_cmd}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
