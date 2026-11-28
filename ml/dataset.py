"""数据集生成器 + 回环自检（第 0 步的验收工具）。

用法：
    python -m ml.dataset selftest                 # 回环自检：编解码/操作语义/逆分解覆盖率
    python -m ml.dataset gen --train 20000 \
        --valid 1000 --test 1000 --out data/      # 生成并导出数据集(jsonl)

导出格式（每行一个样本）：
    {"shape": "RuCw--Cw:----Ru--", "program": "(stack ...)",
     "depth": 9, "size": 17, "n_layers": 2, "n_quadrants": 6,
     "n_colors": 2, "n_subshapes": 2, "split": "train"}
"""

import argparse
import json
import random
import sys
from pathlib import Path

from .levels import CAMPAIGN_SHAPES, SPECIAL_SHAPES
from .program import Node
from .sampler import decompose, random_shape, sample_program
from .shapes import (
    COLORS,
    SUBSHAPES,
    mix_colors,
    quadrant_count,
    shape_from_shortkey,
    shape_to_shortkey,
    used_colors,
    used_subshapes,
    QUADRANT_NAMES,
)

OPS = (
    "mine", "cut_left", "cut_right", "cut_quad",
    "rot_cw", "rot_ccw", "rot_180",
    "stack", "paint", "paint_quad", "mix",
)


# ---------------------------------------------------------------- 自检

def selftest() -> int:
    rng = random.Random(42)
    failures = 0

    def check(name, cond):
        nonlocal failures
        status = "ok" if cond else "FAIL"
        if not cond:
            failures += 1
        print(f"  [{status}] {name}")

    print("== 1. 短代码编解码回环 ==")
    for i in range(300):
        s = random_shape(rng, realistic=(i % 2 == 0))
        if shape_from_shortkey(shape_to_shortkey(s)) != s:
            check(f"roundtrip {shape_to_shortkey(s)}", False)
            break
    else:
        check("300 个随机图形 key<->Shape 回环", True)

    print("== 2. 操作语义（与 bundle.js 核实过的行为） ==")
    from . import ops
    circle = ops.mine("circle")
    check("mine = 单层无色圆 CuCuCuCu", shape_to_shortkey(circle) == "CuCuCuCu")
    two = ops.stack(circle, ops.mine("rect"))
    check("stack(圆, 矩形) = 2 层", len(two) == 2 and shape_to_shortkey(two) == "CuCuCuCu:RuRuRuRu")
    l_half, r_half = ops.cut_left(circle), ops.cut_right(circle)
    check("cut 左/右半块", shape_to_shortkey(l_half) == "----CuCu" and shape_to_shortkey(r_half) == "CuCu----")
    check("半块互补堆叠合并回单层", ops.stack(l_half, r_half) == circle)
    check("rot_cw^4 = 恒等", ops.rot_cw(ops.rot_cw(ops.rot_cw(ops.rot_cw(circle)))) == circle)
    check("rot_180 = cw^2", ops.rot_180(circle) == ops.rot_cw(ops.rot_cw(circle)))
    check("rot_cw 象限次序 [a,b,c,d]->[d,a,b,c]",
          shape_to_shortkey(ops.rot_cw(ops.paint_quad(circle, 0, "red"))) == "CuCrCuCu")
    painted = ops.paint(circle, "red")
    check("paint 整图上色", shape_to_shortkey(painted) == "CrCrCrCr")
    check("paint_quad 单象限", shape_to_shortkey(ops.paint_quad(painted, 2, "blue")) == "CrCrCbCr")
    check("mix(red,green)=yellow", mix_colors("red", "green") == "yellow")
    check("mix(yellow,blue)=white", mix_colors("yellow", "blue") == "white")
    check("mix(x,uncolored)=x", mix_colors("purple", "uncolored") == "purple")

    print("== 3. 堆叠器'放低'语义 ==")
    # 下层仅 TR，上层 2 层：最紧列（TR, r=0）决定 pad=1，B 整体落第 1、2 层
    a = shape_from_shortkey("Cu------")
    b = shape_from_shortkey("CpRpCp--:SwSwSwSw")
    got = ops.stack(a, b)
    check("刚性块下落", shape_to_shortkey(got) == "Cu------:CpRpCp--:SwSwSwSw")

    print("== 4. 26 关 + 特殊图形逆分解覆盖率 ==")
    from .levels import REQUIRES_UNSTACKER
    all_keys = CAMPAIGN_SHAPES + SPECIAL_SHAPES
    skipped = [k for k in all_keys if k in REQUIRES_UNSTACKER]
    expected = len(all_keys) - len(skipped)
    ok = 0
    sizes, depths = [], []
    for key in all_keys:
        if key in REQUIRES_UNSTACKER:
            continue
        try:
            node = decompose(shape_from_shortkey(key), rng)
            assert node.shape == shape_from_shortkey(key)
            sizes.append(node.size())
            depths.append(node.depth())
            ok += 1
        except ValueError:
            check(f"分解失败: {key}", False)
    check(f"campaign+special 分解成功 {ok}/{expected}"
          + (f"（跳过需拆层器: {sorted(set(skipped))}）" if skipped else ""), ok == expected)
    if sizes:
        print(f"       程序规模 avg={sum(sizes)/len(sizes):.1f} max={max(sizes)}  深度 avg={sum(depths)/len(depths):.1f} max={max(depths)}")

    print("== 5. 随机图形逆分解成功率（执行验证） ==")
    for realistic in (True, False):
        ok, total = 0, 0
        for _ in range(400):
            s = random_shape(rng, realistic=realistic)
            total += 1
            try:
                node = decompose(s, rng)
                if node.shape == s:
                    ok += 1
            except ValueError:
                pass
        print(f"       realistic={realistic}: {ok}/{total} = {ok/total:.1%}")

    print("== 6. 前向采样 ==")
    node = sample_program(rng)
    check(f"sample_program 可执行且非空: {node.to_program()[:60]}...", node.shape and len(node.shape) >= 1)

    print()
    if failures:
        print(f"自检失败 {failures} 项")
        return 1
    print("自检全部通过 ✓")
    return 0


# ---------------------------------------------------------------- 数据集生成

def _record(node: Node, split: str) -> dict:
    shape = node.shape
    return {
        "shape": shape_to_shortkey(shape),
        "program": node.to_program(),
        "depth": node.depth(),
        "size": node.size(),
        "n_layers": len(shape),
        "n_quadrants": quadrant_count(shape),
        "n_colors": len(used_colors(shape)),
        "n_subshapes": len(used_subshapes(shape)),
        "split": split,
    }


def _pool(n: int, rng: random.Random, source: str, realistic: bool,
          identity_prob: float = 0.1) -> dict:
    """生成 n 个不重复图形的最短程序池。source: inverse(逆分解) / forward(随机程序)"""
    pool: dict[str, Node] = {}
    attempts = 0
    while len(pool) < n and attempts < n * 60:
        attempts += 1
        try:
            if source == "forward":
                node = sample_program(rng)
            else:
                node = decompose(random_shape(rng, realistic=realistic),
                                 rng, identity_prob=identity_prob)
        except ValueError:
            continue
        key = shape_to_shortkey(node.shape)
        if key not in pool or node.size() < pool[key].size():
            pool[key] = node
    if len(pool) < n:
        print(f"  [warn] 池子未满: {len(pool)}/{n} (attempts={attempts})")
    return pool


def _split_iid(pool: dict, rng, train_n, valid_n, test_n):
    keys = list(pool)
    rng.shuffle(keys)
    return (
        keys[:train_n],
        keys[train_n:train_n + valid_n],
        keys[train_n + valid_n:train_n + valid_n + test_n],
    )


def _split_depth(pool: dict, rng, train_n, valid_n, test_n,
                 train_max_depth, valid_lo, valid_hi):
    by_depth: dict[int, list] = {}
    for key, node in pool.items():
        by_depth.setdefault(node.depth(), []).append(key)
    train = [k for d, ks in sorted(by_depth.items()) if d <= train_max_depth for k in ks]
    valid = [k for d, ks in sorted(by_depth.items()) if valid_lo <= d <= valid_hi for k in ks]
    test = [k for d, ks in sorted(by_depth.items()) if d > valid_hi for k in ks]
    rng.shuffle(train), rng.shuffle(valid), rng.shuffle(test)
    return train[:train_n], valid[:valid_n], test[:test_n]


def build_vocab(train_keys, pool) -> list:
    tokens = set(OPS) | set(SUBSHAPES) | set(COLORS) | set(QUADRANT_NAMES) | {"0", "1", "2", "3", "(", ")"}
    return sorted(tokens)


def generate(args) -> int:
    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"生成程序池: inverse(realistic={args.realistic}) + forward ...")
    pool_inverse = _pool(args.train + args.valid + args.test, rng, "inverse",
                         args.realistic, identity_prob=args.identity_prob)
    pool_forward = _pool(args.train // 2, rng, "forward", args.realistic)
    pool = {**pool_forward, **pool_inverse}

    if args.split == "iid":
        tr, va, te = _split_iid(pool, rng, args.train, args.valid, args.test)
    else:
        tr, va, te = _split_depth(pool, rng, args.train, args.valid, args.test,
                                  args.train_max_depth, args.valid_lo, args.valid_hi)

    def dump(path, keys, split):
        with open(path, "w", encoding="utf-8") as f:
            for k in keys:
                f.write(json.dumps(_record(pool[k], split), ensure_ascii=False) + "\n")

    dump(out_dir / "train.jsonl", tr, "train")
    dump(out_dir / "valid.jsonl", va, "valid")
    dump(out_dir / "test.jsonl", te, "test")
    print(f"train={len(tr)} valid={len(va)} test={len(te)} -> {out_dir}")

    # 战役图形固定测试集（真实分布；纯堆叠体系不可生产的图形跳过，见 levels.REQUIRES_UNSTACKER）
    from .levels import REQUIRES_UNSTACKER
    camp_ok = 0
    with open(out_dir / "test_campaign.jsonl", "w", encoding="utf-8") as f:
        for key in CAMPAIGN_SHAPES + SPECIAL_SHAPES:
            if key in REQUIRES_UNSTACKER:
                continue
            try:
                node = decompose(shape_from_shortkey(key), rng)
                f.write(json.dumps(_record(node, "campaign"), ensure_ascii=False) + "\n")
                camp_ok += 1
            except ValueError:
                print(f"  [warn] 战役图形分解失败: {key}")
    print(f"campaign={camp_ok} -> test_campaign.jsonl")

    meta = {
        "seed": args.seed,
        "split": args.split,
        "train_max_depth": args.train_max_depth if args.split == "depth" else None,
        "vocab": build_vocab(tr, pool),
        "counts": {"train": len(tr), "valid": len(va), "test": len(te), "campaign": camp_ok},
        "format": "jsonl: {shape, program, depth, size, n_layers, n_quadrants, n_colors, n_subshapes, split}",
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"meta.json 写出（vocab {len(meta['vocab'])} 词）")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="shapez-ml 数据集生成器")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="回环自检")

    g = sub.add_parser("gen", help="生成数据集")
    g.add_argument("--train", type=int, default=20000)
    g.add_argument("--valid", type=int, default=1000)
    g.add_argument("--test", type=int, default=1000)
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--split", choices=("iid", "depth"), default="iid",
                   help="iid=随机切分; depth=按程序深度切分（组合泛化实验）")
    g.add_argument("--realistic", action="store_true", help="逆分解目标用贴近关卡的分布")
    g.add_argument("--identity-prob", type=float, default=0.1,
                   help="逆分解时包裹恒等变换（冗余操作）的概率，即数据增强强度")
    g.add_argument("--train-max-depth", type=int, default=5)
    g.add_argument("--valid-lo", type=int, default=6)
    g.add_argument("--valid-hi", type=int, default=7)
    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    return generate(args)


if __name__ == "__main__":
    sys.exit(main())
