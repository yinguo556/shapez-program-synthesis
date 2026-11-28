"""采样器：逆分解（图形 -> 生产树）与前向（随机程序 -> 图形）。

正确性策略：**一切构造都经执行器验证**。

核心定理（对照游戏 bundle.js 的 cloneAndStackWith 逐行核实）：
  stack(A, B) 把 B 当作刚性块放到 pad 层：
      pad = 1 + max{ r[q] : q 是 B 底层(B0)已填列 }
  其中 r[q] = A 第 q 列最高已填层号（全空为 -1）。
  推论：
  - B0 的列 ⊆ A 顶层列        => pad = 1 + topA，纯拼接（"电梯"）；
  - B0 的列在 A 中全空         => pad 变低，B 去填 A 底层的洞（合并成一层）；
  - 悬挑构造（游戏 20 关 logo 的官方解法）：
        列二分 (F, G)：PF=[X∩F, Y∩F]，PG=[X∩G, Y∩G]，
        则 stack(PF, PG) 时 PG 的底层列在 PF 中 r=-1 => pad=0，
        两块并排拼回 [X, Y]。每块若只剩单边两列，用"垃圾钉"：
        共享牺牲列 c 把两层钉成刚性块（pad=1），再用切割把 c 切掉。
"""

import random
from collections import deque

from .program import Node
from .shapes import (
    COLORS,
    MIX_RECIPES,
    SUBSHAPES,
    Shape,
    normalize,
    quadrant_count,
    shape_is_empty,
)

# ---------------------------------------------------------------------
# 单层构造：BFS 预计算 "完整单层 -> 保留指定象限子集" 的最短切割/旋转序列
# ---------------------------------------------------------------------

_OPS_1L = ("cut_left", "cut_right", "rot_cw", "rot_ccw", "rot_180")
_FULL = frozenset((0, 1, 2, 3))
_LEFT = frozenset((2, 3))
_EDGE_FILTERS = [_LEFT, frozenset((0, 1)), frozenset((0, 3)), frozenset((1, 2))]


def _rot_subset_cw(s):
    return frozenset((q + 1) % 4 for q in s)


def _apply_op_1l(subset, op):
    if op == "cut_left":
        return frozenset(q for q in subset if q in (2, 3))
    if op == "cut_right":
        return frozenset(q for q in subset if q in (0, 1))
    if op == "rot_cw":
        return _rot_subset_cw(subset)
    if op == "rot_ccw":
        return frozenset((q - 1) % 4 for q in subset)
    if op == "rot_180":
        return frozenset((q + 2) % 4 for q in subset)
    raise ValueError(op)


def _bfs_subset_paths():
    paths = {_FULL: ()}
    queue = deque([_FULL])
    while queue:
        cur = queue.popleft()
        for op in _OPS_1L:
            nxt = _apply_op_1l(cur, op)
            if nxt and nxt not in paths:
                paths[nxt] = paths[cur] + (op,)
                queue.append(nxt)
    return paths


_SUBSET_PATHS = _bfs_subset_paths()


def _extract_ops(keep: frozenset):
    """保留物理列 keep 的操作序列：旋转映射到左侧 -> cut_left -> 转回。"""
    if keep == _LEFT:
        return ("cut_left",)
    cur, rots = keep, []
    while cur != _LEFT:
        cur = _rot_subset_cw(cur)
        rots.append("rot_cw")
        if len(rots) > 4:
            raise ValueError(f"不可达过滤器: {keep}")
    inv = {"rot_cw": "rot_ccw", "rot_ccw": "rot_cw"}
    return tuple(rots) + ("cut_left",) + tuple(inv[r] for r in reversed(rots))


def _run_ops(node, ops_seq):
    for op in ops_seq:
        node = Node(op, (node,))
    return node


def _isolate(subshape: str, subset) -> Node:
    return _run_ops(Node("mine", (subshape,)), _SUBSET_PATHS[frozenset(subset)])


def _stack_all(nodes, rng: random.Random):
    nodes = list(nodes)
    while len(nodes) > 1:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        nodes.append(Node("stack", (a, b)))
    return nodes[0]


def _color_token(color: str, rng, mix_prob: float):
    if color in ("uncolored", "red", "green", "blue"):
        return color
    if rng.random() < mix_prob and color in MIX_RECIPES:
        a, b = MIX_RECIPES[color]
        return Node("mix", (a, b))
    return color


def _paint_layer(node, filled, rng, mix_prob):
    colors = {q: c for q, (s, c) in filled.items()}
    distinct = set(colors.values()) - {"uncolored"}
    if not distinct:
        return node
    if len(distinct) == 1:
        only = next(iter(distinct))
        if all(colors[q] == only for q in colors):
            return Node("paint", (node, _color_token(only, rng, mix_prob)))
    out = node
    for q in sorted(colors):
        c = colors[q]
        if c != "uncolored":
            out = Node("paint_quad", (out, str(q), _color_token(c, rng, mix_prob)))
    return out


def _build_single_layer(layer, rng, mix_prob) -> Node:
    """单层图形 -> 生产树：按子图形分组切出象限、互补堆叠合并、上色。"""
    filled = {q: layer[q] for q in range(4) if layer[q] is not None}
    by_sub = {}
    for q, (sub, _c) in filled.items():
        by_sub.setdefault(sub, []).append(q)

    parts = []
    for sub, qs in sorted(by_sub.items()):
        qs = sorted(qs)
        if frozenset(qs) in _SUBSET_PATHS:
            parts.append(_isolate(sub, qs))
        else:
            parts.append(_stack_all([_isolate(sub, (q,)) for q in qs], rng))

    union = _stack_all(parts, rng) if len(parts) > 1 else parts[0]
    return _paint_layer(union, filled, rng, mix_prob)


def _cols(layer) -> set:
    return {q for q in range(4) if layer[q] is not None}


def _filter_cols(layer, keep) -> tuple:
    return tuple(layer[q] if q in keep else None for q in range(4))


def _add_quad(layer, q, quad):
    layer = list(layer)
    layer[q] = quad
    return tuple(layer)


def _build_two_layers(bottom, top, rng, mix_prob, _depth=0) -> Node:
    """[bottom, top] -> 生产树。top 全空时退化为单层。失败抛 ValueError。

    策略（全部执行验证，调用方兜底）：
      1) 直接堆叠（top 列 ⊆ bottom 列 => pad=1 纯拼接）
      2) 垃圾钉 + 切割（需求列 ⊆ 某边缘，牺牲列在该边缘之外）
      3) 列二分悬挑（游戏 20 关 logo 技巧）
    """
    filled0, filled1 = _cols(bottom), _cols(top)
    if not filled0:
        raise ValueError("底层为空")
    if not filled1:
        return _build_single_layer(bottom, rng, mix_prob)
    target = (bottom, top)
    cands = []

    if filled1 <= filled0:
        cands.append(Node("stack", (
            _build_single_layer(bottom, rng, mix_prob),
            _build_single_layer(top, rng, mix_prob),
        )))

    need = filled0 | filled1
    for filt in _EDGE_FILTERS:
        if not need <= set(filt):
            continue
        spare = [q for q in range(4) if q not in filt]
        rng.shuffle(spare)
        for c in spare[:2]:
            junk = (rng.choice(SUBSHAPES), "uncolored")
            s0 = _build_single_layer(_add_quad(bottom, c, junk), rng, 0.0)
            s1 = _build_single_layer(_add_quad(top, c, junk), rng, 0.0)
            pinned = Node("stack", (s0, s1))
            cands.append(_run_ops(pinned, _extract_ops(filt)))

    if _depth < 4:
        for filt in _EDGE_FILTERS:
            other = set(range(4)) - set(filt)
            b_f, t_f = _filter_cols(bottom, filt), _filter_cols(top, filt)
            b_g, t_g = _filter_cols(bottom, other), _filter_cols(top, other)
            if not (_cols(b_f) and _cols(b_g)):
                continue
            try:
                pf = _build_two_layers(b_f, t_f, rng, mix_prob, _depth + 1)
                pg = _build_two_layers(b_g, t_g, rng, mix_prob, _depth + 1)
                cands.append(Node("stack", (pf, pg)))
                cands.append(Node("stack", (pg, pf)))
            except ValueError:
                continue

    rng.shuffle(cands)
    for cand in cands:
        if cand.shape == target:
            return cand
    raise ValueError("两层构造失败")


def _build_layers(layers, rng, mix_prob) -> Node:
    """多层图形（>=1 层）-> 生产树：随机层切分 + 执行验证。"""
    if len(layers) == 1:
        return _build_single_layer(layers[0], rng, mix_prob)
    if len(layers) == 2:
        return _build_two_layers(layers[0], layers[1], rng, mix_prob)
    js = list(range(1, len(layers)))
    rng.shuffle(js)
    for j in js:
        try:
            a = _build_layers(layers[:j], rng, mix_prob)
            b = _build_layers(layers[j:], rng, mix_prob)
            cand = Node("stack", (a, b))
            if cand.shape == normalize(layers):
                return cand
        except ValueError:
            continue
    raise ValueError("多层构造失败")


def _try_identity_wrap(node: Node, rng, prob: float) -> Node:
    if rng.random() >= prob:
        return node
    shape = node.shape
    candidates = [
        Node("rot_cw", (Node("rot_ccw", (node,)),)),
        Node("rot_ccw", (Node("rot_cw", (node,)),)),
        Node("rot_180", (Node("rot_180", (node,)),)),
        Node("stack", (Node("cut_left", (node,)), Node("cut_right", (node,)))),
    ]
    rng.shuffle(candidates)
    for cand in candidates:
        try:
            if cand.shape == shape:
                return cand
        except Exception:
            continue
    return node


def decompose(shape: Shape, rng: random.Random, mix_prob: float = 0.15,
              identity_prob: float = 0.1) -> Node:
    """逆分解：多级构造 + 执行验证。失败抛 ValueError（调用方重采样）。"""
    if shape_is_empty(shape):
        raise ValueError("空图形不可分解")
    node = _build_layers(shape, rng, mix_prob)
    node = _try_identity_wrap(node, rng, identity_prob)
    if node.shape != shape:
        raise ValueError("游戏规则下不可生产的图形")
    return node


# ---------------------------------------------------------------------
# 前向采样：随机程序 -> 图形
# ---------------------------------------------------------------------

_SHAPE_OPS = ("cut_left", "cut_right", "rot_cw", "rot_ccw", "rot_180")


def _random_shape_node(rng: random.Random, depth: int) -> Node:
    if depth <= 0 or rng.random() < 0.18:
        return Node("mine", (rng.choice(SUBSHAPES),))
    choice = rng.random()
    if choice < 0.30:
        return Node(rng.choice(_SHAPE_OPS), (_random_shape_node(rng, depth - 1),))
    if choice < 0.55:
        return Node(
            "stack",
            (_random_shape_node(rng, depth - 1), _random_shape_node(rng, depth - 1)),
        )
    if choice < 0.80:
        return Node("paint", (_random_shape_node(rng, depth - 1), rng.choice(COLORS)))
    return Node(
        "paint_quad",
        (_random_shape_node(rng, depth - 1), str(rng.randrange(4)), rng.choice(COLORS)),
    )


def sample_program(rng: random.Random, max_depth: int = 8) -> Node:
    for _ in range(50):
        node = _random_shape_node(rng, rng.randint(2, max_depth))
        shape = node.shape
        if shape_is_empty(shape) or len(shape) > 4 or quadrant_count(shape) == 0:
            continue
        if node.size() > 120:
            continue
        return node
    raise ValueError("前向采样多次失败")


# ---------------------------------------------------------------------
# 随机图形（逆分解的目标侧）
# ---------------------------------------------------------------------

def random_shape(rng: random.Random, max_layers: int = 4,
                 realistic: bool = True, empty_prob: float = 0.3) -> Shape:
    n_layers = rng.randint(1, max_layers)
    palette = rng.sample(COLORS, k=rng.randint(1, 3))
    layers = []
    for _ in range(n_layers):
        layer = []
        sub = rng.choice(SUBSHAPES)
        for _q in range(4):
            if rng.random() < empty_prob:
                layer.append(None)
            elif realistic:
                layer.append((sub, rng.choice(palette)))
            else:
                layer.append((rng.choice(SUBSHAPES), rng.choice(COLORS)))
        layers.append(tuple(layer))
    shape = normalize(tuple(layers))
    if shape_is_empty(shape):
        q = (rng.choice(SUBSHAPES), "uncolored")
        return ((q, q, q, q),)
    return shape
