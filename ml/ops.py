"""五种机器操作的执行器，语义逐项与游戏 bundle.js 核实过：

- 切割（CutterSystem / shapeActionCutHalf）:
    cut_left  = cloneFilteredByQuadrants([2,3])  保留 左下+左上
    cut_right = cloneFilteredByQuadrants([0,1])  保留 右上+右下
    cut_quad  = cloneFilteredByQuadrants([q])    四向切割机，单象限
    （切割后 splice 掉全空层）
- 旋转（cloneRotateCW/CCW/180）:
    cw:  [a,b,c,d] -> [d,a,b,c]      ccw: [a,b,c,d] -> [b,c,d,a]
    180: [a,b,c,d] -> [c,d,a,b]      （仅层内象限循环，层序不变）
- 堆叠（cloneAndStackWith，本 DSL 中最 subtle 的操作）:
    下层 A、上层 B。逐列观察：
      r[q] = A 第 q 列最高已填层号（无则 -1）
      s[q] = B 第 q 列最低已填层号（游戏写死 4）
      g    = min_q(s[q]-r[q])        （最紧列的间隙）
      pad  = max(1-g, 0)
    把 A 克隆并向上补空层至 pad+len(B) 层，
    B 的第 m 层写到结果层 (pad+m)，逐象限 "A 槽位为空则填 B"。
    直观理解：B 被"放低"到 A 之上，最紧列恰好贴住，其余列可能悬空；
    因此堆叠可以在列内制造空档，也可能把两个单层合并为一层。
    最终 splice(4) 截断到 4 层。
- 上色（cloneAndPaintWith / cloneAndPaintWith4Colors）:
    paint      所有层所有非空象限 -> color
    paint_quad 所有层的第 q 象限  -> color（其余保持）
- 混色（enumColorMixingResults）: 颜色编号按位或，见 shapes.mix_colors
"""

from .shapes import (
    EMPTY_LAYER,
    MAX_LAYERS,
    Shape,
    mix_colors,
    normalize,
    shape_is_empty,
    SUBSHAPES,
    COLORS,
)

_BIG = 4  # 游戏 cloneAndStackWith 中 s 的初值（硬编码 4）


def mine(subshape: str) -> Shape:
    """采矿机：产出 1 层四个象限均为 (subshape, uncolored) 的图形。"""
    if subshape not in SUBSHAPES:
        raise ValueError(f"未知子图形: {subshape}")
    q = (subshape, "uncolored")
    return ((q, q, q, q),)


def _filter_quadrants(shape: Shape, keep) -> Shape:
    layers = []
    for layer in shape:
        layers.append(tuple(layer[q] if q in keep else None for q in range(4)))
    return normalize(layers)


def cut_left(shape: Shape) -> Shape:
    return _filter_quadrants(shape, (2, 3))


def cut_right(shape: Shape) -> Shape:
    return _filter_quadrants(shape, (0, 1))


def cut_quad(shape: Shape, quadrant: int) -> Shape:
    return _filter_quadrants(shape, (quadrant,))


def rot_cw(shape: Shape) -> Shape:
    return normalize(tuple((l[3], l[0], l[1], l[2]) for l in shape))


def rot_ccw(shape: Shape) -> Shape:
    return normalize(tuple((l[1], l[2], l[3], l[0]) for l in shape))


def rot_180(shape: Shape) -> Shape:
    return normalize(tuple((l[2], l[3], l[0], l[1]) for l in shape))


def stack(bottom: Shape, top: Shape) -> Shape:
    """克隆 A、把 B 叠到 A 上（见模块 docstring）。"""
    if shape_is_empty(bottom):
        return normalize(top)
    if shape_is_empty(top):
        return normalize(bottom)

    r = [-1, -1, -1, -1]
    for i in range(len(bottom) - 1, -1, -1):
        layer = bottom[i]
        for q in range(4):
            if layer[q] is not None and r[q] < i:
                r[q] = i
    s = [_BIG] * 4
    for c in range(len(top)):
        layer = top[c]
        for q in range(4):
            if layer[q] is not None and s[q] > c:
                s[q] = c

    g = min(s[q] - r[q] for q in range(4))
    pad = max(1 - g, 0)

    layers = [list(layer) for layer in bottom]
    while len(layers) < pad + len(top):
        layers.append(list(EMPTY_LAYER))
    for m, blayer in enumerate(top):
        target = layers[pad + m]
        for q in range(4):
            if target[q] is None:
                target[q] = blayer[q]

    return normalize(tuple(tuple(layer) for layer in layers[:MAX_LAYERS]))


def paint(shape: Shape, color: str) -> Shape:
    if color not in COLORS:
        raise ValueError(f"未知颜色: {color}")
    return normalize(
        tuple(
            tuple((q[0], color) if q is not None else None for q in layer)
            for layer in shape
        )
    )


def paint_quad(shape: Shape, quadrant: int, color: str) -> Shape:
    if color not in COLORS:
        raise ValueError(f"未知颜色: {color}")
    return normalize(
        tuple(
            tuple(
                (q[0], color) if (q is not None and i == quadrant) else q
                for i, q in enumerate(layer)
            )
            for layer in shape
        )
    )
