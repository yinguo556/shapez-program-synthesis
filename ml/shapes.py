"""shapez.io 图形数据结构 + 短代码编解码。

与游戏 ShapeDefinition 的语义一一对应（从 bundle.js 核实）：
- 图形 = 1~4 层，每层 4 象限，象限顺序 [右上, 右下, 左下, 左上]（顺时针）
- 每层 8 字符：象限的 子图形短码 + 颜色短码，空象限为 "--"
- 层与层之间用 ":" 分隔，第 0 层在最底部
"""

from typing import Optional, Tuple

# ---------------------------------------------------------------- 常量

SUBSHAPES = ("rect", "circle", "star", "windmill")
SUBSHAPE_TO_SHORTCODE = {"rect": "R", "circle": "C", "star": "S", "windmill": "W"}
SHORTCODE_TO_SUBSHAPE = {v: k for k, v in SUBSHAPE_TO_SHORTCODE.items()}

# 顺序即混色位编号（游戏源码 u=[uncolored,red,green,yellow,blue,purple,cyan,white]，
# mix(a, b) = colors[index[a] | index[b]]）——注意黄在蓝之前！
COLORS = ("uncolored", "red", "green", "yellow", "blue", "purple", "cyan", "white")
COLOR_TO_SHORTCODE = {
    "uncolored": "u",
    "red": "r",
    "green": "g",
    "blue": "b",
    "yellow": "y",
    "purple": "p",
    "cyan": "c",
    "white": "w",
}
SHORTCODE_TO_COLOR = {v: k for k, v in COLOR_TO_SHORTCODE.items()}
COLOR_INDEX = {name: i for i, name in enumerate(COLORS)}
INDEX_TO_COLOR = {i: name for name, i in COLOR_INDEX.items()}

# 象限索引（与游戏 p=[(1,-1),(1,1),(-1,1),(-1,-1)] 一致）
TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT, TOP_LEFT = 0, 1, 2, 3
QUADRANT_NAMES = ("tr", "br", "bl", "tl")
NAME_TO_QUADRANT = {name: i for i, name in enumerate(QUADRANT_NAMES)}

MAX_LAYERS = 4

# 类型别名：Quadrant = (子图形, 颜色) 或 None；Layer = 4 元组；Shape = 层元组（底层在前）
Quadrant = Optional[Tuple[str, str]]
Layer = Tuple[Quadrant, Quadrant, Quadrant, Quadrant]
Shape = Tuple[Layer, ...]

EMPTY_LAYER: Layer = (None, None, None, None)
EMPTY_SHAPE: Shape = ()


def make_quadrant(subshape: str, color: str) -> Quadrant:
    if subshape not in SUBSHAPE_TO_SHORTCODE:
        raise ValueError(f"未知子图形: {subshape}")
    if color not in COLOR_TO_SHORTCODE:
        raise ValueError(f"未知颜色: {color}")
    return (subshape, color)


def layer_is_empty(layer: Layer) -> bool:
    return all(q is None for q in layer)


def shape_is_empty(shape: Shape) -> bool:
    return len(shape) == 0


def normalize(layers) -> Shape:
    """去掉全空层并截断到 4 层（游戏 cut 会 splice 空层，stack 结果 splice(4)）。"""
    out = tuple(tuple(layer) for layer in layers if not layer_is_empty(layer))
    return out[:MAX_LAYERS]


def shape_to_shortkey(shape: Shape) -> str:
    parts = []
    for layer in shape:
        chars = []
        for q in layer:
            if q is None:
                chars.append("--")
            else:
                sub, color = q
                chars.append(SUBSHAPE_TO_SHORTCODE[sub] + COLOR_TO_SHORTCODE[color])
        parts.append("".join(chars))
    return ":".join(parts)


def shape_from_shortkey(key: str) -> Shape:
    if key == "":
        return EMPTY_SHAPE
    layers = []
    for layer_str in key.split(":"):
        if len(layer_str) != 8:
            raise ValueError(f"层必须是 8 字符: {layer_str!r}")
        layer = []
        for i in range(4):
            sub_code, color_code = layer_str[2 * i], layer_str[2 * i + 1]
            if sub_code == "-" and color_code == "-":
                layer.append(None)
                continue
            if sub_code not in SHORTCODE_TO_SUBSHAPE:
                raise ValueError(f"未知子图形短码: {sub_code!r}")
            if color_code not in SHORTCODE_TO_COLOR:
                raise ValueError(f"未知颜色短码: {color_code!r}")
            layer.append((SHORTCODE_TO_SUBSHAPE[sub_code], SHORTCODE_TO_COLOR[color_code]))
        layers.append(tuple(layer))
    if not (1 <= len(layers) <= MAX_LAYERS):
        raise ValueError(f"层数必须在 1..{MAX_LAYERS}: {key!r}")
    return normalize(layers)


def is_valid_shortkey(key: str) -> bool:
    try:
        shape_from_shortkey(key)
        return True
    except ValueError:
        return False


def mix_colors(a: str, b: str) -> str:
    """混色 = 颜色编号按位或（游戏 enumColorMixingResults 的生成公式）。"""
    return INDEX_TO_COLOR[COLOR_INDEX[a] | COLOR_INDEX[b]]


def quadrant_count(shape: Shape) -> int:
    return sum(1 for layer in shape for q in layer if q is not None)


def used_colors(shape: Shape) -> frozenset:
    return frozenset(q[1] for layer in shape for q in layer if q is not None)


def used_subshapes(shape: Shape) -> frozenset:
    return frozenset(q[0] for layer in shape for q in layer if q is not None)


# 可由混色得到的复合颜色 -> (a, b) 配方（多种配方时取一个）
MIX_RECIPES = {
    "yellow": ("red", "green"),
    "purple": ("red", "blue"),
    "cyan": ("green", "blue"),
    "white": ("yellow", "blue"),  # (红|绿)|蓝
}
