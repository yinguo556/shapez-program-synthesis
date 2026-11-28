"""生产树（程序）表示、波兰式字符串编解码、求值。

DSL（前缀表达式）:
    (mine rect|circle|star|windmill)
    (cut_left X)  (cut_right X)  (cut_quad X tr|br|bl|tl)
    (rot_cw X)  (rot_ccw X)  (rot_180 X)
    (stack A B)                     -- A 在下，B 在上
    (paint X 颜色|(mix a b))        -- 整图形上色
    (paint_quad X tr|br|bl|tl 颜色) -- 单象限上色
    (mix 颜色a 颜色b)               -- 求值为颜色（只能出现在颜色的位置）

例：两层红圆 = (stack (paint (mine circle) red) (paint (mine circle) cyan))
    即短代码 RrRrRrRr:CcCcCcCc？不——stack(红圆底, 青圆顶) = "RrRrRrRr:CcCcCcCc"
"""

from dataclasses import dataclass, field
from typing import Tuple, Union

from . import ops
from .shapes import Shape, NAME_TO_QUADRANT, mix_colors

# 求值结果：图形程序 -> Shape；颜色程序 -> str
Value = Union[Shape, str]


@dataclass
class Node:
    op: str
    args: Tuple["NodeArg", ...] = ()
    # 缓存求值结果（不参与相等/哈希，树结构相等即视为同一程序）
    cached: object = field(default=None, compare=False)

    def evaluate(self) -> Value:
        if self.cached is not None:
            return self.cached
        result = evaluate(self)
        self.cached = result
        return result

    @property
    def shape(self) -> Shape:
        result = self.evaluate()
        if not isinstance(result, tuple):
            raise TypeError(f"节点 {self.op} 不是图形程序")
        return result

    def to_program(self) -> str:
        parts = [self.op]
        for arg in self.args:
            parts.append(arg.to_program() if isinstance(arg, Node) else str(arg))
        return "(" + " ".join(parts) + ")"

    def size(self) -> int:
        return 1 + sum(a.size() if isinstance(a, Node) else 0 for a in self.args)

    def depth(self) -> int:
        child_depths = [a.depth() for a in self.args if isinstance(a, Node)]
        return 1 + (max(child_depths) if child_depths else 0)


NodeArg = Union["Node", str]


def evaluate(node: Node) -> Value:
    op = node.op
    args = node.args
    if op == "mine":
        return ops.mine(args[0])
    if op == "cut_left":
        return ops.cut_left(_shape(args[0]))
    if op == "cut_right":
        return ops.cut_right(_shape(args[0]))
    if op == "cut_quad":
        return ops.cut_quad(_shape(args[0]), _quad(args[1]))
    if op == "rot_cw":
        return ops.rot_cw(_shape(args[0]))
    if op == "rot_ccw":
        return ops.rot_ccw(_shape(args[0]))
    if op == "rot_180":
        return ops.rot_180(_shape(args[0]))
    if op == "stack":
        return ops.stack(_shape(args[0]), _shape(args[1]))
    if op == "paint":
        return ops.paint(_shape(args[0]), _color(args[1]))
    if op == "paint_quad":
        return ops.paint_quad(_shape(args[0]), _quad(args[1]), _color(args[2]))
    if op == "mix":
        return mix_colors(_color(args[0]), _color(args[1]))
    raise ValueError(f"未知操作: {op}")


def _shape(arg) -> Shape:
    if isinstance(arg, Node):
        result = arg.evaluate()
        if not isinstance(result, tuple):
            raise TypeError("此处需要图形")
        return result
    raise TypeError("此处需要图形节点")


def _color(arg) -> str:
    if isinstance(arg, Node):
        result = arg.evaluate()
        if not isinstance(result, str):
            raise TypeError("此处需要颜色")
        return result
    if isinstance(arg, str):
        return arg
    raise TypeError("此处需要颜色")


def _quad(arg) -> int:
    if isinstance(arg, str):
        if arg in NAME_TO_QUADRANT:
            return NAME_TO_QUADRANT[arg]
        if arg.isdigit():
            return int(arg)
    raise ValueError(f"未知象限: {arg!r}")


SHAPE_OPS = (
    "mine", "cut_left", "cut_right", "cut_quad",
    "rot_cw", "rot_ccw", "rot_180",
    "stack", "paint", "paint_quad",
)

# 每个操作的参数签名（固定元数 => 波兰式可以无括号传输）
ARG_KINDS = {
    "mine": ("subshape",),
    "cut_left": ("shape",),
    "cut_right": ("shape",),
    "cut_quad": ("shape", "quadrant"),
    "rot_cw": ("shape",),
    "rot_ccw": ("shape",),
    "rot_180": ("shape",),
    "stack": ("shape", "shape"),
    "paint": ("shape", "color"),
    "paint_quad": ("shape", "quadrant", "color"),
}

# 按固定元数压平成 token 序列（无括号）
def node_to_tokens(node: Node):
    out = [node.op]
    for arg in node.args:
        if isinstance(arg, Node):
            out.extend(node_to_tokens(arg))
        else:
            out.append(str(arg))
    return out


def parse_tokens(tokens) -> Node:
    """node_to_tokens 的逆操作：按固定元数还原生产树。失败抛 ValueError。"""
    from .shapes import COLOR_TO_SHORTCODE, SUBSHAPE_TO_SHORTCODE
    pos = 0
    tokens = list(tokens)

    def parse_shape() -> Node:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("token 序列意外结束")
        op = tokens[pos]
        pos += 1
        if op not in ARG_KINDS:
            raise ValueError(f"此处需要图形操作，得到: {op!r}")
        args = []
        for kind in ARG_KINDS[op]:
            args.append(parse_shape() if kind == "shape" else parse_atom(kind))
        return Node(op, tuple(args))

    def parse_atom(kind: str):
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("token 序列意外结束")
        tok = tokens[pos]
        pos += 1
        if kind == "color" and tok == "mix":
            return Node("mix", (parse_atom("color"), parse_atom("color")))
        ok = (
            (kind == "subshape" and tok in SUBSHAPE_TO_SHORTCODE)
            or (kind == "quadrant" and (tok in NAME_TO_QUADRANT or tok.isdigit()))
            or (kind == "color" and tok in COLOR_TO_SHORTCODE)
        )
        if not ok:
            raise ValueError(f"非法的 {kind}: {tok!r}")
        return tok

    node = parse_shape()
    if pos != len(tokens):
        raise ValueError(f"多余 token: {tokens[pos:]!r}")
    return node


# ------------------------------------------------------------ 解析

def parse(program: str) -> Node:
    tokens = program.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def parse_one() -> Node:
        nonlocal pos
        if pos >= len(tokens) or tokens[pos] != "(":
            raise ValueError(f"期望 '(' 于位置 {pos}")
        pos += 1
        if pos >= len(tokens):
            raise ValueError("表达式未完结")
        op = tokens[pos]
        pos += 1
        args = []
        while pos < len(tokens) and tokens[pos] != ")":
            if tokens[pos] == "(":
                args.append(parse_one())
            else:
                args.append(tokens[pos])
                pos += 1
        if pos >= len(tokens):
            raise ValueError(f"缺少 ')': {op}")
        pos += 1
        return Node(op, tuple(args))

    node = parse_one()
    if pos != len(tokens):
        raise ValueError("表达式后面有多余内容")
    return node
