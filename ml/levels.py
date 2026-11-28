"""游戏主线 26 关的目标图形（提取自 generateLevelsForVariant，见 docs/01）。

作为 ML 沙盒中"真实分布"的固定测试集——游戏设计师认为这些图形
值得让玩家建工厂生产，因此它们是最有代表性的 in-distribution 样本。
"""

# (关卡, 图形短代码, 需求量, 解锁奖励)
CAMPAIGN_LEVELS = [
    (1,  "CuCuCuCu", 30, "cutter_and_trash"),
    (2,  "----CuCu", 40, "none"),
    (3,  "RuRuRuRu", 70, "balancer"),
    (4,  "RuRu----", 70, "rotater"),
    (5,  "Cu----Cu", 170, "tunnel"),
    (6,  "Cu------", 270, "painter"),
    (7,  "CrCrCrCr", 300, "rotater_ccw"),
    (8,  "RbRb----", 480, "mixer"),
    (9,  "CpCpCpCp", 600, "merger"),
    (10, "ScScScSc", 800, "stacker"),
    (11, "CgScScCg", 1000, "miner_chainable"),
    (12, "CbCbCbRb:CwCwCwCw", 1000, "blueprints"),
    (13, "CuCuCuCu:CwCwCwCw:Sb--Sr--", 3800, "underground_belt_tier_2"),
    (14, "--Cg----:--Cr----", 8, "belt_reader"),          # throughputOnly
    (15, "SrSrSrSr:CyCyCyCy", 10000, "storage"),
    (16, "SrSrSrSr:CyCyCyCy:SwSwSwSw", 6000, "cutter_quad"),
    (17, "CyCyCyCy:CyCyCyCy:RyRyRyRy:RuRuRuRu", 20000, "painter_double"),
    (18, "Sg----Sg:CgCgCgCg:--CyCy--", 20000, "rotater_180"),
    (19, "CpRpCp--:SwSwSwSw", 25000, "splitter"),
    (20, "RuCw--Cw:----Ru--", 25000, "wires_painter_and_levers"),
    (21, "CrCwCrCw:CwCrCwCr:CrCwCrCw:CwCrCwCr", 25000, "filter"),
    (22, "RrSySrSy:RyCrCwCr:CyCyRyCy", 25000, "constant_signal"),
    (23, "CrCrCrCr:CwCwCwCw:WwWwWwWw:CrCrCrCr", 25000, "display"),
    (24, "Su----Su:RwRwRwRw:Cu----Cu:CwCwCwCw", 25000, "logic_gates"),
    (25, "Rg--Rg--:CwRwCwRw:--Rg--Rg", 25000, "virtual_processing"),
    (26, "CbCuCbCu:Sr------:--CrSrCr:CwCwCwCw", 50000, "freeplay"),
]

FINAL_SHAPE = "RuCw--Cw:----Ru--"      # finalGameShape（第 20 关目标，火箭/Logo）
MS_LOGO = "RgRyRbRr"                   # produceMsLogo 成就
OLD_LEVEL17 = "WrRgWrRg:CwCrCwCr:SgSgSgSg"  # oldLevel17 成就
ROCKET = "CbCuCbCu:Sr------:--CrSrCr:CwCwCwCw"  # produceRocket 成就

# 纯堆叠体系（本沙盒 DSL）不可生产、需要电线层拆层器（unstacker，第 25 关解锁）的图形。
# 推理：其第 0 层是满的，没有任何空列可放"垃圾列"做悬挑支撑（见 ml/README 定理）。
REQUIRES_UNSTACKER = frozenset({ROCKET})

CAMPAIGN_SHAPES = [key for _lvl, key, _req, _rew in CAMPAIGN_LEVELS]
SPECIAL_SHAPES = [FINAL_SHAPE, MS_LOGO, OLD_LEVEL17, ROCKET]
