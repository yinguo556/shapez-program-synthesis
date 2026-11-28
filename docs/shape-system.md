# 01 · 图形材料系统

> 本文内容全部提取自游戏本体 `bundle.js`（模块 `ShapeDefinition`、`colors`、`level_definitions`）。
> 图形 = 这个游戏里的唯一“原材料”，采矿机从地图上的图形矿脉挖出来的就是它。

## 1. 图形编码（Shape Code）

一个图形是**层的堆栈**，最多 4 层。每层是一个 2×2 象限平面，每个象限存放
`(子图形, 颜色)` 对；空象限记为 `--`。

```
层与层之间：  ":"
象限与象限：  连续书写，每个象限固定 2 个字符
象限顺序：    右上 → 右下 → 左下 → 左上（从右上角开始顺时针）
层序：        第 0 层在最底部，最后一层在顶部
```

举例拆解 `CbCbCbRb:CwCwCwCw`（第 12 关目标）：

```
顶层 (layer 1)：Cw Cw Cw Cw   → 四个象限都是 青色圆形
底层 (layer 0)：Cb Cb Cb Rb   → 右下/左下/左上为蓝色圆形，右上为蓝色矩形
```

游戏中的经典图形：

| 代码 | 说明 |
| --- | --- |
| `CuCuCuCu` | 第 1 关目标：四个无色圆形 |
| `RuRuRuRu` | 四个红色圆形 |
| `----CuCu` | 半块（右半边两个无色圆形，切割机产物形态） |
| `WrRgWrRg:CwCrCwCr:SgSgSgSg` | 旧版第 17 关图形（成就 `oldLevel17`） |
| `RuCw--Cw:----Ru--` | **终局图形 `finalGameShape`**（火箭/Logo，也是第 20 关目标） |

## 2. 子图形（enumSubShape，共 4 种）

| id | 短代码 | 名称 | 获取方式 |
| --- | --- | --- | --- |
| `rect` | `R` | 矩形（正方形） | 地图原生矿脉 |
| `circle` | `C` | 圆形 | 地图原生矿脉 |
| `star` | `S` | 星形 | 地图原生矿脉 |
| `windmill` | `W` | 风车形 | 地图原生矿脉 |

> MOD 可以增加新的子图形（见《02-MOD开发接口》`registerSubShapeType`），
> 游戏为此预留了地图生成权重表 `MODS_ADDITIONAL_SHAPE_MAP_WEIGHTS` 和绘制器表
> `MODS_ADDITIONAL_SUB_SHAPE_DRAWERS`。

## 3. 颜色（enumColors，共 8 种）

| id | 短代码 | Hex | 说明 |
| --- | --- | --- | --- |
| `uncolored` | `u` | `#aaaaaa` | 无色（灰色），矿物原生状态 |
| `red` | `r` | `#ff666a` | |
| `green` | `g` | `#78ff66` | |
| `blue` | `b` | `#66a7ff` | |
| `yellow` | `y` | `#fcf52a` | |
| `purple` | `p` | `#dd66ff` | |
| `cyan` | `c` | `#00fcff` | |
| `white` | `w` | `#ffffff` | |

颜色的内部编号（混色运算用，顺序固定）：

```
uncolored=0  red=1  green=2  yellow=3  blue=4  purple=5  cyan=6  white=7
```

### 混色规则（mixer 建筑）

游戏源码里混色表只有一行：`mix(a, b) = a | b`（**按位或**）。即：

- 红 + 绿 = 黄，红 + 蓝 = 紫，绿 + 蓝 = 青
- 任意颜色 + 无色 = 原颜色
- 三原色两两混合后再互相混合最终得到白
- 相同颜色混合 = 原颜色

## 4. 主线 26 关目标图形全清单

> 提取自 `generateLevelsForVariant()`。`required` 为需要送入中枢的数量，`reward` 为本关解锁的建筑/功能。
> 第 14 关 `throughputOnly: true`，只考传送带读取器测出的速率，不计数。

| 关 | 图形代码 | 数量 | 解锁奖励 |
| --- | --- | --- | --- |
| 1 | `CuCuCuCu` | 30 | 切割机 + 垃圾桶 |
| 2 | `----CuCu` | 40 | （无） |
| 3 | `RuRuRuRu` | 70 | 平衡器 |
| 4 | `RuRu----` | 70 | 旋转器 |
| 5 | `Cu----Cu` | 170 | 隧道（地下传送带） |
| 6 | `Cu------` | 270 | 上色机 |
| 7 | `CrCrCrCr` | 300 | 逆时针旋转器 |
| 8 | `RbRb----` | 480 | 混色器 |
| 9 | `CpCpCpCp` | 600 | 合并器 |
| 10 | `ScScScSc` | 800 | 堆叠器 |
| 11 | `CgScScCg` | 1,000 | 链式采矿机 |
| 12 | `CbCbCbRb:CwCwCwCw` | 1,000 | 蓝图 |
| 13 | `CuCuCuCu:CwCwCwCw:Sb--Sr--` | 3,800 | 二级地下传送带 |
| 14 | `--Cg----:--Cr----` | 8（速率） | 传送带读取器 |
| 15 | `SrSrSrSr:CyCyCyCy` | 10,000 | 仓库 |
| 16 | `SrSrSrSr:CyCyCyCy:SwSwSwSw` | 6,000 | 四向切割机 |
| 17 | `CyCyCyCy:CyCyCyCy:RyRyRyRy:RuRuRuRu` | 20,000 | 双向上色机 |
| 18 | `Sg----Sg:CgCgCgCg:--CyCy--` | 20,000 | 180° 旋转器 |
| 19 | `CpRpCp--:SwSwSwSw` | 25,000 | 分离器 |
| 20 | `RuCw--Cw:----Ru--` ★终局图形 | 25,000 | 电线层 + 电闸上色机（开启电路玩法） |
| 21 | `CrCwCrCw:CwCrCwCr:CrCwCrCw:CwCrCwCr` | 25,000 | 过滤器 |
| 22 | `RrSySrSy:RyCrCwCr:CyCyRyCy` | 25,000 | 常量信号器 |
| 23 | `CrCrCrCr:CwCwCwCw:WwWwWwWw:CrCrCrCr` | 25,000 | 显示器 |
| 24 | `Su----Su:RwRwRwRw:Cu----Cu:CwCwCwCw` | 25,000 | 逻辑门 |
| 25 | `Rg--Rg--:CwRwCwRw:--Rg--Rg` | 25,000 | 虚拟处理器 |
| 26 | `CbCuCbCu:Sr------:--CrSrCr:CwCwCwCw` | 50,000 | 自由模式 |

★ `finalGameShape = "RuCw--Cw:----Ru--"`：同时是游戏 Logo / 火箭图形，成就
`produceLogo`、`produceRocket`、`produceMsLogo`、`oldLevel17` 也围绕这些特殊图形：
`produceLogo` = `RuCw--Cw:----Ru--`、`produceMsLogo` = `RgRyRbRr`、
`oldLevel17` = `WrRgWrRg:CwCrCwCr:SgSgSgSg`、`produceRocket` = `CbCuCbCu:Sr------:--CrSrCr:CwCwCwCw`。

> MOD 可以用信号 `MOD_SIGNALS.modifyLevelDefinitions` 替换/增删这份关卡表（见接口文档）。

## 5. 图形在程序中的表示

- 运行时类：`ShapeDefinition`（构造自短代码或象限数组，带 `getHash()` 缓存）。
- 物品类：`ShapeItem`（物品类型 id = `"shape"`），传送带上流动、进入中枢计分的就是它。
- 游戏还有第二种物品：`ColorItem`（id = `"color"`），即上色机使用的**颜料流体**，
  在电线层用管道输送。
- 地图上的“矿脉”按子图形分区生成（这也是为什么不同区域只能挖到固定形状的图形）。
