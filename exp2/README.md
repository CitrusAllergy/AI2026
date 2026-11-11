# 实验二 搜索算法

本实验实现 A*、Minimax 和 Alpha-beta，完成迷宫寻路、加权地形、博弈树求值和宝藏分配四道题，并比较启发函数、搜索深度和访问顺序对搜索开销的影响。

第一题先完成通用的 A* 搜索，第二题复用搜索流程，调整每步费用和启发函数。由于第二题进入终点免费，普通曼哈顿距离可能高估费用，因此使用 `h = m * max(d - 1, 0)`，其中 d 是曼哈顿距离，m 是可通行非终点格的最低费用。第三题比较完整 Minimax 和 Alpha-beta；第四题先用 A* 算好位置之间的路费，再通过博弈搜索决定抢哪个宝藏。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `code/q1_maze.py` | 迷宫寻路，以及共用的 A* 搜索函数 |
| `code/q2_terrain.py` | 加权地形的最小费用搜索 |
| `code/q3_game_tree.py` | 给定博弈树的 Minimax 与 Alpha-beta |
| `code/q4_treasure.py` | 距离矩阵、宝藏分配与不同深度下的决策 |
| `code/run_experiments.py` | 正确性检查和对照实验 |
| `requirements.txt` | Python 版本说明；本实验只使用标准库 |
| `results/` | 路径、距离矩阵和搜索统计 |

## 运行方式

使用 Python 3.10 或以上版本，已在 Python 3.14.7 下验证。实验只使用标准库，`requirements.txt` 中没有需要额外安装的包。在本目录打开终端，运行：

```bash
python -m pip install -r requirements.txt
python code/run_experiments.py
```

程序会检查样例、边界情况、100 张随机地图和 100 棵随机博弈树，并将对照结果保存到 `results/results.json` 和 `results/comparison.csv`，再次运行会更新这两个文件。

各题也可以分别运行，例如 `python code/q1_maze.py`。脚本默认使用题目样例；第二、四题会导入第一题的搜索函数，因此五个脚本统一放在 `code/` 中。结果仍保存到本目录的 `results/`。

## 结果与观察

四题样例均符合预期。第四题在 H=2 时首选 T2，收益差为 -1；H=4 时首选 T3，收益差为 3。完整搜索会考虑后续位置和剩余宝藏，所以首步即时收益较高，不代表整个策略更好。

H=4 时，Minimax、自然顺序 Alpha-beta、收益排序 Alpha-beta 分别访问 65、47、37 个节点，决策保持一致。另设的 30×30 空旷地图中，UCS 和 A* 都展开 900 个节点，说明启发函数的效果还取决于地图和相同 f 值的处理方式。运行时间容易波动，性能比较主要依据节点数。
