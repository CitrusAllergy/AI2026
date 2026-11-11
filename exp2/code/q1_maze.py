# 题一：A* 迷宫寻路。也提供题二、题四共用的网格搜索引擎。

import heapq
import itertools
from time import perf_counter


def astar(grid, start, end, enter_cost, heuristic):

    begin = perf_counter()
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError('地图必须是矩形')
    for r, c in (start, end):
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError('坐标超出地图')
    stats = dict(expanded=0, generated=0, seconds=0.0)

    def finish(path, cost):
        stats['seconds'] = perf_counter() - begin
        return path, cost, stats

    if enter_cost(grid[start[0]][start[1]]) is None or enter_cost(grid[end[0]][end[1]]) is None:
        return finish([], -1)
    counter = itertools.count()  # f 相同时按入队顺序，保证实验可复现
    queue = [(heuristic(start), next(counter), 0, start)]
    distance, parent = {start: 0}, {}
    stats['generated'] = 1
    while queue:
        _, _, g, current = heapq.heappop(queue)
        if g != distance[current]:
            continue
        stats['expanded'] += 1  # 包含最终弹出的目标，不包含过期队列项
        if current == end:
            path = [current]
            while current in parent:
                current = parent[current]
                path.append(current)
            return finish(path[::-1], g)
        r, c = current
        for nr, nc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            cost = enter_cost(grid[nr][nc])
            if cost is None:
                continue
            if cost < 0:
                raise ValueError('A* 不支持负移动代价')
            node, new_g = (nr, nc), g + cost
            if new_g < distance.get(node, float('inf')):
                distance[node], parent[node] = new_g, current
                heapq.heappush(queue, (new_g + heuristic(node), next(counter), new_g, node))
                stats['generated'] += 1
    return finish([], -1)


def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


GRID = [list(row) for row in ('S..X.', '.X...', '.X.X.', '...XE', 'XX...')]
START, END = (0, 0), (3, 4)


def solve(start, end, grid, use_heuristic=True, details=False):
    result = astar(grid, start, end, lambda x: None if x == 'X' else 1,
                   lambda p: manhattan(p, end) if use_heuristic else 0)
    return result if details else result[0]


if __name__ == '__main__':
    print(solve(START, END, GRID))
