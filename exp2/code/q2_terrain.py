# 题二：加权地形。起点不收费，进入 E 收费 0。

from q1_maze import astar, manhattan

GRID = [['S', 1, 1, 8, 1], [1, 8, 3, 1, 1], [1, 8, 1, 8, 1],
        [1, 1, 1, 8, 1], [8, 8, 1, 1, 'E']]
START, END = (0, 0), (4, 4)


def solve(start, end, grid, use_heuristic=True, details=False):
    def cost(cell):
        if cell == 'X':
            return None
        return 0 if cell == 'E' else 1 if cell == 'S' else int(cell)

    costs = [cost(x) for row in grid for x in row if x not in ('X', 'E')]
    min_cost = min(costs, default=0)
    free_end = grid[end[0]][end[1]] == 'E'
    def heuristic(p):
        steps = max(0, manhattan(p, end) - int(free_end))
        return min_cost * steps if use_heuristic else 0
    result = astar(grid, start, end, cost, heuristic)
    return result if details else result[1]


if __name__ == '__main__':
    print(solve(START, END, GRID))
