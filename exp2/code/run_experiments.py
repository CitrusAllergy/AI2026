"""统一验证与对照实验：在 exp2 目录运行 python code/run_experiments.py。"""
import csv
import heapq
import json
import random
from pathlib import Path
import q1_maze as q1
import q2_terrain as q2
import q3_game_tree as q3
import q4_treasure as q4


def reference(grid, start, end, cost):
    """独立 Dijkstra 参照，不调用被测的 A* 引擎。"""
    distances, queue = {start: 0}, [(0, start)]
    while queue:
        g, (r, c) = heapq.heappop(queue)
        if g != distances[r, c]:
            continue
        if (r, c) == end:
            return g
        for nr, nc in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]):
                w = cost(grid[nr][nc])
                if w is not None and g+w < distances.get((nr,nc), float('inf')):
                    distances[nr,nc] = g+w
                    heapq.heappush(queue, (g+w, (nr,nc)))
    return -1


def verify():
    assert q1.solve(q1.START, q1.END, q1.GRID, details=True)[1] == 7
    assert q1.solve((0,0), (0,2), [list('SXE')]) == []
    assert q1.solve((0,0), (0,0), [['S']]) == [(0,0)]
    assert q2.solve(q2.START, q2.END, q2.GRID) == 7
    assert q2.solve((0,0), (0,1), [['S','E']]) == 0
    assert q2.solve((0,0), (0,2), [['S','X','E']]) == -1
    assert q3.alpha_beta(q3.sample_tree()) == q3.minimax(q3.sample_tree()) == 5
    rng = random.Random(20261111)
    # 随机地图既检查最优费用，也检查返回的路径是否合法。
    for _ in range(100):
        grid = [[rng.choice([1,1,1,3,8,'X']) for _ in range(6)] for _ in range(6)]
        grid[0][0], grid[5][5] = 'S', 'E'
        cost = lambda x: None if x == 'X' else 0 if x == 'E' else 1 if x == 'S' else x
        expected = reference(grid, (0,0), (5,5), cost)
        for use_h in (False, True):
            path, actual, _ = q2.solve((0,0), (5,5), grid, use_h, True)
            assert actual == expected
            if path:
                assert path[0] == (0,0) and path[-1] == (5,5)
                assert all(q1.manhattan(a,b) == 1 for a,b in zip(path,path[1:]))
                assert all(grid[r][c] != 'X' for r,c in path)
                assert sum(cost(grid[r][c]) for r,c in path[1:]) == actual
        maze = [['X' if x == 'X' else '.' for x in row] for row in grid]
        expected = reference(maze, (0,0), (5,5), lambda x: None if x == 'X' else 1)
        assert q1.solve((0,0),(5,5),maze,details=True)[1] == expected
    def random_tree(depth):
        if depth == 0:
            return q3.TreeNode(rng.randint(-20,20))
        return q3.TreeNode(children=[random_tree(depth-1) for _ in range(rng.randint(1,4))])
    for _ in range(100):
        root = random_tree(4)
        expected = q3.minimax(root)
        for reverse in (False, True):
            assert q3.search(root, reverse=reverse)[0] == expected
    return '通过：样例、边界场景、100 张随机地图、100 棵随机博弈树'


def main():
    check = verify()
    d = q4.distance_matrix()
    for a, start in q4.POSITIONS.items():
        for b, end in q4.POSITIONS.items():
            assert d[a][b] == reference(q4.GRID, start, end,
                lambda x: None if x == 'X' else x if isinstance(x,int) else 1)
    rows, paths = [], {}
    # 拓展场景：空旷大地图。仍可能因同 f 节点很多而没有节点数优势。
    large = [['.']*30 for _ in range(30)]
    for name, module, grid, start, end in [
        ('q1',q1,q1.GRID,q1.START,q1.END),
        ('q2',q2,q2.GRID,q2.START,q2.END),
        ('q1_open30',q1,large,(0,0),(29,29))]:
        for use_h in (False,True):
            path, cost, stats = module.solve(start,end,grid,use_h,True)
            rows.append(dict(task=name,algorithm='A*' if use_h else 'UCS',
                             order='',depth='',result=cost,**stats))
            paths[f'{name}_{use_h}'] = dict(path=path,cost=cost)
    for pruning in (False,True):
        for reverse in (False,True):
            value, stats = q3.search(q3.sample_tree(),pruning,reverse)
            rows.append(dict(task='q3',algorithm='Alpha-beta' if pruning else 'Minimax',
                             order='reverse' if reverse else 'natural',depth='',result=value,**stats))
    for h, expected in [(2,dict(best_target='T2',best_value=-1)),
                        (4,dict(best_target='T3',best_value=3))]:
        for order in ('natural','reverse','gain'):
            for pruning in (False,True):
                result, stats = q4.solve(h,pruning,order,d)
                assert result == expected, (h,order,result)
                rows.append(dict(task='q4',algorithm='Alpha-beta' if pruning else 'Minimax',
                                 order=order,depth=h,result=result,**stats))
    out = Path(__file__).resolve().parent.parent / 'results'
    out.mkdir(exist_ok=True)
    (out/'results.json').write_text(json.dumps(dict(validation=check,distance_matrix=d,
        paths=paths,experiments=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    fields = ['task','algorithm','order','depth','result','expanded','generated',
              'visited','leaves','cutoffs','skipped_children','seconds']
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(check)
    for row in rows:
        print(row)
    print('已保存至',out)


if __name__ == '__main__':
    main()
