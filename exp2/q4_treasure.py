# 题四：A* 距离预计算 + 限深 Minimax / Alpha-beta。

from dataclasses import dataclass
from time import perf_counter
from q1_maze import astar, manhattan

GRID = [
    ['A',1,1,'X',2,1,'T1'], [1,'X',6,'X',1,'X',1],
    [1,1,'T2',1,1,1,1], ['X',1,'X',8,'X',1,'X'],
    [1,1,1,1,'T3',1,1], [1,'X',9,'X',1,'X',1],
    ['T4',1,1,'X',1,1,'B']]
POSITIONS = dict(A=(0,0), B=(6,6), T1=(0,6), T2=(2,2), T3=(4,4), T4=(6,0))
VALUES = dict(T1=9, T2=6, T3=7, T4=7)


def distance_matrix():
    distances = {}
    for a, start in POSITIONS.items():
        distances[a] = {}
        for b, end in POSITIONS.items():
            def cost(x):
                return None if x == 'X' else x if isinstance(x, int) else 1
            _, distance, _ = astar(GRID, start, end, cost, lambda p: manhattan(p, end))
            distances[a][b] = distance
    return distances


@dataclass(frozen=True)
class State:
    a: str = 'A'
    b: str = 'B'
    remaining: tuple = tuple(VALUES)
    score_a: int = 0
    score_b: int = 0
    player: str = 'A'


def solve(depth=4, pruning=True, order='natural', distances=None):
    if depth < 1:
        raise ValueError('首步决策深度至少为 1')
    if order not in ('natural', 'reverse', 'gain'):
        raise ValueError('未知访问顺序')
    distances = distance_matrix() if distances is None else distances
    stats = dict(visited=0, leaves=0, cutoffs=0, skipped_children=0)
    begin = perf_counter()
    def visit(state, left, alpha, beta):
        stats['visited'] += 1
        if left == 0 or not state.remaining:
            stats['leaves'] += 1
            return state.score_a - state.score_b, None
        maximizing = state.player == 'A'
        position = state.a if maximizing else state.b
        targets = [t for t in state.remaining if distances[position][t] >= 0]
        if order == 'reverse':
            targets.reverse()
        elif order == 'gain':
            # 双方都优先尝试自身即时净收益大的宝藏，以改善剪枝。
            targets.sort(key=lambda t: VALUES[t]-distances[position][t], reverse=True)
        if not targets:
            raise ValueError('当前玩家无法到达任何剩余宝藏；本题未定义跳过回合规则')
        best, target = (-float('inf') if maximizing else float('inf')), None
        for i, t in enumerate(targets):
            gain = VALUES[t] - distances[position][t]
            rest = tuple(x for x in state.remaining if x != t)
            next_state = (State(t, state.b, rest, state.score_a+gain, state.score_b, 'B')
                          if maximizing else State(state.a, t, rest, state.score_a, state.score_b+gain, 'A'))
            value, _ = visit(next_state, left-1, alpha, beta)
            if target is None or (value > best if maximizing else value < best):
                best, target = value, t
            if maximizing:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if pruning and alpha >= beta and i+1 < len(targets):
                stats['cutoffs'] += 1
                stats['skipped_children'] += len(targets)-i-1
                break
        return best, target
    value, target = visit(State(), depth, -float('inf'), float('inf'))
    stats['seconds'] = perf_counter() - begin
    return dict(best_target=target, best_value=value), stats


if __name__ == '__main__':
    d = distance_matrix()
    print('      ' + ' '.join(f'{x:>4}' for x in POSITIONS))
    for a, row in d.items():
        print(f'{a:>4}: ' + ' '.join(f'{v:>4}' for v in row.values()))
    for h in (2, 4):
        print(f'H={h}:', solve(h, distances=d)[0])
