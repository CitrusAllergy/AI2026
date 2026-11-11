# 题三：Minimax 与 Alpha-beta。

from time import perf_counter

class TreeNode:
    def __init__(self, value=None, children=None):
        self.value = value  # 叶子节点的得分
        self.children = children if children is not None else []  # 子节点列表


def sample_tree():
    # 叶子节点
    leaf1 = TreeNode(value=3)
    leaf2 = TreeNode(value=5)
    leaf3 = TreeNode(value=6)
    leaf4 = TreeNode(value=9)
    leaf5 = TreeNode(value=1)
    leaf6 = TreeNode(value=2)
    # 中间层 (MAX)
    max1 = TreeNode(children=[leaf1, leaf2])
    max2 = TreeNode(children=[leaf3, leaf4])
    max3 = TreeNode(children=[leaf5, leaf6])
    # 中间层 (MIN)
    min1 = TreeNode(children=[max1, max2])
    min2 = TreeNode(children=[max2, max3])
    # 根节点 (MAX)
    root = TreeNode(children=[min1, min2])
    return root


def from_dict(data):
    if 'tree_structure' in data:
        data = data['tree_structure']
    return TreeNode(data.get('value'), [from_dict(x) for x in data.get('children', [])])


def search(root, pruning=True, reverse=False):
    stats = dict(visited=0, leaves=0, cutoffs=0, skipped_children=0)
    begin = perf_counter()
    def visit(node, maximizing, alpha, beta):
        stats['visited'] += 1
        if not node.children:
            if node.value is None:
                raise ValueError('叶子节点必须有分值')
            stats['leaves'] += 1
            return node.value
        children = list(reversed(node.children)) if reverse else node.children
        value = -float('inf') if maximizing else float('inf')
        for i, child in enumerate(children):
            score = visit(child, not maximizing, alpha, beta)
            if maximizing:
                value, alpha = max(value, score), max(alpha, score)
            else:
                value, beta = min(value, score), min(beta, score)
            if pruning and alpha >= beta and i + 1 < len(children):
                stats['cutoffs'] += 1
                stats['skipped_children'] += len(children) - i - 1
                break
        return value
    value = visit(root, True, -float('inf'), float('inf'))
    stats['seconds'] = perf_counter() - begin
    return value, stats


def alpha_beta(root):
    return search(root)[0]


def minimax(root):
    return search(root, pruning=False)[0]


if __name__ == '__main__':
    print(alpha_beta(sample_tree()))
