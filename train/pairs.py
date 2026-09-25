from canopy.config import CFG
from canopy.hierarchy import build


def instances(record, gold, branch=CFG.hierarchy.branch):
    root = build(record, branch)
    if root is None or root.size < 2:
        return []
    has = lambda n: any(i in gold for i in range(n.lo, n.hi))
    full = lambda n: all(i in gold for i in range(n.lo, n.hi))
    out = []

    def visit(node):
        if not node.children or not has(node):
            return
        kids = node.children
        if full(node):
            y = [1] + [0] * len(kids)
        elif all(map(has, kids)):
            y = [0] + [1] * len(kids)
        else:
            y = [1] + [2 if has(k) else 0 for k in kids]
        out.append({"nodes": [(n.lo, n.hi) for n in (node, *kids)], "y": y})
        if not full(node):
            for kid in kids:
                visit(kid)

    visit(root)
    return out
