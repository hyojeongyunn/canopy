from canopy.config import CFG
from canopy.hierarchy import build, payload, walk


def refine(node):
    return [x for kid in node.children if kid.score >= node.score for x in refine(kid)] or [node]


def blocks(node, depth):
    if depth == 0 or not node.children:
        return [node]
    return [b for kid in node.children for b in blocks(kid, depth - 1)]


def expand(root, kept, kind):
    if root in kept or root.size <= CFG.hierarchy.threshold.get(kind, 0):
        return [root]
    return [b for b in blocks(root, CFG.hierarchy.depth)
            if any(n.lo < b.hi and b.lo < n.hi for n in kept)]


def compress(record, anchors, encoder, branch=CFG.hierarchy.branch):
    root = build(record, branch)
    if root is None:
        return None
    nodes = list(walk(root))
    loads = [payload(record, n.lo, n.hi) for n in nodes]
    got = iter(encoder.nodes([p for p in loads if p]))
    vecs = [next(got) if p else None for p in loads]
    anchor = max(anchors, key=lambda a: float(vecs[0] @ a))
    for n, v in zip(nodes, vecs):
        if v is not None:
            n.score = float(v @ anchor)
    kept = expand(root, refine(root), record["type"])
    keep = sorted({i for n in kept for i in range(n.lo, n.hi)})
    return None if len(keep) == root.size else keep
