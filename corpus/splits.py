import json
import random

from canopy.config import CFG
from corpus.store import load_gold


def _stratify(groups, n):
    total = sum(map(len, groups.values()))
    quota = {k: len(v) * n / total for k, v in groups.items()}
    take = {k: min(int(q), len(groups[k])) for k, q in quota.items()}
    order = sorted(groups, key=lambda k: (-(quota[k] - take[k]), k))
    i = 0
    while sum(take.values()) < n:
        key = order[i % len(order)]
        take[key] += take[key] < len(groups[key])
        i += 1
    picked = [q for k in sorted(groups) for q in groups[k][:take[k]]]
    for k in groups:
        groups[k] = groups[k][take[k]:]
    return picked


def main():
    (CFG.data.processed / "splits").mkdir(parents=True, exist_ok=True)
    for dataset in CFG.data.sources:
        strata = {q: g["reasoning_type"] for q, g in load_gold(dataset).items()}
        groups, rng = {}, random.Random(CFG.data.split_seed)
        for qid in sorted(strata):
            groups.setdefault(strata[qid], []).append(qid)
        for members in groups.values():
            rng.shuffle(members)
        test = _stratify(groups, CFG.data.test_size[dataset])
        train = [q for members in groups.values() for q in members]
        (CFG.data.processed / "splits" / f"{dataset}.json").write_text(
            json.dumps({"train": sorted(train), "test": sorted(test)}), encoding="utf-8")


if __name__ == "__main__":
    main()
