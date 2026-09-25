from canopy.config import CFG
from canopy.hierarchy import clips, sentences
from corpus.store import Corpus, load_gold, load_split


def locate(record, loc):
    c, kind = record["content"], (loc or {}).get("kind")
    if kind == "sentence":
        return {i for i in loc["indices"] if 0 <= i < len(sentences(c))}
    if kind == "span":
        return {i for i, (a, b) in enumerate(sentences(c)) for s in loc["spans"] if s["start"] < b and a < s["end"]}
    if kind == "cell":
        return {int(r) for r, _ in loc["positions"] if int(r) < len(c.get("rows") or [])}
    if kind == "time" and (spans := clips(c.get("duration"))):
        a, b = map(float, loc["span"])
        b = max(b, a + 1e-9)
        return {i for i, (x, y) in enumerate(spans) if x < b and y > a} or {len(spans) - 1 if a >= spans[-1][1] else 0}
    return set()


def examples(limit=CFG.train.limit):
    corpus, out = Corpus(), []
    for dataset in CFG.data.sources:
        gold = load_gold(dataset)
        for qid in [q for q in load_split(dataset, "train") if q in gold][:limit]:
            support = gold[qid]["support"]
            for uid in dict.fromkeys(s["uid"] for s in support):
                try:
                    record = corpus.get(uid)
                except KeyError:
                    continue
                found = set().union(*(locate(record, s["locator"]) for s in support if s["uid"] == uid))
                if found:
                    out.append({"question": gold[qid]["question"], "record": record, "gold": found})
    return out
