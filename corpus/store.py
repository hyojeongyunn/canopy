import json

import pyarrow as pa
import pyarrow.parquet as pq

from canopy.config import CFG


def item(source, kind, local, title, content, in_index, embed_text=None):
    return {"uid": f"{source}:{kind}:{local}", "type": kind, "title": title,
            "embed_text": embed_text, "content": content, "in_index": in_index}


def joined(title, body):
    return f"{title}\n{body}" if title else body


def write(source, items, golds, out=CFG.data.processed):
    d = out / source
    d.mkdir(parents=True, exist_ok=True)
    uids, offsets = [], []
    with (d / "items.jsonl").open("wb") as f:
        for it in items:
            uids.append(it["uid"])
            offsets.append(f.tell())
            f.write(json.dumps(it, ensure_ascii=False).encode("utf-8") + b"\n")
    pq.write_table(pa.table({"uid": uids, "offset": offsets}), d / "items.offsets.parquet")
    with (d / "gold.jsonl").open("w", encoding="utf-8") as f:
        for g in golds:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")


def offsets(source, processed=CFG.data.processed):
    t = pq.read_table(processed / source / "items.offsets.parquet")
    return t["uid"].to_pylist(), t["offset"].to_pylist()


class Corpus:
    def __init__(self, processed=CFG.data.processed):
        self.processed, self.at = processed, {}

    def get(self, uid):
        source = uid.split(":", 1)[0]
        if source not in self.at:
            self.at[source] = dict(zip(*offsets(source, self.processed)))
        with (self.processed / source / "items.jsonl").open("rb") as f:
            f.seek(self.at[source][uid])
            return json.loads(f.readline())


def load_gold(dataset, processed=CFG.data.processed):
    with (processed / CFG.data.sources[dataset] / "gold.jsonl").open(encoding="utf-8") as f:
        return {g["qid"]: g for g in map(json.loads, f)}


def load_split(dataset, split, processed=CFG.data.processed):
    return json.loads((processed / "splits" / f"{dataset}.json").read_text(encoding="utf-8"))[split]
