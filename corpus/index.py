import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from canopy.config import CFG
from canopy.hierarchy import frames
from corpus.store import offsets


def _payload(r):
    if r["type"] == "image":
        return "image", r["content"]["path"]
    if r["type"] == "video":
        return "video", frames(r)
    return "text", r["embed_text"]


def embed(worker=0, workers=1):
    from canopy.encoder import Encoder
    encoder, part = None, -1
    for source in CFG.data.sources.values():
        out = CFG.data.processed / "embeddings" / source
        out.mkdir(parents=True, exist_ok=True)
        starts = offsets(source)[1]
        with (CFG.data.processed / source / "items.jsonl").open("rb") as f:
            for n, a in enumerate(range(0, len(starts), CFG.encoder.index_part)):
                part += 1
                if part % workers != worker or (out / f"{n:05d}.parquet").exists():
                    continue
                f.seek(starts[a])
                rows = [json.loads(f.readline()) for _ in range(min(CFG.encoder.index_part, len(starts) - a))]
                rows = [r for r in rows if r["in_index"]]
                encoder = encoder or Encoder()
                vecs = (encoder.nodes([_payload(r) for r in rows], frozen=True, chunk=CFG.encoder.index_batch).numpy()
                        if rows else np.zeros((0, CFG.encoder.dim)))
                np.save(out / f"{n:05d}.npy", vecs.astype(np.float16))
                pq.write_table(pa.table({"uid": [r["uid"] for r in rows], "type": [r["type"] for r in rows]}),
                               out / f"{n:05d}.parquet")


def build():
    import faiss
    index = faiss.IndexScalarQuantizer(CFG.encoder.dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    tables = []
    for source in CFG.data.sources.values():
        for part in sorted((CFG.data.processed / "embeddings" / source).glob("*.parquet")):
            index.add(np.load(part.with_suffix(".npy")).astype(np.float32))
            tables.append(pq.read_table(part))
    (CFG.data.processed / "index").mkdir(exist_ok=True)
    faiss.write_index(index, str(CFG.data.processed / "index/index.faiss"))
    pq.write_table(pa.concat_tables(tables), CFG.data.processed / "index/uids.parquet")


class Retriever:
    def __init__(self, processed=CFG.data.processed):
        import faiss
        self.faiss = faiss
        self.index = faiss.read_index(str(processed / "index/index.faiss"))
        t = pq.read_table(processed / "index/uids.parquet")
        self.uids = t["uid"]
        types = t["type"].to_numpy(zero_copy_only=False)
        bounds = [0, *(np.flatnonzero(types[1:] != types[:-1]) + 1).tolist(), len(types)]
        self.ranges = {}
        for a, b in zip(bounds, bounds[1:]):
            self.ranges.setdefault(types[a], []).append((a, b))

    def search(self, vec, k, modality=None):
        sel, held = None, []
        for a, b in self.ranges[modality] if modality else ():
            held.append(self.faiss.IDSelectorRange(a, b))
            sel = held[-1] if sel is None else self.faiss.IDSelectorOr(sel, held[-1])
            held.append(sel)
        params = self.faiss.SearchParameters(sel=sel) if sel else None
        _, ids = self.index.search(np.asarray(vec, np.float32)[None], k, params=params)
        return [self.uids[int(i)].as_py() for i in ids[0] if i != -1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["embed", "build"])
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    embed(a.worker, a.workers) if a.stage == "embed" else build()
