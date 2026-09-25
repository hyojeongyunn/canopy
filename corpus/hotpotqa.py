import bz2
import json
import tarfile

import pyarrow.parquet as pq

from canopy.config import CFG
from corpus.store import item, joined, write

SOURCE = CFG.data.sources["hotpotqa"]
ROOT = CFG.data.raw / "hotpotqa"


def items():
    with tarfile.open(ROOT / "enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2", "r|bz2") as tar:
        for member in tar:
            f = tar.extractfile(member) if member.isfile() and member.name.endswith(".bz2") else None
            for line in bz2.decompress(f.read()).decode("utf-8").splitlines() if f else ():
                if line.strip():
                    r = json.loads(line)
                    text, spans, at = "".join(r["text"]), [], 0
                    for s in r["text"]:
                        spans.append([at, at + len(s)])
                        at += len(s)
                    yield item(SOURCE, "text", r["title"], r["title"],
                               {"text": text, "sentence_spans": spans}, bool(text.strip()),
                               joined(r["title"], text))


def golds():
    columns = ["id", "question", "answer", "type", "supporting_facts", "context"]
    for batch in pq.ParquetFile(ROOT / "fullwiki/validation-00000-of-00001.parquet").iter_batches(
            batch_size=512, columns=columns):
        for r in batch.to_pylist():
            facts = list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
            lengths = dict(zip(r["context"]["title"], map(len, r["context"]["sentences"])))
            if any(t in lengths and not 0 <= i < lengths[t] for t, i in facts):
                continue
            by_title = {}
            for t, i in facts:
                by_title.setdefault(t, []).append(i)
            yield {"qid": f"hotpotqa:{r['id']}", "question": r["question"], "answers": [r["answer"]],
                   "reasoning_type": r["type"],
                   "support": [{"uid": f"{SOURCE}:text:{t}",
                                "locator": {"kind": "sentence", "indices": sorted(set(ix))}}
                               for t, ix in by_title.items()]}


if __name__ == "__main__":
    write(SOURCE, items(), golds())
