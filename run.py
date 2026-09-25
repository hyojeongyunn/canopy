import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from canopy.config import CFG
from canopy.encoder import Encoder
from canopy.llm import Chat
from canopy.pipeline import run
from corpus.index import Retriever
from corpus.store import Corpus, load_gold, load_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=list(CFG.data.sources))
    p.add_argument("--split", default="test")
    p.add_argument("--adapter")
    p.add_argument("--endpoint", default=CFG.reader.endpoint)
    p.add_argument("--model", default=CFG.reader.model)
    p.add_argument("--context-limit", type=int, default=CFG.reader.context_limit)
    p.add_argument("--k", type=int, default=CFG.pipeline.k)
    p.add_argument("--rounds", type=int, default=CFG.pipeline.rounds)
    p.add_argument("--branch", type=int, default=CFG.hierarchy.branch)
    p.add_argument("--route", action="store_true")
    p.add_argument("--workers", type=int, default=CFG.pipeline.workers)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    gold = {q: g for d in a.datasets for q, g in load_gold(d).items()}
    qids = [q for d in a.datasets for q in load_split(d, a.split) if q in gold]
    done = {json.loads(line)["qid"] for line in a.out.open()} if a.out.exists() else set()
    corpus, retriever = Corpus(), Retriever()
    encoder, chat = Encoder(a.adapter), Chat(a.endpoint, a.model, a.context_limit)

    def retrieve(vec, k, modality=None):
        return [corpus.get(uid) for uid in retriever.search(vec, k, modality)]

    def one(qid):
        answer, evidence, queries = run(gold[qid]["question"], retrieve, encoder, chat,
                                        a.k, a.k, a.rounds, a.branch, a.route)
        return {"qid": qid, "answer": answer, "queries": queries,
                "evidence": [[r["uid"], keep] for r, keep in evidence]}

    with ThreadPoolExecutor(a.workers) as pool, a.out.open("a", encoding="utf-8") as f:
        for row in pool.map(one, [q for q in qids if q not in done]):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
