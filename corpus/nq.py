import csv
import gzip
import html
import re
from collections import Counter

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from canopy.config import CFG
from canopy.hierarchy import sentences
from corpus.store import item, joined, write

SOURCE = CFG.data.sources["nq"]
PASSAGES = CFG.data.raw / "natural_questions/psgs_w100.tsv.gz"
WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
COLUMNS = ["id", "document.title", "document.tokens.token", "document.tokens.is_html",
           "question.text", "annotations.long_answer", "annotations.short_answers"]


def items():
    reader = pacsv.open_csv(PASSAGES, read_options=pacsv.ReadOptions(block_size=32 << 20),
                            parse_options=pacsv.ParseOptions(delimiter="\t"),
                            convert_options=pacsv.ConvertOptions(column_types={
                                "id": pa.string(), "text": pa.string(), "title": pa.string()}))
    for batch in reader:
        for pid, text, title in zip(*(batch.column(c).to_pylist() for c in ("id", "text", "title"))):
            text, title = text or "", title or ""
            yield item(SOURCE, "text", pid, title, {"text": text}, bool(text.strip()), joined(title, text))


def _spans(value):
    return [(m.group().lower(), m.start(), m.end()) for m in WORD.finditer(value.replace("\xa0", " "))]


def _words(value):
    return [w for w, _, _ in _spans(value)]


def _questions():
    for shard in sorted((CFG.data.raw / "natural_questions/nq-dev-hf-parquet").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=COLUMNS):
            for row in batch.to_pylist():
                ann = row["annotations"]
                short = [i for i, a in enumerate(ann["short_answers"]) if a["text"]]
                chosen = next((i for i in short if ann["long_answer"][i]["start_token"] >= 0), None)
                if chosen is None:
                    continue
                span, tokens = ann["long_answer"][chosen], row["document"]["tokens"]
                window = slice(span["start_token"], span["end_token"])
                answer = ann["short_answers"][chosen]["text"][0]
                aliases = [t for i in short for t in ann["short_answers"][i]["text"]]
                yield {"id": row["id"], "question": row["question"]["text"],
                       "title": html.unescape(row["document"]["title"]).strip(), "answer": answer,
                       "aliases": [a for a in dict.fromkeys(aliases) if a and a != answer],
                       "long_answer": " ".join(t for t, h in zip(tokens["token"][window],
                                                                 tokens["is_html"][window]) if not h)}


def _chunks(titles):
    csv.field_size_limit(1 << 22)
    wanted, out = {t.casefold() for t in titles}, {}
    with gzip.open(PASSAGES, "rt", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) == 3:
                pid, text, title = row
                title = html.unescape(title).strip()
                if title.casefold() in wanted:
                    out.setdefault(title.casefold(), []).append((pid, text, title))
    return out


def _locator(text, answers):
    spans = _spans(text)
    tokens = [w for w, _, _ in spans]
    hits = []
    for answer in answers:
        words = _words(answer)
        if words:
            hits += [(spans[i][1], spans[i + len(words) - 1][2])
                     for i in range(len(tokens) - len(words) + 1) if tokens[i:i + len(words)] == words]
    found = sorted({i for i, (a, b) in enumerate(sentences({"text": text}))
                    for s, e in hits if s < b and e > a})
    return {"kind": "sentence", "indices": found} if found else {"kind": "item"}


def _passage(q, chunks):
    pool = chunks.get(q["title"].casefold()) if q["long_answer"] else None
    if not pool:
        return None
    long_words = Counter(_words(q["long_answer"]))
    answer = " ".join(_words(q["answer"]))
    scored = []
    for pid, text, _ in [c for c in pool if c[2] == q["title"]] or pool:
        words = Counter(_words(text))
        contains = int(bool(answer) and f" {answer} " in f" {' '.join(_words(text))} ")
        scored.append((sum((long_words & words).values()), contains, pid, sum(words.values()), text))
    best = max(scored, key=lambda v: (v[0], v[1], -int(v[2])))
    if not best[1]:
        near = [v for v in scored if v[1] and v[0] >= 0.5 * max(1, best[0])]
        if near:
            best = max(near, key=lambda v: (v[0], -int(v[2])))
    overlap, contains, pid, count, text = best
    if overlap == 0 or (overlap / max(1, min(sum(long_words.values()), count)) < CFG.data.nq_min_coverage
                        and not contains):
        return None
    return pid, _locator(text, [q["answer"], *q["aliases"]])


def golds():
    questions = list(_questions())
    chunks = _chunks({q["title"] for q in questions})
    for q in questions:
        found = _passage(q, chunks)
        if found:
            yield {"qid": f"nq:{q['id']}", "question": q["question"], "answers": [q["answer"]],
                   "reasoning_type": "single-hop",
                   "support": [{"uid": f"{SOURCE}:text:{found[0]}", "locator": found[1]}]}


if __name__ == "__main__":
    write(SOURCE, items(), golds())
