import json
import re

from canopy.hierarchy import sentences
from canopy.config import CFG
from corpus.store import item, joined, write

SOURCE = CFG.data.sources["ottqa"]
ROOT = CFG.data.raw / "ott_qa"


def _flat(t):
    heading = " | ".join(filter(None, (t.get("title", ""), t.get("section_title", ""), t.get("section_text", ""))))
    return "\n".join([heading, " | ".join(map(str, t.get("header", []))),
                      *(" | ".join(map(str, row)) for row in t.get("data", []))])


def items():
    tables = json.loads((ROOT / "all_plain_tables.json").read_text(encoding="utf-8"))
    for key, t in tables.items():
        flat, title = _flat(t), t.get("title", "")
        yield item(SOURCE, "table", key, title,
                   {"columns": list(t.get("header", [])), "rows": [list(r) for r in t.get("data", [])],
                    "section_title": t.get("section_title"), "section_text": t.get("section_text")},
                   bool(flat.strip()), joined(title, flat))
    del tables
    passages = json.loads((ROOT / "all_passages.json").read_text(encoding="utf-8"))
    for key, text in passages.items():
        title = key.removeprefix("/wiki/").replace("_", " ")
        yield item(SOURCE, "text", key, title, {"text": text}, bool(text.strip()), joined(title, text))


def _locator(text, answer):
    hits = [m.span() for m in re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text, re.IGNORECASE)]
    found = sorted({i for i, (a, b) in enumerate(sentences({"text": text})) for s, e in hits if s < b and e > a})
    return {"kind": "sentence", "indices": found} if found else {"kind": "item"}


def golds():
    passages = json.loads((ROOT / "all_passages.json").read_text(encoding="utf-8"))
    for r in json.loads((ROOT / "dev.traced.json").read_text(encoding="utf-8")):
        answer, answer_cells, bridge_cells, links = r["answer-text"], [], [], []
        for node in r.get("answer-node") or []:
            if len(node) < 4:
                continue
            position, link, kind = node[1], node[2], node[3]
            bucket = answer_cells if kind == "table" else bridge_cells
            if isinstance(position, (list, tuple)) and len(position) == 2 and list(position) not in bucket:
                bucket.append(list(position))
            if kind == "passage" and link and link not in links:
                links.append(link)
        cells = answer_cells + [c for c in bridge_cells if c not in answer_cells]
        yield {"qid": f"ottqa:{r['question_id']}", "question": r["question"], "answers": [answer],
               "reasoning_type": "multi-hop",
               "support": [{"uid": f"{SOURCE}:table:{r['table_id']}",
                            "locator": {"kind": "cell", "positions": cells} if cells else {"kind": "item"}}]
               + [{"uid": f"{SOURCE}:text:{link}", "locator": _locator(passages.get(link) or "", answer)}
                  for link in links]}


if __name__ == "__main__":
    write(SOURCE, items(), golds())
