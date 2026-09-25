import gzip
import json
import zipfile
from urllib.parse import unquote

from canopy.config import CFG
from corpus.store import item, joined, write

SOURCE = CFG.data.sources["mmqa"]
ROOT = CFG.data.raw / "multimodalqa"
IMAGES = CFG.data.processed / "images/mmqa"


def _jsonl(name):
    with gzip.open(ROOT / name, "rt", encoding="utf-8") as f:
        yield from (json.loads(line) for line in f if line.strip())


def _unzip():
    if IMAGES.is_dir() and any(IMAGES.iterdir()):
        return
    IMAGES.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "mmqa.zip") as z:
        for m in z.infolist():
            if not m.is_dir() and m.filename.startswith("final_dataset_images/"):
                (IMAGES / m.filename.rsplit("/", 1)[-1]).write_bytes(z.read(m))


def _readable(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def items():
    _unzip()
    for r in _jsonl("MMQA_texts.jsonl.gz"):
        title = r.get("title", "")
        yield item(SOURCE, "text", r["id"], title, {"text": r["text"]}, bool(r["text"].strip()),
                   joined(title, r["text"]))
    for r in _jsonl("MMQA_tables.jsonl.gz"):
        t, title = r["table"], r.get("title", "")
        columns = [c.get("column_name", "") for c in t.get("header", [])]
        rows = [[c.get("text", "") for c in row] for row in t.get("table_rows", [])]
        flat = "\n".join([" | ".join(filter(None, (title, t.get("table_name", "")))), " | ".join(columns),
                          *(" | ".join(row) for row in rows)])
        yield item(SOURCE, "table", r["id"], title,
                   {"columns": columns, "rows": rows, "table_name": t.get("table_name")},
                   bool(flat.strip()), joined(title, flat))
    for r in _jsonl("MMQA_images.jsonl.gz"):
        path = IMAGES / r["path"]
        yield item(SOURCE, "image", r["id"], r.get("title", ""), {"path": str(path)}, _readable(path))


def _norm(url):
    return unquote(url).split("#")[0].rstrip("/").lower().replace("_", " ")


def _locators(r, bodies):
    cells, spans, images = [], {}, set()
    for a in r.get("answers", []):
        for row, col in a.get("table_indices") or []:
            if [row, col] not in cells:
                cells.append([row, col])
        for inst in a.get("text_instances") or []:
            doc, text, start = inst.get("doc_id"), inst.get("text") or "", inst.get("start_byte")
            body = bodies.get(doc)
            if not doc or start is None or body is None:
                continue
            s = len(body.encode("utf-8")[:start].decode("utf-8", "ignore"))
            if body[s:s + len(text)] == text:
                spans.setdefault(doc, []).append({"start": s, "end": s + len(text)})
        images |= {i["doc_id"] for i in a.get("image_instances") or [] if i.get("doc_id")}
    found = {"__table__": {"kind": "cell", "positions": cells}} if cells else {}
    found |= {doc: {"kind": "span", "spans": s} for doc, s in spans.items()}
    for doc in images:
        found.setdefault(doc, {"kind": "item"})
    return found


def golds():
    bodies = {r["id"]: r["text"] for r in _jsonl("MMQA_texts.jsonl.gz")}
    urls = {r["id"]: _norm(r["url"]) for name in ("MMQA_texts.jsonl.gz", "MMQA_images.jsonl.gz")
            for r in _jsonl(name) if r.get("url")}
    linking = {}
    for r in _jsonl("MMQA_tables.jsonl.gz"):
        by_url = {}
        for i, row in enumerate(r["table"].get("table_rows", [])):
            for j, cell in enumerate(row):
                for link in cell.get("links", []):
                    if link.get("url"):
                        by_url.setdefault(_norm(link["url"]), []).append([i, j])
        if by_url:
            linking[r["id"]] = by_url
    for r in _jsonl("MMQA_dev.jsonl.gz"):
        located = _locators(r, bodies)
        answers = r.get("answers", [])
        derived = any(a.get("type") in ("yesno", "number") for a in answers)
        peers = [urls[c["doc_id"]] for c in r["supporting_context"] if c["doc_id"] in urls]
        support, seen = [], set()
        for c in r["supporting_context"]:
            part, doc = c["doc_part"], c["doc_id"]
            uid = f"{SOURCE}:{part}:{doc}"
            if uid in seen:
                continue
            seen.add(uid)
            locator = located.get(doc) or (located.get("__table__") if part == "table" else None)
            if part == "table" and not derived:
                cells = list((locator or {}).get("positions", []))
                for url in peers:
                    cells += [p for p in linking.get(doc, {}).get(url, []) if p not in cells]
                locator = {"kind": "cell", "positions": cells} if cells else locator
            support.append({"uid": uid, "locator": locator or {"kind": "item"}})
        if "__table__" in located and not any(s["uid"].startswith(f"{SOURCE}:table:") for s in support):
            continue
        yield {"qid": f"mmqa:{r['qid']}", "question": r["question"], "answers": [a["answer"] for a in answers],
               "reasoning_type": r.get("metadata", {}).get("type", "unknown"), "support": support}


if __name__ == "__main__":
    write(SOURCE, items(), golds())
