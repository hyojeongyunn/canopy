import math
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field

from canopy.config import CFG

_punkt = None
_frames = {}


def sentences(content):
    global _punkt
    if content.get("sentence_spans") is not None:
        return [tuple(s) for s in content["sentence_spans"]]
    if _punkt is None:
        from nltk.tokenize import PunktTokenizer
        _punkt = PunktTokenizer()
    return list(_punkt.span_tokenize(content.get("text") or ""))


def clips(duration):
    step = CFG.hierarchy.clip_seconds
    n = max(1, int(duration // step)) if duration else 0
    return [(i * step, duration if i == n - 1 else (i + 1) * step) for i in range(n)]


def frame_count(seconds):
    return min(CFG.hierarchy.frames_max, max(1, int(seconds) // CFG.hierarchy.seconds_per_frame))


def frames(record):
    uid = record["uid"]
    if uid not in _frames:
        out = CFG.data.frames / uid.replace(":", "_").replace("/", "_")
        if not out.is_dir():
            tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}")
            tmp.mkdir(parents=True)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", record["content"]["path"],
                            "-vf", "fps=1", str(tmp / "%06d.jpg")], check=True)
            try:
                tmp.rename(out)
            except OSError:
                shutil.rmtree(tmp)
        _frames[uid] = sorted(map(str, out.glob("*.jpg")))
    return _frames[uid]


def size(record):
    c, kind = record["content"], record["type"]
    if kind == "text":
        return len(sentences(c))
    if kind == "table":
        return len(c.get("rows") or [])
    if kind == "video":
        return len(clips(c.get("duration")))
    return 1


@dataclass(eq=False)
class Node:
    lo: int
    hi: int
    children: list = field(default_factory=list)
    score: float = -math.inf

    @property
    def size(self):
        return self.hi - self.lo


def _node(lo, hi, branch):
    node = Node(lo, hi)
    if hi - lo > 1:
        step = math.ceil((hi - lo) / branch)
        node.children = [_node(a, min(hi, a + step), branch) for a in range(lo, hi, step)]
    return node


def build(record, branch=CFG.hierarchy.branch):
    n = size(record)
    if not n:
        return None
    if record["type"] == "image":
        return Node(0, n)
    root = _node(0, n, branch)
    if n == 1:
        root.children = [Node(0, 1)]
    return root


def walk(node):
    yield node
    for kid in node.children:
        yield from walk(kid)


def heading(record):
    c = record["content"]
    return " | ".join(filter(None, (record.get("title"), c.get("table_name"),
                                    c.get("section_title"), c.get("section_text"))))


def payload(record, lo, hi):
    c, kind = record["content"], record["type"]
    if kind == "image":
        return "image", c["path"]
    if kind == "video":
        spans, got = clips(c.get("duration")), frames(record)
        if hi - lo < len(spans):
            got = got[int(spans[lo][0]):math.ceil(spans[hi - 1][1])]
        return ("video", got) if got else None
    if kind == "table":
        header = " | ".join(map(str, c.get("columns") or []))
        rows = [" | ".join(map(str, r or [])) for r in c["rows"][lo:hi]]
        if header.strip():
            body = "\n".join(x for x in (heading(record), header, *rows) if x.strip())
        else:
            body = "\n".join(rows)
    else:
        text, spans = c.get("text") or "", sentences(c)[lo:hi]
        if len(spans) == 1:
            body = text[spans[0][0]:spans[0][1]]
        else:
            body = " ".join(p for a, b in spans if (p := text[a:b].strip()))
    if not body.strip():
        return None
    title = record.get("title")
    return "text", f"{title}\n{body}" if title else body
