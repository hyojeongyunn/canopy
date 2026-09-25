import base64
import io
import math
import re
import threading
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from canopy.config import CFG
from canopy.hierarchy import clips, frame_count, frames, heading, sentences

PROMPTS = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8"))
MARK = " ...[truncated]"
UNIT = {"text": "sentence", "table": "row", "video": "second"}


def fields(raw, keys):
    raw = raw or ""
    heads = list(re.finditer(r"\b(" + "|".join(map(re.escape, keys)) + r")\b\**\s*:\**[ \t]*",
                             raw, re.IGNORECASE))
    out = {}
    for h, nxt in zip(heads, heads[1:] + [None]):
        stop, end = nxt.start() if nxt else len(raw), raw.find("\n", h.end())
        out.setdefault(h.group(1).upper(), raw[h.end():stop if end == -1 else min(stop, end)].strip(" \t*"))
    return out


def text(t):
    return {"type": "text", "text": t}


def image(path, raw=False):
    edge = CFG.reader.max_edge
    with Image.open(path) as im:
        if raw and im.format == "JPEG" and max(im.size) <= edge:
            data, fmt = Path(path).read_bytes(), "jpeg"
        else:
            im = im.convert("RGB")
            im.thumbnail((edge, edge))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            data, fmt = buf.getvalue(), "png"
        w, h = im.size
    return {"type": "image", "w": w, "h": h,
            "url": f"data:image/{fmt};base64,{base64.b64encode(data).decode()}"}


def omitted(kind, n):
    return f"[{n} {UNIT[kind]}{'' if n == 1 else 's'} omitted]"


def gaps(pieces, keep, kind):
    out, gap = [], 0
    for i, piece in pieces:
        if i in keep:
            out += [omitted(kind, gap)] * bool(gap) + [piece]
            gap = 0
        else:
            gap += 1
    return out + [omitted(kind, gap)] * bool(gap)


def render(record, keep):
    c, kind = record["content"], record["type"]
    if kind == "image":
        return [image(c["path"])]
    if kind == "video":
        got, spans = frames(record), clips(c.get("duration"))
        picked = got if keep is None else [
            f for i in keep for f in got[int(spans[i][0]):math.ceil(spans[i][1])]] or got
        parts = [image(picked[i], raw=True)
                 for i in np.linspace(0, len(picked) - 1, frame_count(len(picked)), dtype=int)]
        if keep is not None:
            left = sum(b - a for i, (a, b) in enumerate(spans) if i not in keep)
            parts.append(text(omitted("video", round(left))))
        return parts
    if kind == "table":
        header = " | ".join(map(str, c.get("columns") or []))
        rows = [" | ".join(map(str, r)) for r in c.get("rows") or []]
        lines = rows if keep is None else gaps(enumerate(rows), set(keep), "table")
        head = [header] if keep is None or header.strip() else []
        return [text("\n".join([heading(record), *head, *lines]).strip())]
    body = c.get("text") or ""
    if keep is not None:
        pieces = [(i, p) for i, (a, b) in enumerate(sentences(c)) if (p := body[a:b].strip())]
        body = " ".join(gaps(pieces, set(keep), "text"))
    title = (record.get("title") or "").strip()
    return [text(f"{title}\n{body.strip()}" if title else body.strip())]


def messages(system, evidence, tail):
    parts = []
    for n, (record, keep) in enumerate(evidence, 1):
        got = render(record, keep)
        if got[0]["type"] == "text":
            parts.append(text(f"[{n}] {got[0]['text']}"))
        else:
            parts += [text(f"[{n}]"), *got]
    return system, parts + [text(tail)]


def qwen_tokens(w, h, f=CFG.reader.qwen_factor, lo=CFG.reader.qwen_min_pixels, hi=CFG.reader.qwen_max_pixels):
    rh, rw = round(h / f) * f, round(w / f) * f
    if rh * rw > hi:
        beta = math.sqrt(h * w / hi)
        rh, rw = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif rh * rw < lo:
        beta = math.sqrt(lo / (h * w))
        rh, rw = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return (rh // f) * (rw // f) + 2


def internvl_tokens(w, h, tile=CFG.reader.internvl_tile, most=CFG.reader.internvl_max_tiles):
    ratios = sorted({(i, j) for i in range(1, most + 1) for j in range(1, most + 1) if i * j <= most},
                    key=lambda r: r[0] * r[1])
    best, gap = (1, 1), float("inf")
    for i, j in ratios:
        d = abs(w / h - i / j)
        if d < gap or (d == gap and w * h > 0.5 * tile ** 2 * i * j):
            best, gap = (i, j), d
    n = best[0] * best[1]
    return (n + (n > 1)) * 256 + 2


class Chat:
    def __init__(self, endpoint, model, context_limit=CFG.reader.context_limit):
        from openai import OpenAI
        from transformers import AutoTokenizer
        self.client, self.model = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=CFG.reader.timeout), model
        self.tok, self.lock = AutoTokenizer.from_pretrained(model), threading.Lock()
        self.budget = context_limit - CFG.reader.max_tokens - CFG.reader.margin
        self.image_tokens = internvl_tokens if "internvl" in model.lower() else qwen_tokens

    def _ids(self, t):
        return self.tok(t, add_special_tokens=False)["input_ids"]

    def _count(self, system, parts):
        return (len(self._ids("\n".join([system] + [p["text"] for p in parts if p["type"] == "text"])))
                + sum(self.image_tokens(p["w"], p["h"]) for p in parts if p["type"] == "image"))

    def _fit(self, system, parts):
        if self._count(system, parts) <= self.budget:
            return parts
        head, tail = parts[:-1], parts[-1]
        room, kept = self.budget - self._count(system, [tail]), []
        if room < 0:
            return None
        for p in head:
            size = self.image_tokens(p["w"], p["h"]) if p["type"] == "image" else len(self._ids(p["text"])) + 1
            if size <= room:
                kept.append(p)
                room -= size
                continue
            if p["type"] == "text" and room > len(self._ids(MARK)):
                kept.append(text(self.tok.decode(self._ids(p["text"])[:room - len(self._ids(MARK))]) + MARK))
            break
        while kept and self._count(system, kept + [tail]) > self.budget:
            kept.pop()
        return kept + [tail]

    def __call__(self, prompt):
        from openai import BadRequestError
        with self.lock:
            parts = self._fit(*prompt)
        if parts is None:
            return ""
        content = [{"type": "text", "text": p["text"]} if p["type"] == "text"
                   else {"type": "image_url", "image_url": {"url": p["url"]}} for p in parts]
        try:
            reply = self.client.chat.completions.create(
                model=self.model, temperature=CFG.reader.temperature, max_tokens=CFG.reader.max_tokens,
                messages=[{"role": "system", "content": prompt[0]}, {"role": "user", "content": content}])
        except BadRequestError:
            return ""
        return reply.choices[0].message.content or ""
