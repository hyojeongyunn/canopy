import re

from canopy.llm import PROMPTS, messages

ALLOWED = ("text", "table", "image", "video")
EDGES = re.compile(r"^[^a-z]+|[^a-z]+$")


def prompt(question):
    return messages("", [], PROMPTS["router"]["prompt"].format(query=question))


def parse(raw):
    found = [EDGES.sub("", p.strip()) for p in (raw or "").strip().lower().split("+")]
    if any(f not in ALLOWED for f in found) or len(set(found)) != len(found):
        return ()
    return tuple(m for m in ALLOWED if m in found)
