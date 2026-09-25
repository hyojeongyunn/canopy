import re

from canopy.llm import PROMPTS, fields, messages

C = PROMPTS["critic"]
REFUSAL = re.compile(r"\bnone\b|\bnothing\b|\bno\s+items?\b", re.IGNORECASE)


def prompt(evidence, question, issued):
    tail = f"Question: {question}\n\n{C['tail']}\n" + "\n".join(f"- {q}" for q in issued)
    return messages(C["system"], evidence, tail)


def _clean(s):
    s = (s or "").strip().strip(".")
    return "" if not s or REFUSAL.match(s) else s


def parse(raw):
    f = fields(raw, tuple(C["keys"]))
    if "MISSING" in f and "QUERY" in f and not _clean(f["MISSING"]):
        return True, ""
    return f.get("SUFFICIENT", "").strip().upper().startswith("Y"), _clean(f.get("QUERY"))


def answer_prompt(evidence, question):
    return messages(PROMPTS["answer"]["system"], evidence, f"Question: {question}")


def answer(raw):
    return fields(raw, ("ANSWER",)).get("ANSWER", (raw or "").strip())
