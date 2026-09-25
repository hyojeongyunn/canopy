from canopy.llm import PROMPTS, messages
from canopy.router import EDGES


def prompt(question):
    return messages("", [], PROMPTS["aggregate_classifier"]["prompt"].format(query=question))


def parse(raw):
    label = EDGES.sub("", (raw or "").strip().lower())
    return label if label in ("aggregate", "lookup") else ""
