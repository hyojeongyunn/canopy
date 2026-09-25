import functools
import json
import subprocess
from pathlib import Path

from canopy.config import CFG
from corpus.store import item, write

SOURCE = CFG.data.sources["lvbench"]
ROOT = CFG.data.raw / "lvbench"
SEP = ".mp4_"


@functools.lru_cache(maxsize=None)
def _duration(path):
    got = subprocess.run(["ffprobe", "-v", "error", "-of", "json", "-show_entries", "format=duration",
                          str(path)], capture_output=True, text=True)
    try:
        d = float(json.loads(got.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None
    return d if got.returncode == 0 and d > 0 else None


def _segments():
    out = {}
    for path in (ROOT / "videos").glob(f"*{SEP}*.mp4"):
        video, index = path.name[:-4].split(SEP)
        out.setdefault(video, []).append((int(index), path))
    return {v: [p for _, p in sorted(s)] for v, s in out.items()}


def _local(path):
    return "_".join(path.name[:-4].split(SEP))


def items():
    found = _segments()
    for video in sorted(found):
        for path in found[video]:
            d = _duration(path)
            yield item(SOURCE, "video", _local(path), "", {"path": str(path), "duration": d}, d is not None)


def _choices(question):
    return {line[1]: line[3:].strip() for line in map(str.strip, question.splitlines())
            if len(line) > 3 and line[0] == "(" and line[2] == ")"}


def golds():
    timelines = {}
    for video, paths in _segments().items():
        clock, timelines[video] = 0.0, []
        for path in paths:
            d = _duration(path)
            if d is not None:
                timelines[video].append((path, clock, clock + d))
                clock += d
    for r in json.loads((ROOT / "lvbench.json").read_text(encoding="utf-8")):
        timeline = timelines.get(Path(r["gt_videos"][0]).stem, ())
        start, end = map(float, r["time_reference"])
        support = [{"uid": f"{SOURCE}:video:{_local(p)}",
                    "locator": {"kind": "time", "span": [max(0.0, start - a), min(b, end) - a]}}
                   for p, a, b in timeline if a < end and b > start]
        if not support:
            support = [{"uid": f"{SOURCE}:video:{_local(p)}",
                        "locator": {"kind": "time", "span": [start - a, max(start, end) - a]}}
                       for p, a, b in timeline if a <= start < b or (a == start and start == end)][:1]
        if support:
            letter = r["answer"].strip()
            yield {"qid": f"lvbench:{r['index'].split('_', 1)[-1]}", "question": r["question"],
                   "answers": [letter, *filter(None, [_choices(r["question"]).get(letter)])],
                   "reasoning_type": r.get("gt_retrieval", "clip"), "support": support}


if __name__ == "__main__":
    write(SOURCE, items(), golds())
