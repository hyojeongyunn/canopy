from canopy import aggregate_classifier, critic, router
from canopy.config import CFG
from canopy.projection import compress


def run(question, retrieve, encoder, chat, k_init=CFG.pipeline.k, k_round=CFG.pipeline.k,
        rounds=CFG.pipeline.rounds, branch=CFG.hierarchy.branch, routing=False):
    q = encoder.queries([question])[0]
    items, anchors, keep, issued, label = {}, {}, {}, [question], None

    def search(query, vec, k):
        for modality in (router.parse(chat(router.prompt(query))) if routing else ()) or (None,):
            for record in retrieve(vec, k, modality):
                if record["uid"] not in items:
                    items[record["uid"]], anchors[record["uid"]] = record, vec

    search(question, q, k_init)
    for rnd in range(rounds):
        if label is None and any(r["type"] == "table" for r in items.values()):
            label = aggregate_classifier.parse(chat(aggregate_classifier.prompt(question)))
        for uid, record in items.items():
            if uid not in keep:
                keep[uid] = compress(record, [q, anchors[uid]], encoder, branch)
        evidence = [(r, None if label == "aggregate" and r["type"] == "table" else keep[u])
                    for u, r in items.items()]
        if rnd + 1 < rounds:
            enough, query = critic.parse(chat(critic.prompt(evidence, question, issued)))
            if not enough and query:
                issued += [query] * (query not in issued)
                search(query, encoder.queries([query])[0], k_round)
                continue
        return critic.answer(chat(critic.answer_prompt(evidence, question))), evidence, issued[1:]
