import argparse
import random
from pathlib import Path

import torch

from canopy.config import CFG
from canopy.encoder import Encoder
from canopy.hierarchy import payload
from train.data import examples as load_examples
from train.pairs import instances


def ranking_loss(s, y, mask, lam):
    d = lam * (s[:, None, :] - s[:, :, None])
    pair = (y[:, :, None] > y[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    d = d.masked_fill(~pair, float("-inf"))
    return torch.logsumexp(torch.cat([d.flatten(1), d.new_zeros(len(d), 1)], 1), 1)


def scores(encoder, batch, examples, q):
    keys = list(dict.fromkeys((r["ex"], *n) for r in batch for n in r["nodes"]))
    e = encoder.encode([payload(examples[j]["record"], lo, hi) for j, lo, hi in keys])
    at = {k: i for i, k in enumerate(keys)}
    width = max(len(r["y"]) for r in batch)
    idx = torch.tensor([[at[(r["ex"], *n)] for n in r["nodes"]] + [at[(r["ex"], *r["nodes"][0])]]
                        * (width - len(r["y"])) for r in batch], device=e.device)
    y = torch.tensor([r["y"] + [0] * (width - len(r["y"])) for r in batch], device=e.device)
    mask = torch.tensor([[i < len(r["y"]) for i in range(width)] for r in batch], device=e.device)
    qs = q[[r["ex"] for r in batch]].to(e.device)
    return (e[idx] * qs[:, None, :]).sum(-1), y, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=CFG.train.limit)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--branch", type=int, default=CFG.hierarchy.branch)
    p.add_argument("--passes", type=int, default=CFG.train.passes)
    p.add_argument("--batch", type=int, default=CFG.train.batch)
    p.add_argument("--lam", type=float, default=CFG.train.lam)
    p.add_argument("--lr", type=float, default=CFG.train.lr)
    p.add_argument("--seed", type=int, default=CFG.train.seed)
    a = p.parse_args()

    examples = load_examples(a.limit)
    rows = [{"ex": j, **r} for j, e in enumerate(examples) for r in instances(e["record"], e["gold"], a.branch)]
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    encoder = Encoder(train=True)
    q = encoder.queries([e["question"] for e in examples])
    opt = torch.optim.AdamW([w for w in encoder.net.parameters() if w.requires_grad], lr=a.lr)
    encoder.net.train()
    for k in range(a.passes):
        order, losses = rng.sample(rows, len(rows)), []
        for i in range(0, len(order), a.batch):
            loss = ranking_loss(*scores(encoder, order[i:i + a.batch], examples, q), a.lam).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"pass {k + 1}  loss {sum(losses) / len(losses):.4f}", flush=True)
    encoder.net.save_pretrained(str(a.out))


if __name__ == "__main__":
    main()
