# CANOPY: Canonical Projection over Hierarchy

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```

`ffmpeg` and `ffprobe` are required for video items.

## Method in code

For each retrieved item, `projection.compress`:

1. builds the hierarchy with branching factor `B` (`hierarchy.build`);
2. scores every node with `s(q, v) = cos(f_0(q), f_theta(v))`, where `q` is the original question or the follow-up query that retrieved the item, whichever scores the item root higher;
3. refines from the root: every child scoring at least as high as its parent is explored, and a node none of whose children does is retained (`projection.refine`);
4. expands the retained regions for context (`projection.expand`)

`pipeline.run` accumulates the compressed evidence over at most `R` rounds. The critic either stops, in which case the reader answers, or issues a follow-up query. Once a table is retrieved, the aggregate classifier labels the question; for an aggregate question, tables are passed whole. With `--route` (CANOPY-dagger), each query is routed to modality-specific corpora and `k` items are retrieved from each.

All constants and defaults (data paths, `k`, `R`, `B`, the encoder and reader models, token budgets, training hyperparameters) are set in `canopy/config.py`.

## 1. Data

```bash
bash data/download.sh
```

LVBench follows UniversalRAG's release.

```bash
for s in nq hotpotqa mmqa ottqa lvbench; do python -m corpus.$s; done
python -m corpus.splits
```

## 2. Retrieval index

Embedding the ~33M items takes several GPU-days. Run one worker per GPU, then build the index:

```bash
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m corpus.index embed --worker $i --workers 4 & done; wait
python -m corpus.index build
```

Finished parts are skipped, so an interrupted run can be restarted with the same command.

## 3. Node-encoder fine-tuning

```bash
python -m train.fit --out adapter
```

Up to 1,000 training questions per benchmark, `B=2`, 2 passes, batch 16, `lambda=20`, lr `5e-5`, LoRA rank 8, alpha 16, dropout 0.05.

## 4. Inference

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --max-model-len 16384 \
  --mm-processor-kwargs '{"max_pixels": 1638400}' --limit-mm-per-prompt '{"image": 128}'

python run.py --adapter adapter --datasets nq hotpotqa ottqa mmqa --out canopy.jsonl
python run.py --adapter adapter --datasets lvbench --context-limit 65536 --out canopy_lvbench.jsonl
python run.py --adapter adapter --route --out canopy_dagger.jsonl
```

The defaults are `k=10`, `R=3`, and `B=2`. For InternVL3.5-8B, pass `--model OpenGVLab/InternVL3_5-8B` (serve it with `--trust-remote-code`) and use `--context-limit 40960` on LVBench. Each output line holds the answer, the follow-up queries, and the evidence passed to the reader: one `[uid, kept fragment indices]` pair per item, where `null` means the whole item.
