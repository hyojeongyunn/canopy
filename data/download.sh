#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p natural_questions/nq-dev-hf-parquet hotpotqa multimodalqa ott_qa lvbench

wget -nc -P natural_questions https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz
for i in 0000 0001 0002 0003 0004; do
  wget -nc -O natural_questions/nq-dev-hf-parquet/nq-dev-validation-$i.parquet \
    "https://huggingface.co/datasets/google-research-datasets/natural_questions/resolve/refs%2Fconvert%2Fparquet/dev/validation/$i.parquet"
done

huggingface-cli download --repo-type dataset hotpotqa/hotpot_qa --include "fullwiki/*" --local-dir hotpotqa
wget -nc -P hotpotqa https://nlp.stanford.edu/projects/hotpotqa/enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2

git clone --depth 1 https://github.com/allenai/multimodalqa.git multimodalqa/repo
mv multimodalqa/repo/dataset/*.jsonl.gz multimodalqa/ && rm -rf multimodalqa/repo
wget -nc -O multimodalqa/mmqa.zip https://multimodalqa-images.s3-us-west-2.amazonaws.com/final_dataset_images/final_dataset_images.zip

git clone --depth 1 https://github.com/wenhuchen/OTT-QA.git ott_qa/repo
mv ott_qa/repo/released_data/*.json ott_qa/ && rm -rf ott_qa/repo
wget -nc -P ott_qa https://opendomainhybridqa.s3-us-west-2.amazonaws.com/all_plain_tables.json
wget -nc -P ott_qa https://opendomainhybridqa.s3-us-west-2.amazonaws.com/all_passages.json
