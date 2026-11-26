#!/bin/sh
# Fetch the three public sources at the exact commits the frozen answer keys were built from.
# PriMock57 audio is stored with Git LFS and is skipped (only pointers are checked out).
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw
fetch() { # name url commit
  if [ ! -d "data/raw/$1/.git" ]; then
    git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
      clone -q "$2" "data/raw/$1"
  fi
  git -C "data/raw/$1" -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
    checkout -q "$3"
  echo "$1 @ $3"
}
fetch aci-bench https://github.com/wyim/aci-bench.git b909b2bb9cf1d19de08df15cddde7bd0179665e4
fetch acibench-hallucination-annotations https://github.com/amazon-science/acibench-hallucination-annotations.git 3ca53be95b338a49f3b2db53493cf20b911c3c80
fetch primock57 https://github.com/babylonhealth/primock57.git cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5

# Training sources for the counterfactual generator (notecheck/train_sources.py), at fixed revisions.
fetch_file() { # dir url
  mkdir -p "data/raw/$1"
  [ -f "data/raw/$1/$(basename "$2")" ] || curl -sfL -o "data/raw/$1/$(basename "$2")" "$2"
}
MTS=https://raw.githubusercontent.com/abachaa/MTS-Dialog/3ff0801933608d6f570468c13125125fb5cabdea/Main-Dataset
for f in TrainingSet ValidationSet TestSet-1-MEDIQA-Chat-2023 TestSet-2-MEDIQA-Sum-2023; do
  fetch_file mts-dialog "$MTS/MTS-Dialog-$f.csv"
done
echo "mts-dialog @ 3ff0801"
fetch_file medsynth https://huggingface.co/datasets/Ahmad0067/MedSynth/resolve/ea5ae2c59217fdda5bf8754102bc260260d0d825/MedSynth_huggingface_final.csv
echo "medsynth @ ea5ae2c"
