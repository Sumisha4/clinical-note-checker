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
