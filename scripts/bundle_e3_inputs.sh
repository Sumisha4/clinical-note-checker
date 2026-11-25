#!/bin/bash
# Pack what the E3 note writer needs, and nothing else, for a GPU host without repository access
# (a private Kaggle dataset). The transcripts carry no labels: no statements file is included.
#     bash scripts/bundle_e3_inputs.sh      -> runs/e3_inputs.zip
set -e
cd "$(dirname "$0")/.."
mkdir -p runs && rm -f runs/e3_inputs.zip
zip -q runs/e3_inputs.zip notecheck/*.py data/eval/e1_transcripts.jsonl data/eval/e2_transcripts.jsonl
unzip -l runs/e3_inputs.zip
