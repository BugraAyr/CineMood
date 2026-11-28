#!/usr/bin/env bash
# Assembles everything the Space needs into deploy/huggingface/space/ (upload that folder's contents).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=../..
rm -rf space && mkdir -p space
cp Dockerfile README.md space/
cp -r $ROOT/backend $ROOT/frontend $ROOT/run.py $ROOT/requirements.txt space/
find space -name __pycache__ -prune -exec rm -rf {} +
python3 $ROOT/tools/make_slim_data.py $ROOT/src space/data
echo "-> upload the contents of deploy/huggingface/space/ to your Space"
