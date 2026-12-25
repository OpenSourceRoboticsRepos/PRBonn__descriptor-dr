#!/bin/bash
# Run the README command "python example.py". It needs CUDA, and it downloads the Liberty patches from an
# address that no longer answers (December 2026).
# With HPatches available, a stand-in cache of 128 HPatches patches (NOT Liberty) lets the unmodified script run.
set -uo pipefail
work=${OUT_DIR:-/out}/example
mkdir -p "$work"
cd "$work"
ln -sfn /descriptor-dr/models models
echo "[example] 1. as documented"
rm -rf data
timeout 300 python /descriptor-dr/example.py 2>&1 | tail -3
echo "[example] 2. with a stand-in data/liberty.pt made from HPatches"
mkdir -p data
python /descriptor-dr/docker/demo/standin_liberty.py "${HPATCHES:-/hpatches}/v_wall/ref.png" data/liberty.pt
python /descriptor-dr/example.py
