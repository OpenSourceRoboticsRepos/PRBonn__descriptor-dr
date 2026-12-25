#!/bin/bash
# Download, check and unpack the HPatches patches (4.5 GB) from the page of the HPatches authors on Hugging Face.
# An interrupted download continues when the script is started again.
set -euo pipefail
data=${1:?usage: fetch_hpatches.sh <data dir>}
url=https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-release.zip
sha=6761501afee5e81171ec4065347cc639347fd116cec0c36aa87e3c57a325bb6a
zip="$data/hpatches-release.zip"
size=4464752688
mkdir -p "$data"
if [ "$(stat -c %s "$zip" 2>/dev/null || echo 0)" -ne "$size" ]; then
  curl -fL -C - --retry 10 --connect-timeout 30 --speed-limit 1000 --speed-time 60 -o "$zip" "$url"
fi
echo "$sha  $zip" | sha256sum -c -
unzip -q -n "$zip" -d "$data"
echo "[fetch] sequences: $(find "$data/hpatches-release" -mindepth 1 -maxdepth 1 -type d | wc -l) (expected 116)"
