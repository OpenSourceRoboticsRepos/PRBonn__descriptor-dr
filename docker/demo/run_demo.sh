#!/bin/bash
# HPatches evaluation of the released weights. Usage: run_demo.sh [quick|all|pca]
#   quick  SIFT (128-D) and SIFT-SV-64
#   all    also the other seven released weights and HardNet
#   pca    all, plus RootSIFT and PCA (shown, not judged). The PCA is fitted on HPatches training sequences, a stand-in for the
#          paper's PCA, which is fitted on Liberty
# Finished descriptors and results in $OUT_DIR are kept and reused. JOBS=2 evaluates two descriptors at a time.
# EXTRACT_ONLY=1 stops after the extraction, the only part that can use the GPU.
set -euo pipefail
mode=${1:-quick}
repo=/descriptor-dr
bench=/opt/hpatches-benchmark
root=${HPATCHES:-/hpatches}
out=${OUT_DIR:-/out}
[ -d "$root/v_wall" ] || { echo "[demo] HPatches not found in $root, see docker/fetch_hpatches.sh"; exit 2; }
mkdir -p "$out/work" "$out/descriptors" "$out/results"

names=(SIFT)
# The authors' extraction script needs CUDA. It reads models/ and writes SIFT_sv_dim64/ in the current directory.
if [ -d "$out/descriptors/SIFT_sv_dim64" ]; then
  echo "[demo] SIFT_sv_dim64: descriptors of an earlier run are reused"
elif ! python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
  echo "[demo] no GPU: SIFT_sv_dim64 with docker/demo/extract_descriptors.py, not with the authors' script"
  names+=(SIFT_sv_dim64)
else
  cd "$out/work"
  ln -sfn "$repo/models" models
  echo "[demo] authors' hpatches_extract_SIFT_64.py"
  python "$repo/hpatches_extract_SIFT_64.py" "$root" > "$out/work/extract_SIFT_64.log"
  grep "Model loaded" "$out/work/extract_SIFT_64.log"
  mv SIFT_sv_dim64 "$out/descriptors/"
fi

if [ "$mode" != quick ]; then names+=(SIFT_sv_dim{16,24,32} HardNet HardNet_sv_dim{16,24,32,64}); fi
if [ "$mode" = pca ]; then names+=(RootSIFT SIFT_pca{16,24,32,64} HardNet_pca{16,24,32,64}); fi
missing=()
for n in "${names[@]}"; do [ -d "$out/descriptors/$n" ] || missing+=("$n"); done
if [ ${#missing[@]} -gt 0 ]; then
  rm -rf "$out/work/new"
  python "$repo/docker/demo/extract_descriptors.py" "$root" "$out/work/new" "${missing[@]}" \
    --models "$repo/models"
  mv "$out/work/new"/* "$out/descriptors/"
fi
[ -z "${EXTRACT_ONLY:-}" ] || exit 0

# Official evaluation. hpatches_results.py always reads ./results. The GPU is not needed here.
cd "$out"
evaluate() {
  [ ! -s "results/$1.txt" ] || return 0
  CUDA_VISIBLE_DEVICES="" python "$bench/python/hpatches_eval.py" --descr-name="$1" \
    --descr-dir="$out/descriptors" --results-dir=results --delimiter="," \
    --task=matching --task=verification --task=retrieval > "results/$1.log" 2>&1 \
    || { tail -5 "results/$1.log"; return 1; }
  python "$bench/python/hpatches_results.py" --descr-name="$1" --results-dir=results/ \
    --task=matching --task=verification --task=retrieval > "results/$1.txt"
  echo "[demo] evaluated $1"
}
export -f evaluate
export bench out
printf '%s\n' SIFT_sv_dim64 "${names[@]}" | sort -u | xargs -P "${JOBS:-1}" -I{} bash -c 'evaluate {}'
cat results/SIFT_sv_dim64.txt
# The paper gives the average mAP over the difficulties, but not the kind of negatives or the pool size. These two
# readings reproduce its original SIFT and HardNet values (summarize.py ... --candidates prints all of them).
# The result files refer to the benchmark's own modules.
PYTHONPATH="$bench/python" python "$repo/docker/demo/summarize.py" results "verif imbalanced inter" "retr 5000"
