# CLAUDE.md

Guidance for working with this repository.

## What it is

Code of "Learning-Based Dimensionality Reduction for Computing Compact and Effective Local Feature
Descriptors" (ICRA 2023): small MLPs that map 128-D descriptors (SIFT, HardNet; MKD and TFeat in the paper) to
64, 32, 24 or 16 dimensions. Python and PyTorch, kornia for the base descriptors. No package, only scripts.

## Files

- `dr_sv_SIFT.py`, `dr_sv_HardNet.py`: supervised training (triplet loss on UBC PhotoTour Liberty). The released
  weights `models/<SIFT|HardNet>_sv_dim<16|24|32|64>.pth` come from these. The encoders differ: SIFT has two hidden
  layers of 512 with ReLU before BatchNorm, HardNet has one of 96 with BatchNorm before ReLU.
- `dr_ss_*.py` (self-supervised, `clustering.py` with faiss), `dr_ae_*.py` (auto-encoder): training, no weights released.
- `dr_pca.py`: PCA baseline fitted on Liberty (scikit-learn).
- `example.py`: SIFT and SIFT-SV-64 on one batch of Liberty patches (CUDA).
- `hpatches_extract_SIFT_64.py`: SIFT-SV-64 csv files for `hpatches-benchmark` (CUDA). Run it from a folder with `models/`.

The scripts have module-level code (downloads, `.cuda()`), so they cannot be imported.

## Docker (replication files)

- `Dockerfile`: Python 3.8, torch 1.12.1+cu113, kornia 0.6.7, pandas 0.25.3 and the pinned official `hpatches-benchmark`.
- `docker/fetch_hpatches.sh <data>`: HPatches patches (4.5 GB) from the authors' Hugging Face page.
- `docker/demo/run_demo.sh [quick|all|pca]`: authors' extraction script, extra extraction, official evaluation, comparison.
- `docker/demo/extract_descriptors.py`: extractor for the variants that have no script (written for the replication).
- `docker/demo/summarize.py`: table against the paper and `[demo] RESULT`.
- `docker/demo/run_example.sh`, `standin_liberty.py`: `example.py`, with stand-in patches because the Liberty server is offline (a copy is in the Internet Archive, see the log).

```bash
docker build -t osrr/prbonn__descriptor-dr:demo .
bash docker/fetch_hpatches.sh <data>
docker run --rm --gpus all -v <data>/hpatches-release:/hpatches:ro -v <out>:/out osrr/prbonn__descriptor-dr:demo
```

The GPU is optional: without one the demo uses our extractor, because the authors' two scripts call `.cuda()`.
Keep kornia below 0.9: 0.9.0 removed `kornia.constants.T` and changed its SIFT, so the numbers move.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/prbonn__descriptor-dr:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/prbonn__descriptor-dr:demo osrr/prbonn__descriptor-dr:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
