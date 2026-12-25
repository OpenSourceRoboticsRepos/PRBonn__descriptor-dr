---
venue: ICRA
year: 2023
repo: PRBonn__descriptor-dr
url: https://github.com/PRBonn/descriptor-dr
commit: 0c186c9
paper: Learning-Based Dimensionality Reduction for Computing Compact and Effective Local Feature Descriptors
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/fetch_hpatches.sh, docker/demo/ (run_demo.sh, extract_descriptors.py, summarize.py, run_example.sh, standin_liberty.py)
base_image: python:3.8-slim-bookworm
gpu_required: "no (the authors' two scripts call .cuda(), but the added extractor and the evaluation run on the CPU)"
data: downloaded HPatches patches, 4.5 GB zip, public, Hugging Face page of the HPatches authors
demo: the eight released weights (SIFT-SV and HardNet-SV at 16, 24, 32, 64 dimensions) and the original 128-D descriptors scored with the official hpatches-benchmark (matching, verification, retrieval, split a)
run_command: "docker build -t osrr/prbonn__descriptor-dr:demo . && bash docker/fetch_hpatches.sh <data> && docker run --rm --gpus all --user $(id -u):$(id -g) -v <data>/hpatches-release:/hpatches:ro -v <out>:/out osrr/prbonn__descriptor-dr:demo bash docker/demo/run_demo.sh all"
result: success
result_detail: "HPatches mAP matching/verification/retrieval: SIFT-SV-64 30.54/79.47/44.82 (paper 30.54/79.47/44.81) against 24.79/69.70/37.50 for 128-D SIFT (paper 24.78/69.69/37.49); all 30 values of the 8 released weights and the 2 originals within 0.01 of the paper; localization, US and SS variants, MKD and TFeat not testable (no weights)"
fixes: "pandas 0.25.3 (as_matrix in hpatches-benchmark); torch 1.12.1+cu113 and kornia 0.6.7 of the period; packages missing in the README (opencv, scikit-learn, pandas, dill, joblib); HPatches fetched and unpacked by an own script (download.sh of the benchmark cannot unpack its zip); own extractor for the seven weights without a script; Liberty patches are offline, so example.py ran only on stand-in patches"
image_size: 4.9 GB
build_minutes: 38
work_minutes: 253
date: "2026-12-25"
---

## Summary

The repository trains small MLPs that reduce 128-D descriptors to 64, 32, 24 or 16 dimensions. It ships eight trained networks: the supervised variant ("Ours-SV") for SIFT and HardNet. No network was trained here. The released weights were evaluated on the HPatches patches with the official benchmark, as the README describes.

All 30 numbers (ten descriptors, three tasks) agree with the paper's Fig. 6 and with the HardNet figure in the repository to 0.01 points. The central claim holds on this data: the learned 64-D SIFT is better than the original 128-D SIFT in the three tasks (matching mAP 30.54 against 24.79). For HardNet the 64-D version is slightly worse than the original, also as published.

This covers the supervised variant on HPatches only. The visual localization tables, the unsupervised and self-supervised variants, and MKD and TFeat have no released weights.

## Repository

- `dr_sv_*.py`, `dr_ss_*.py`, `dr_ae_*.py`: training (not run). `dr_pca.py`: PCA baseline on Liberty. `example.py`: one batch of Liberty patches. `hpatches_extract_SIFT_64.py`: descriptors for the benchmark, SIFT-SV-64 only.
- `models/`: `SIFT_sv_dim{16,24,32,64}.pth`, `HardNet_sv_dim{16,24,32,64}.pth`. No others in the tree or history.
- Two encoder architectures: SIFT 128-512-512-d with ReLU before BatchNorm, HardNet 128-96-d with BatchNorm before ReLU. All weights load with `strict=True`.
- SIFT is kornia's `SIFTDescriptor(32, 8, 4, False)`, plain SIFT and not RootSIFT, in training, example and evaluation alike. Patches are resized from 65 to 32 pixels (64 to 32 in training).

## Steps

1. Read the paper (arXiv 2209.13586) and took the numbers printed in the bars of `pics/SIFT-Hpatches.png` (Fig. 6) and `pics/HardNet-Hpatches.PNG`.
2. Pass criterion, written before the build: (A) SIFT-SV-64 from the authors' script within 1.0 point in the three tasks; (B) SIFT-SV-64 better than 128-D SIFT in the three tasks; (C) the other nine descriptors within 1.5 points.
3. The paper says that its numbers are the average mAP over the difficulties, but not how the rest of the verification and retrieval tables of the benchmark is reduced to one number (kind of negatives, balanced or imbalanced, pool size). The criterion fixed beforehand that this would be decided on the original descriptors only. On original SIFT, one reading fits (69.70 and 37.50 against 69.69 and 37.49): imbalanced AP with inter-sequence negatives, and retrieval with a pool of 5000, both averaged over easy, hard and tough. The next closest candidates are 3.5 and 3.1 points away. The same reading then gave HardNet and the eight reduced descriptors without change. The SIFT-SV-64 output of the same run had already been seen when the choice was written down.
4. Data. `download.sh` of the third-party `hpatches-benchmark` (changed in March 2025) now points to Hugging Face, but it calls `unzip FILE -C ./data`, which fails (`caution: filename not matched:  -C`, exit 11), and then deletes the download. `docker/fetch_hpatches.sh` fetches the same file, checks its SHA-256 and unpacks it.
5. Environment: `DataFrame.as_matrix` in the benchmark needs pandas below 1.0. With pandas 0.25.3 on Python 3.8 the authors' script and the benchmark run unmodified.
6. `hpatches_extract_SIFT_64.py` ran unmodified on all 116 sequences. For the other weights there is no script, so `docker/demo/extract_descriptors.py` repeats its steps with the encoders of the training scripts, on the 40 test sequences of split a. Check: for SIFT-SV-64 it gives the authors' script's values in all 640 files (largest difference 0.00001, the rounding of the csv files), although it ran on the CPU and theirs on the GPU.
7. The first complete run stopped in our summary script (`No module named 'utils'` when reading the benchmark's pickles); fixed with `PYTHONPATH`. The evaluation results were kept.
8. PCA baseline. `dr_pca.py` needs the UBC PhotoTour Liberty patches. The addresses used by torchvision are dead: `icvl.ee.ic.ac.uk` does not answer, and `matthewalunbrown.com` is now an unrelated site that returns 404. The Internet Archive has a copy of `liberty.zip` (capture of 2021-04-15, 1,362,418,376 bytes), found later; see "Test of this branch". As a stand-in, PCA was fitted on the reference patches of the 76 training sequences of split a. This is not the paper's baseline and is not judged.
9. `example.py`: as documented it stops at the Liberty download (`URLError: Name or service not known`). With a stand-in cache of 128 HPatches patches in place of Liberty, the unmodified script loads the weights and prints the expected shapes, `[128, 128]` and `[128, 64]`. This shows that the script works, nothing about quality.

## Result

mAP in %, split a, ours (paper). "Matching" is the mean printed by the benchmark.

| Descriptor | Matching | Verification | Retrieval |
| --- | --- | --- | --- |
| SIFT, 128-D | 24.79 (24.78) | 69.70 (69.69) | 37.50 (37.49) |
| SIFT-SV-16 | 18.16 (18.15) | 78.61 (78.60) | 32.81 (32.80) |
| SIFT-SV-24 | 23.82 (23.81) | 78.97 (78.96) | 38.34 (38.33) |
| SIFT-SV-32 | 27.12 (27.11) | 79.13 (79.12) | 41.65 (41.64) |
| **SIFT-SV-64** | **30.54 (30.54)** | **79.47 (79.47)** | **44.82 (44.81)** |
| HardNet, 128-D | 50.66 (50.65) | 90.01 (90.00) | 65.55 (65.54) |
| HardNet-SV-16 | 22.42 (22.42) | 83.15 (83.15) | 41.66 (41.65) |
| HardNet-SV-24 | 32.89 (32.88) | 86.43 (86.43) | 51.19 (51.18) |
| HardNet-SV-32 | 38.62 (38.62) | 87.75 (87.74) | 56.11 (56.10) |
| HardNet-SV-64 | 47.70 (47.70) | 89.95 (89.94) | 63.59 (63.58) |

```
[demo] A SIFT-SV-64 within 1.0 point of the paper: True
[demo] B SIFT-SV-64 (64-D) better than SIFT (128-D) in the three tasks: True
[demo] C the 9 other judged descriptors within 1.5 points: True, largest difference 0.01
[demo] scope: all ten descriptors
[demo] RESULT: PASS
```

Not judged, for context. The PCA is fitted on HPatches training sequences; the paper's values in brackets are for a PCA fitted on Liberty.

| Descriptor | Matching | Verification | Retrieval |
| --- | --- | --- | --- |
| SIFT-PCA-16 | 15.73 (12.11) | 69.44 (69.23) | 29.27 (25.63) |
| SIFT-PCA-24 | 20.42 (16.93) | 70.84 (72.50) | 33.76 (31.65) |
| SIFT-PCA-32 | 22.29 (19.50) | 70.79 (73.79) | 35.33 (34.71) |
| SIFT-PCA-64 | 24.77 (22.80) | 70.66 (74.44) | 37.64 (37.87) |
| HardNet-PCA-64 | 49.39 (47.48) | 91.00 (89.99) | 66.25 (63.46) |
| RootSIFT, 128-D | 28.62 | 63.73 | 39.76 |

- SIFT-SV is better than this PCA at every size and in every task, in line with the paper.
- HardNet-SV-64 is worse than this PCA in the three tasks. The paper reports the two as about equal. This PCA saw HPatches images (other sequences), the MLP did not, so the comparison favours the PCA.
- RootSIFT, a free change to SIFT that the paper does not report, already closes about two thirds of the gap in matching, but it loses in verification. SIFT-SV-64 is still better in the three tasks.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/PRBonn__descriptor-dr.git
cd PRBonn__descriptor-dr
docker build -t osrr/prbonn__descriptor-dr:demo .
bash docker/fetch_hpatches.sh <data>          # 4.5 GB download, about 9 GB on disk with the unpacked files
mkdir -p <out>
docker run --rm --gpus all --memory=6g --user $(id -u):$(id -g) \
  -v <data>/hpatches-release:/hpatches:ro -v <out>:/out \
  osrr/prbonn__descriptor-dr:demo             # SIFT and SIFT-SV-64
```

Append `bash docker/demo/run_demo.sh all` for the ten descriptors, or `pca` in place of `all` for the second table as well. `-e JOBS=2` evaluates two at a time, and finished descriptors in `<out>` are reused. The default run took 28 minutes with two CPU cores. `<out>` grows to about 11 GB with `pca`. `docker/demo/run_example.sh` runs `example.py`.

## Limitations / notes

- Not tested, because no weights are released: the unsupervised (US) and self-supervised (SS) variants, MKD and TFeat, and visual localization on Aachen and InLoc (Tables I to IV). The localization pipeline is not in the repository either.
- Not tested: the ablation of Fig. 7 (needs training) and the runtime claim (under 0.002 ms per patch).
- The paper's PCA numbers were not reproduced with the stand-in of step 8. With a part of the real Liberty patches they were, see "Test of this branch".
- The extractor for seven of the eight weights is not the authors' code. The agreement to 0.01 points supports it.
- The matching mAP of five descriptors was computed again from the descriptor files with separate code: 24.82, 30.57, 50.67, 47.72 and 18.19 for SIFT, SIFT-SV-64, HardNet, HardNet-SV-64 and SIFT-SV-16, all within 0.03 of the table.
- The evaluation is deterministic. The numbers come from one evaluation per descriptor; only the SIFT-SV-64 extraction was repeated.
- `work_minutes` is elapsed time. It includes about 45 minutes of downloads and about 80 minutes of waiting.
- The evaluation was run on the CPU. The benchmark uses a GPU for distances if it sees one.

## Test of this branch

Done on 2026-12-25 on another computer, from a fresh clone of this branch, with 2 CPU cores and no GPU. The scripts of this branch differ from the tested setup above in small points: without a GPU the demo now extracts SIFT-SV-64 with `docker/demo/extract_descriptors.py`, the `pca` mode also has HardNet-PCA-16, 24 and 32, and the download script has time limits.

- `run_demo.sh pca` took 123 minutes with `JOBS=2` and ended with `RESULT: PASS`. The table of the ten judged descriptors is the same as above in all 30 values.
- The numbers were read again from the result files with separate code. The largest difference from the paper is 0.0098. If our values are cut after two decimals instead of rounded, 29 of 30 are identical to the paper (the other one is 86.4294 against 86.43).
- `hpatches_extract_SIFT_64.py`, with only the device changed to the CPU, gives exactly the files of `extract_descriptors.py` (640 files, 40 test sequences). The GPU was not used in this test.
- `example.py`, with only the device changed, runs on the first 512 real Liberty patches (from the archive copy, see below) and prints `[128, 128]` and `[128, 64]`.
- HardNet with the stand-in PCA (matching / verification / retrieval): 27.99 / 86.13 / 48.70 (16), 37.09 / 88.46 / 57.43 (24), 41.92 / 89.50 / 61.19 (32), 49.36 / 90.99 / 66.22 (64). This PCA is better than HardNet-SV at every size, but it was fitted on HPatches images.

**PCA on real Liberty patches.** The copy of `liberty.zip` in the Internet Archive (https://web.archive.org/web/20210415173543id_/http://icvl.ee.ic.ac.uk/vbalnt/liberty.zip) was very slow, so we used the first 139,776 of the 450,092 patches (31 %). The checksums of these files inside the zip are right, but the MD5 of the complete file was not checked. The PCA was fitted with the steps of `dr_pca.py` on the CPU. The repository does not say if the PCA output was scaled to unit length before the evaluation, so both were tried (three descriptors for the second one):

| Descriptor | Paper | PCA output as it is | PCA output with unit length |
| --- | --- | --- | --- |
| SIFT-PCA-16 | 12.11 / 69.23 / 25.63 | 13.81 / 65.78 / 25.93 | 12.02 / 68.97 / 25.36 |
| SIFT-PCA-24 | 16.93 / 72.50 / 31.65 | 18.84 / 68.39 / 31.39 | - |
| SIFT-PCA-32 | 19.50 / 73.79 / 34.71 | 21.25 / 69.67 / 34.20 | - |
| SIFT-PCA-64 | 22.80 / 74.44 / 37.87 | 24.13 / 70.24 / 37.08 | 22.66 / 74.27 / 37.74 |
| HardNet-PCA-16 | 21.84 / 82.41 / 39.48 | 21.91 / 79.82 / 39.30 | - |
| HardNet-PCA-64 | 47.48 / 89.99 / 63.46 | 47.88 / 89.64 / 64.25 | 47.50 / 89.85 / 63.36 |

With unit length, all nine values are within 0.3 points of the paper. SIFT-SV is better than both versions of the PCA, and HardNet-SV-64 is about equal to them, as in the paper.

**Today's packages** (Python 3.12, CPU):

- `pip install faiss` finds no version (the last one on PyPI has files only for Python 3.7 and older), so the install line of the README stops. Without it, `example.py` stops because `cv2` is missing, and then at `from kornia.constants import T`, which kornia 0.9.0 (October 2026) no longer has. `T` is not used in the scripts.
- kornia 0.9.0 also changed its SIFT (position of the spatial cells). With kornia 0.9.2 the released SIFT-SV-64 gives 30.15 / 79.16 / 44.71 instead of 30.54 / 79.47 / 44.82, and SIFT 24.88 / 69.84 / 37.53. With kornia 0.7.0 to 0.8.3 the SIFT descriptors are the same as with 0.6.7 (one sequence).
- kornia 0.8.3 does not import with torch 2.16, but it works with torch 2.5.1. The install line `numpy kornia==0.8.3 tqdm torch==2.5.1 torchvision==0.20.1 scipy faiss-cpu tensorboard_logger "protobuf<3.21" tabulate opencv-python-headless scikit-learn` works: SIFT-SV-64 is the same to 0.00001 (one sequence, CPU), and the helper modules of the training scripts can be imported. The training was not run.

## Reviewer note (main session, 2026-12-25)

- PR branch checked on 2026-12-25: all 30 values and the default demo (SIFT and SIFT-SV-64) agree with the raw benchmark output; the Liberty copy in the Internet Archive answers with 1,362,418,376 bytes; kornia 0.9.0 is dated 2026-10-23 on PyPI, and `T` is imported but not used in the two scripts. The GPU path of the PR branch was not run here.
