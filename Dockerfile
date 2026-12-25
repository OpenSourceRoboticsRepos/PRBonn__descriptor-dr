# Replication image for PRBonn/descriptor-dr (ICRA 2023), HPatches evaluation of the released weights.
#
# Build (from the repository root):
#   docker build -t descriptor-dr:demo .
# Data (4.5 GB zip, 4.4 GB more when unpacked; public, no account):
#   bash docker/fetch_hpatches.sh <data>
# Run (<out> must be writable by the uid given with --user; without a GPU, leave out --gpus all):
#   docker run --rm --gpus all --user $(id -u):$(id -g) -v <data>/hpatches-release:/hpatches:ro -v <out>:/out \
#     descriptor-dr:demo
# The default command extracts and scores SIFT and SIFT-SV-64 with the official benchmark. With a GPU, SIFT-SV-64
# comes from the authors' script, which needs CUDA; without one, from docker/demo/extract_descriptors.py.
# "all" scores the ten descriptors of the comparison with the paper, "pca" adds RootSIFT and PCA baselines:
#   docker run ... descriptor-dr:demo bash docker/demo/run_demo.sh all
FROM python:3.8-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends git unzip wget ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Versions of autumn 2022. pandas 0.25.3 is the last one with DataFrame.as_matrix (used by hpatches-benchmark
# together with to_numpy).
RUN pip install --no-cache-dir torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
      --extra-index-url https://download.pytorch.org/whl/cu113 \
 && pip install --no-cache-dir numpy==1.21.6 pandas==0.25.3 scipy==1.7.3 scikit-learn==1.0.2 \
      kornia==0.6.7 opencv-python-headless==4.6.0.66 tqdm==4.64.1 tabulate==0.8.10 joblib==1.1.1 dill==0.3.5.1

# Official benchmark, pinned; the archive avoids 240 MB of history.
ARG HB=e0c993c7756d26129fef47f752f79e4cfe6681aa
RUN wget -nv --tries=5 --timeout=60 -O /tmp/hb.tar.gz https://github.com/hpatches/hpatches-benchmark/archive/${HB}.tar.gz \
 && mkdir -p /opt/hpatches-benchmark \
 && tar -xzf /tmp/hb.tar.gz -C /opt/hpatches-benchmark --strip-components=1 \
 && rm /tmp/hb.tar.gz

# HardNet weights that kornia downloads on first use (needed for the HardNet variants only).
ENV TORCH_HOME=/opt/torch
RUN python -c "import kornia; kornia.feature.HardNet(pretrained=True)" && chmod -R a+rX /opt/torch

RUN useradd -m -u 1000 demo
WORKDIR /descriptor-dr
COPY . .
RUN mkdir -p /out && chown demo:demo /out
ENV PYTHONUNBUFFERED=1 HOME=/home/demo OUT_DIR=/out HPATCHES=/hpatches
USER demo
CMD ["bash", "docker/demo/run_demo.sh"]
