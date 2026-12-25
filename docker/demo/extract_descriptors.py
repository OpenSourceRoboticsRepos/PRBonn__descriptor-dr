#!/usr/bin/env python3
"""Extract original, reduced (released weights) and PCA descriptors on HPatches.

Written for the replication: the repository only has an extraction script for SIFT_sv_dim64.
The steps are those of hpatches_extract_SIFT_64.py (bilinear resize 65 -> 32, kornia descriptor, encoder,
csv with 5 decimals). Encoders are copied from dr_sv_SIFT.py and dr_sv_HardNet.py.

Names: SIFT, HardNet, RootSIFT, <SIFT|HardNet>_sv_dim<16|24|32|64>, <SIFT|HardNet>_pca<N>.
The PCA is fitted on the reference patches of the 76 training sequences of split 'a', because the
download address of the Liberty patches used by the paper no longer answers. It is a stand-in for the paper's PCA, not the same baseline.
"""
import argparse
import json
import pathlib
import re

import cv2
import kornia
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

TYPES = ["ref"] + [f"{level}{i}" for level in "eht" for i in range(1, 6)]


class SiftEncoder(nn.Module):
    """Encoder of dr_sv_SIFT.py (hidden = 512, two hidden layers, ReLU before BatchNorm)."""

    def __init__(self, dim, hidden=512):
        super().__init__()
        self.enc_net = nn.Sequential(
            nn.Linear(128, hidden), nn.ReLU(), nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.BatchNorm1d(hidden),
            nn.Linear(hidden, dim))

    def forward(self, x):
        """Project and normalise."""
        y = self.enc_net(x)
        return y / torch.sqrt((y * y).sum(1, keepdim=True) + 1e-10)


class HardNetEncoder(nn.Module):
    """Encoder of dr_sv_HardNet.py (hidden = 96, one hidden layer, BatchNorm before ReLU)."""

    def __init__(self, dim, hidden=96):
        super().__init__()
        self.enc_net = nn.Sequential(
            nn.Linear(128, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, x):
        """Project and normalise."""
        return F.normalize(self.enc_net(x), dim=1)


def read_patches(path):
    """Return the patches of one HPatches strip as a float tensor N x 1 x 32 x 32."""
    strip = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    patches = strip.reshape(-1, 65, 65)
    small = np.stack([cv2.resize(p, (32, 32)) for p in patches])
    return torch.from_numpy(small[:, None].astype(np.float32))


def make_base(name, device):
    """Return the kornia descriptor with the settings of the repository."""
    if name == "HardNet":
        return kornia.feature.HardNet(pretrained=True).to(device).eval()
    return kornia.feature.SIFTDescriptor(32, 8, 4, name == "RootSIFT").to(device).eval()


def describe(base, patches, device):
    """Run the base descriptor in batches."""
    return torch.cat([base(part.to(device)) for part in patches.split(512)])


def make_reducer(name, base, models, root, train, device):
    """Return a function that maps N x 128 descriptors to the output array of the variant."""
    if "_sv_dim" in name:
        kind, dim = name.split("_sv_dim")
        encoder = {"SIFT": SiftEncoder, "HardNet": HardNetEncoder}[kind](int(dim))
        encoder.load_state_dict(torch.load(models / f"{name}.pth", map_location="cpu"), strict=True)
        print(f"[extract] {name}.pth: all keys and shapes match")
        encoder.to(device).eval()
        return lambda x: encoder(x).cpu().numpy()
    if "_pca" in name:
        data = [describe(base, read_patches(root / s / "ref.png"), device).cpu().numpy() for s in train]
        pca = PCA(n_components=int(name.split("_pca")[1])).fit(np.concatenate(data))
        print(f"[extract] {name}: fitted on {sum(map(len, data))} HPatches training patches")
        return lambda x: pca.transform(x.cpu().numpy())
    return lambda x: x.cpu().numpy()


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=pathlib.Path, help="hpatches-release folder")
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--models", type=pathlib.Path, default=pathlib.Path("models"))
    parser.add_argument("--splits", type=pathlib.Path,
                        default=pathlib.Path("/opt/hpatches-benchmark/tasks/splits/splits.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads(args.splits.read_text())["a"]
    for kind in ("SIFT", "RootSIFT", "HardNet"):
        names = [n for n in args.names if re.split("_", n)[0] == kind]
        if not names:
            continue
        with torch.no_grad():
            base = make_base(kind, device)
            reducers = {n: make_reducer(n, base, args.models, args.root, split["train"], device) for n in names}
            for seq in split["test"]:
                for kind_of_patch in TYPES:
                    desc = describe(base, read_patches(args.root / seq / f"{kind_of_patch}.png"), device)
                    for name, reduce in reducers.items():
                        folder = args.out / name / seq
                        folder.mkdir(parents=True, exist_ok=True)
                        np.savetxt(folder / f"{kind_of_patch}.csv", reduce(desc), delimiter=",", fmt="%10.5f")
        print(f"[extract] {', '.join(names)}: {len(split['test'])} test sequences on {device}", flush=True)


if __name__ == "__main__":
    main()
