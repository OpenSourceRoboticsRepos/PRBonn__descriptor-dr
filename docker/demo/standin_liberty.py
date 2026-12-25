#!/usr/bin/env python3
"""Write 128 HPatches patches in the cache format of torchvision's PhotoTour. A stand-in, not the Liberty data."""
import sys

import cv2
import numpy as np
import torch

strip = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE).reshape(-1, 65, 65)[:128]
patches = np.stack([cv2.resize(p, (64, 64)) for p in strip])
empty = torch.zeros(len(patches), dtype=torch.int64)
torch.save((torch.from_numpy(patches), empty, torch.zeros((1, 3), dtype=torch.int64)), sys.argv[2])
print(f"wrote {len(patches)} stand-in patches")
