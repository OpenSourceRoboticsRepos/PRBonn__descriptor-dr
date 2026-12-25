#!/usr/bin/env python3
"""Collect the results of hpatches_eval.py and compare them with the numbers of the paper."""
import pathlib
import sys

import dill
import numpy as np

# matching, verification, retrieval mAP [%], split a: pics/SIFT-Hpatches.png (Fig. 6) and pics/HardNet-Hpatches.PNG
PAPER = {
    "SIFT": (24.78, 69.69, 37.49),
    "SIFT_sv_dim16": (18.15, 78.60, 32.80),
    "SIFT_sv_dim24": (23.81, 78.96, 38.33),
    "SIFT_sv_dim32": (27.11, 79.12, 41.64),
    "SIFT_sv_dim64": (30.54, 79.47, 44.81),
    "HardNet": (50.65, 90.00, 65.54),
    "HardNet_sv_dim16": (22.42, 83.15, 41.65),
    "HardNet_sv_dim24": (32.88, 86.43, 51.18),
    "HardNet_sv_dim32": (38.62, 87.74, 56.10),
    "HardNet_sv_dim64": (47.70, 89.94, 63.58),
}
# PCA fitted on Liberty in the paper; here on HPatches training sequences: shown, never judged
PAPER_PCA = {
    "SIFT_pca16": (12.11, 69.23, 25.63), "SIFT_pca24": (16.93, 72.50, 31.65),
    "SIFT_pca32": (19.50, 73.79, 34.71), "SIFT_pca64": (22.80, 74.44, 37.87),
    "HardNet_pca16": (21.84, 82.41, 39.48), "HardNet_pca24": (32.58, 86.20, 50.13),
    "HardNet_pca32": (38.36, 87.77, 55.67), "HardNet_pca64": (47.48, 89.99, 63.46),
}
SIZES = (100, 500, 1000, 5000, 10000, 15000, 20000)


def load(folder, name, task):
    """Read one result file written by hpatches_eval.py, or return None."""
    path = folder / f"{name}_{task}_a.p"
    if not path.exists():
        return None
    with open(path, "rb") as stream:
        return dill.load(stream)  # nosec B301 (written by the previous step of this demo)


def candidates(folder, name):
    """Return every reading of the three metrics, in percent."""
    out = {}
    res = load(folder, name, "matching")
    if res:
        out["matching"] = np.mean([res[s][t][i]["ap"] for s in res for t in "eht" for i in range(1, 6)])
    res = load(folder, name, "verification")
    if res:
        for kind, key in (("imbalanced", "ap"), ("balanced", "auc")):
            for side in ("inter", "intra"):
                out[f"verif {kind} {side}"] = np.mean([res[t][side][kind][key] for t in "eht"])
            out[f"verif {kind} mean"] = np.mean([out[f"verif {kind} {s}"] for s in ("inter", "intra")])
    res = load(folder, name, "retrieval")
    if res:
        for size in SIZES:
            out[f"retr {size}"] = np.mean([res[q][t][size]["ap"] for q in res for t in "eht"])
        out["retr mean of sizes"] = np.mean([out[f"retr {size}"] for size in SIZES])
    return {key: 100 * value for key, value in out.items()}


def main():
    """Print the table and the verdict. Arguments: results folder, verification key, retrieval key."""
    folder = pathlib.Path(sys.argv[1])
    keys = ("matching", sys.argv[2], sys.argv[3])
    ours = {n: candidates(folder, n) for n in list(PAPER) + ["RootSIFT"] + list(PAPER_PCA)}
    if "--candidates" in sys.argv:
        for name in ("SIFT", "HardNet"):
            for key, value in ours[name].items():
                print(f"[candidates] {name:8s} {key:26s} {value:6.2f}   paper {PAPER[name]}")
        return
    print(f"mAP [%], split a, metrics: {' | '.join(keys)}; ours (paper)")
    worst, complete, table = {}, True, {}
    for name, values in ours.items():
        if not all(k in values for k in keys):
            complete = complete and name not in PAPER
            continue
        row = [values[k] for k in keys]
        table[name] = row
        paper = PAPER.get(name) or PAPER_PCA.get(name)
        cells = "  ".join(f"{v:6.2f} ({f'{p:5.2f}' if paper else '  -  '})" for v, p in zip(row, paper or row))
        print(f"{name:17s} {cells}{'' if name in PAPER else '   (not judged)'}")
        if name in PAPER:
            worst[name] = max(abs(v - p) for v, p in zip(row, paper))
    check_a = worst.get("SIFT_sv_dim64", 99) <= 1.0
    check_b = {"SIFT", "SIFT_sv_dim64"} <= set(table) and all(
        r > o for r, o in zip(table["SIFT_sv_dim64"], table["SIFT"]))
    others = {n: w for n, w in worst.items() if n != "SIFT_sv_dim64"}
    check_c = all(w <= 1.5 for w in others.values())
    print(f"[demo] A SIFT-SV-64 within 1.0 point of the paper: {check_a}")
    print(f"[demo] B SIFT-SV-64 (64-D) better than SIFT (128-D) in the three tasks: {check_b}")
    print(f"[demo] C the {len(others)} other judged descriptors within 1.5 points: {check_c}, "
          f"largest difference {max(others.values(), default=float('nan')):.2f}")
    print(f"[demo] largest difference of a judged value: {max(worst.values(), default=float('nan')):.3f}")
    print(f"[demo] scope: {'all ten descriptors' if complete else 'only the descriptors listed above'}")
    passed = check_a and check_b and check_c
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
