"""Audit step 2: find near-duplicates and augmented copies, and cluster them.

Why: if two near-identical images land in train and test, the test score is
inflated (data leakage). Splits must therefore be made on CLUSTERS, not images.

Usage:  python -m bonewatch.data.duplicates D-01 [--threshold 6]

The perceptual hash is compared against the other image's hash AND its
horizontally flipped hash, so mirrored augmentation copies are caught.
Rotated / cropped copies are NOT caught: extend with embedding similarity later.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bonewatch.paths import interim_dir

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _to_u64(hexes) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(np.bitwise_xor(a[:, None], b[None, :]))
    return _POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1, dtype=np.int16)


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.p[max(ri, rj)] = min(ri, rj)


def cluster_images(inv: pd.DataFrame, threshold: int = 6, chunk: int = 256):
    """Return (inv with cluster_id, cluster_size, pairs sample DataFrame)."""
    inv = inv.reset_index(drop=True).copy()
    ok = inv["phash"].notna().values
    idx = np.where(ok)[0]
    a = _to_u64(inv.loc[idx, "phash"])
    af = _to_u64(inv.loc[idx, "phash_flip"])
    uf = _UF(len(inv))
    pairs = []
    for s in range(0, len(idx), chunk):
        e = min(s + chunk, len(idx))
        d = np.minimum(_hamming(a[s:e], a), _hamming(a[s:e], af))
        ii, jj = np.where(d <= threshold)
        for i, j in zip(ii + s, jj):
            if i < j:
                uf.union(idx[i], idx[j])
                if len(pairs) < 20000:
                    pairs.append((idx[i], idx[j], int(d[i - s, j])))
    roots = [uf.find(i) for i in range(len(inv))]
    inv["cluster_id"] = pd.factorize(pd.Series(roots))[0]
    inv["cluster_size"] = inv.groupby("cluster_id")["cluster_id"].transform("size")
    p = pd.DataFrame(pairs, columns=["i", "j", "distance"])
    if len(p):
        p["path_a"] = inv.loc[p["i"], "rel_path"].values
        p["path_b"] = inv.loc[p["j"], "rel_path"].values
        p["label_a"] = inv.loc[p["i"], "label"].values
        p["label_b"] = inv.loc[p["j"], "label"].values
        p = p.drop(columns=["i", "j"]).sort_values("distance")
    return inv, p


def report(inv: pd.DataFrame) -> dict:
    multi = inv[inv["cluster_size"] > 1]
    conflicts = inv.groupby("cluster_id")["label"].nunique()
    return {
        "n_images": len(inv),
        "n_clusters": inv["cluster_id"].nunique(),
        "n_clusters_with_copies": multi["cluster_id"].nunique(),
        "n_images_in_copy_clusters": len(multi),
        "n_label_conflict_clusters": int((conflicts > 1).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset_id")
    ap.add_argument("--threshold", type=int, default=6, help="max Hamming distance (of 64 bits)")
    a = ap.parse_args()
    d = interim_dir(a.dataset_id)
    inv = pd.read_csv(d / "inventory.csv")
    inv, pairs = cluster_images(inv, a.threshold)
    inv.to_csv(d / "clusters.csv", index=False)
    pairs.head(200).to_csv(d / "duplicate_pairs_sample.csv", index=False)
    r = report(inv)
    print(f"Wrote {d / 'clusters.csv'} and duplicate_pairs_sample.csv")
    for k, v in r.items():
        print(f"{k}: {v}")
    print("\nNEXT: open 20 pairs from duplicate_pairs_sample.csv and LOOK at them to tune --threshold.")
    print("Label-conflict clusters (same image, different class) are a labelling red flag: log them.")


if __name__ == "__main__":
    main()
