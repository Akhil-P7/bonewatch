"""Leakage-safe splits: stratified, grouped, with a locked test set.

Usage:
  python -m bonewatch.data.splits D-01 --tag v0                      # group by near-duplicate cluster
  python -m bonewatch.data.splits D-04 --tag v0 --group-regex "^(\\d+)"  # group by patient id in filename

Output: data/splits/<ID>_<tag>.csv  and  <ID>_<tag>.json (parameters + hashes).
Commit both files. The test rows are LOCKED: never tune on them (workbook rule 4).
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from bonewatch.paths import SPLITS, interim_dir


def assert_no_leakage(df: pd.DataFrame, group_col: str) -> None:
    key = np.where(df["split"] == "test", "test", df["fold"].astype(str))
    n = pd.DataFrame({"g": df[group_col].values, "k": key}).groupby("g")["k"].nunique()
    bad = n[n > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups appear in more than one split/fold, e.g. {list(bad.index[:5])}")


def make_splits(df, label_col="label", group_col="cluster_id", test_frac=0.2, n_folds=5, seed=42):
    df = df.reset_index(drop=True).copy()
    k = max(2, round(1 / test_frac))
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    _, test_idx = next(sg.split(df, df[label_col], df[group_col]))
    df["split"] = "trainval"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1
    tv = df[df["split"] == "trainval"]
    sg2 = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, val) in enumerate(sg2.split(tv, tv[label_col], tv[group_col])):
        df.loc[tv.index[val], "fold"] = f
    assert_no_leakage(df, group_col)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset_id")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-regex", default=None, help="regex with one group to read patient id from rel_path")
    a = ap.parse_args()
    d = interim_dir(a.dataset_id)
    src = d / "clusters.csv"
    if not src.exists():
        raise SystemExit("Run the inventory and duplicates steps first (make audit D=<ID>).")
    df = pd.read_csv(src)
    group_col = "cluster_id"
    if a.group_regex:
        df["patient_id"] = df["rel_path"].str.extract(a.group_regex, expand=False)
        if df["patient_id"].isna().any():
            raise SystemExit("group-regex did not match every filename; fix the pattern.")
        group_col = "patient_id"
    out = make_splits(df, "label", group_col, a.test_frac, a.folds, a.seed)
    SPLITS.mkdir(parents=True, exist_ok=True)
    stem = f"{a.dataset_id}_{a.tag}"
    cols = ["rel_path", "label", group_col, "split", "fold"]
    out[cols].to_csv(SPLITS / f"{stem}.csv", index=False)
    test_ids = "\n".join(sorted(out.loc[out["split"] == "test", "rel_path"]))
    manifest = {
        "dataset": a.dataset_id, "tag": a.tag, "group_col": group_col, "test_frac": a.test_frac,
        "folds": a.folds, "seed": a.seed, "n_images": len(out),
        "counts": out.groupby(["split", "label"]).size().rename("n").reset_index().to_dict("records"),
        "csv_sha256": hashlib.sha256((SPLITS / f"{stem}.csv").read_bytes()).hexdigest(),
        "test_set_sha256": hashlib.sha256(test_ids.encode()).hexdigest(),
        "locked": True,
    }
    (SPLITS / f"{stem}.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote data/splits/{stem}.csv and .json (test set locked). Commit both.")
    print(out.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
