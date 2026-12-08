"""Reproduce D-01 v0 baselines from raw files and the committed DEC-03 folds."""

import json
import time

from batch_probe import run as batch_probe
from batch_sensitivity import run as batch_sensitivity
from binary_models import run as binary_models
from build_index import run as build_index
from common import FOLDS, INDEX, REPORTS, git, sha256
from extract_features import run as extract_features
from preflight import run as preflight
from preprocess import run as preprocess
from regression_models import run as regression_models
from report import run as report


def verify_frozen_folds():
    manifest = json.loads((REPORTS / "fold_manifest.json").read_text(encoding="utf-8"))
    if sha256(FOLDS) != manifest["fold_csv_sha256"]:
        raise RuntimeError("Frozen folds.csv hash differs from committed DEC-03 manifest")
    if sha256(INDEX) != manifest["index_csv_sha256"]:
        raise RuntimeError("Clean index differs from the frozen-fold source")
    if git("status", "--porcelain", "--", "data/splits/folds.csv"):
        raise RuntimeError("Frozen folds.csv has uncommitted edits")
    return git("log", "-1", "--format=%H", "--", "data/splits/folds.csv")


def main():
    started = time.monotonic()
    preflight()
    build_index()
    split_commit = verify_frozen_folds()
    print(f"Frozen DEC-03 folds: {split_commit}", flush=True)
    preprocess()
    extract_features()
    batch_probe()
    binary_models()
    regression_models()
    batch_sensitivity()
    preflight()  # Repeat frozen raw-file SHA check after all modeling.
    result = report()
    print(json.dumps({**result, "elapsed_seconds": time.monotonic() - started}, indent=2), flush=True)


if __name__ == "__main__":
    main()
