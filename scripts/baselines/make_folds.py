"""Freeze DEC-03: three repeats of five class-by-batch stratified SHA-group folds."""

import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "index" / "D-01_clean.csv"
FOLDS = ROOT / "data" / "splits" / "folds.csv"
REPORTS = ROOT / "reports"
SEEDS = (42, 43, 44)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    index = read_csv(INDEX)
    if len(index) != 196 or len({r["sha256"] for r in index}) != 196:
        raise RuntimeError("Expected 196 unique-SHA clean images before fold generation")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    keys = np.array([f"{r['label3']}|{r['batch']}" for r in index])
    groups = np.array([r["sha256"] for r in index])
    rows = []
    balance = []
    for repeat, seed in enumerate(SEEDS):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        assignments = {}
        for fold, (_, test) in enumerate(splitter.split(np.zeros(len(index)), keys, groups)):
            for position in test:
                if position in assignments:
                    raise RuntimeError("Image assigned to multiple test folds")
                assignments[int(position)] = fold
        if len(assignments) != len(index):
            raise RuntimeError("Not every image has a test fold")
        by_sha = defaultdict(set)
        for position, fold in assignments.items():
            by_sha[groups[position]].add(fold)
        if any(len(folds) != 1 for folds in by_sha.values()):
            raise RuntimeError("A SHA group crosses folds")
        for position, image in enumerate(index):
            rows.append({"image_id": image["image_id"], "repeat": repeat, "fold": assignments[position]})
        for fold in range(5):
            members = [index[i] for i, assigned in assignments.items() if assigned == fold]
            counts = Counter((r["label3"], r["batch"]) for r in members)
            for label in ("normal", "osteopenia", "osteoporosis"):
                for batch in ("JPEG", "jpg"):
                    balance.append(
                        {
                            "repeat": repeat,
                            "seed": seed,
                            "fold": fold,
                            "class": label,
                            "batch": batch,
                            "n": counts[(label, batch)],
                            "git_commit": source_commit,
                            "python": platform.python_version(),
                            "numpy": np.__version__,
                            "sklearn": sklearn.__version__,
                        }
                    )
    write_csv(FOLDS, rows)
    write_csv(REPORTS / "fold_balance.csv", balance)
    summary = {
        "git_commit_at_generation": source_commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "method": "StratifiedGroupKFold on (label3, batch), SHA-256 grouping",
        "seeds": list(SEEDS),
        "n_splits": 5,
        "rows": len(rows),
        "unique_image_ids": len(index),
        "fold_csv_sha256": digest(FOLDS),
        "index_csv_sha256": digest(INDEX),
        "cross_fold_sha_groups": 0,
        "separate_locked_test_set": False,
    }
    (REPORTS / "fold_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
