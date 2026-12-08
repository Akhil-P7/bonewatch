"""Frozen data, feature pipelines, and uncertainty helpers for the D-01 baselines."""

import csv
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
INDEX = ROOT / "data" / "index" / "D-01_clean.csv"
FOLDS = ROOT / "data" / "splits" / "folds.csv"
FEATURES = ROOT / "data" / "features" / "resnet50_224.npy"
CONFIG = ROOT / "configs" / "baseline_v0.json"
IMAGE_COLUMNS = [f"im{i:04}" for i in range(2048)]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def context():
    split_commit = git("log", "-1", "--format=%H", "--", "data/splits/folds.csv")
    if not split_commit:
        raise RuntimeError("DEC-03 folds are not committed")
    if git("status", "--porcelain", "--", "data/splits/folds.csv"):
        raise RuntimeError("Frozen folds have uncommitted changes")
    feature = json.loads((REPORTS / "feature_summary.json").read_text(encoding="utf-8"))
    prepared = json.loads((REPORTS / "preprocessing_summary.json").read_text(encoding="utf-8"))
    indexed = json.loads((REPORTS / "index_summary.json").read_text(encoding="utf-8"))
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "split_commit": split_commit,
        "config_sha256": sha256(CONFIG),
        "folds_sha256": sha256(FOLDS),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "openpyxl": indexed["openpyxl"],
        "pillow": prepared["pillow"],
        "torch": feature["torch"],
        "torchvision": feature["torchvision"],
        "resnet_weights_sha256": feature["weights_sha256"],
    }


def load():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads((REPORTS / "fold_manifest.json").read_text(encoding="utf-8"))
    if manifest["fold_csv_sha256"] != sha256(FOLDS):
        raise RuntimeError("Frozen fold file hash changed")
    if manifest["index_csv_sha256"] != sha256(INDEX):
        raise RuntimeError("Clean index differs from frozen-fold input")
    frame = pd.read_csv(INDEX, dtype={"image_id": str})
    frame["batch"] = frame["batch"].astype(str)
    folds = pd.read_csv(FOLDS, dtype={"image_id": str})
    if len(frame) != 196 or len(folds) != 588:
        raise RuntimeError("Incorrect index/fold lengths")
    if set(frame.image_id) != set(folds.image_id):
        raise RuntimeError("Fold IDs differ from clean index")
    for field in cfg["clinical_categorical"]:
        frame[field] = frame[field].replace("", np.nan).astype("object")
    for field in cfg["clinical_numeric"]:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    feature_summary = json.loads((REPORTS / "feature_summary.json").read_text(encoding="utf-8"))
    feature_ids = pd.read_csv(ROOT / feature_summary["id_file"], dtype={"image_id": str})
    values = np.load(FEATURES, allow_pickle=False)
    if values.shape != (196, 2048) or feature_ids.image_id.tolist() != frame.image_id.tolist():
        raise RuntimeError("ResNet rows do not align with clean index")
    if sha256(FEATURES) != feature_summary["feature_sha256"]:
        raise RuntimeError("ResNet feature hash changed")
    image_frame = pd.DataFrame(values, columns=IMAGE_COLUMNS, index=frame.index)
    data = pd.concat((frame, image_frame), axis=1)
    return cfg, data, folds, context()


def outer_splits(data, folds):
    by_id = {identifier: i for i, identifier in enumerate(data.image_id)}
    for repeat in range(3):
        members = folds[folds.repeat == repeat]
        assignment = {by_id[r.image_id]: int(r.fold) for r in members.itertuples()}
        if len(assignment) != len(data):
            raise RuntimeError("Incomplete fold assignments")
        for fold in range(5):
            test = np.array([i for i, f in assignment.items() if f == fold])
            train = np.array([i for i, f in assignment.items() if f != fold])
            if set(data.iloc[train].sha256) & set(data.iloc[test].sha256):
                raise RuntimeError("Exact SHA leakage between training and test")
            yield repeat, fold, train, test


def image_transform(cfg):
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "pca",
                PCA(
                    n_components=cfg["pca_components"],
                    svd_solver="randomized",
                    iterated_power=2,
                    n_oversamples=5,
                    random_state=42,
                ),
            ),
        ]
    )


def clinical_transform(cfg, variant="base"):
    numbers = list(cfg["clinical_numeric"])
    categories = list(cfg["clinical_categorical"])
    if variant == "drop_fracture_fields":
        numbers = [name for name in numbers if name not in {"fracture_any", "fracture_unknown"}]
        categories.remove("fracture_site")
    ordinary = [name for name in numbers if name != "fracture_any"]
    pieces = [
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ordinary),
        (
            "categories",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categories,
        ),
    ]
    if "fracture_any" in numbers:
        pieces.append(
            (
                "fracture_any",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
                        ("scale", StandardScaler()),
                    ]
                ),
                ["fracture_any"],
            )
        )
    return pieces


def design(cfg, model, variant="base"):
    if model == "B0":
        pieces = [
            ("age", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age"])
        ]
    elif model == "B1":
        pieces = clinical_transform(cfg, variant)
    elif model == "B2":
        pieces = [("image", image_transform(cfg), IMAGE_COLUMNS)]
    elif model == "B3":
        pieces = [
            ("image", image_transform(cfg), IMAGE_COLUMNS),
            ("age", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age"]),
        ]
    elif model == "B4":
        pieces = [("image", image_transform(cfg), IMAGE_COLUMNS), *clinical_transform(cfg, variant)]
    else:
        raise ValueError(model)
    return ColumnTransformer(pieces, sparse_threshold=0.3)


def classifier(cfg, model, learner="logistic", variant="base", seed=42):
    prep = design(cfg, model, variant)
    if learner == "forest":
        estimator = RandomForestClassifier(
            n_estimators=cfg["rf_n_estimators"],
            min_samples_leaf=cfg["rf_min_samples_leaf"],
            max_features=cfg["rf_max_features"],
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    else:
        estimator = LogisticRegression(
            C=1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed
        )
    return Pipeline([("prep", prep), ("clf", estimator)])


def ridge_pipeline(cfg, model, alpha=1.0):
    return Pipeline([("prep", design(cfg, model)), ("ridge", Ridge(alpha=alpha))])


def threshold_at_sensitivity(y_true, probability, sensitivity):
    positives = np.sort(np.asarray(probability)[np.asarray(y_true) == 1])
    if not len(positives):
        raise RuntimeError("No positive inner-CV predictions")
    offset = len(positives) - int(np.ceil(sensitivity * len(positives)))
    return float(positives[max(0, offset)])


def interval(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return [None, None]
    return [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))]


def bootstrap_metric(y, predictions, scorer, n=2000, seed=20261208):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    predictions = np.asarray(predictions)
    if scorer in {sensitivity, specificity, balanced_accuracy}:
        chosen = rng.integers(0, len(y), size=(n, len(y)))
        truth = y[chosen].astype(bool)
        decisions = predictions[:, chosen].astype(bool)
        positives = truth.sum(axis=1)
        negatives = len(y) - positives
        tp = np.logical_and(decisions, truth[None, :, :]).sum(axis=2)
        tn = np.logical_and(~decisions, (~truth)[None, :, :]).sum(axis=2)
        sens = np.divide(tp, positives[None, :], out=np.full(tp.shape, np.nan), where=positives[None, :] > 0)
        spec = np.divide(tn, negatives[None, :], out=np.full(tn.shape, np.nan), where=negatives[None, :] > 0)
        sampled = sens if scorer is sensitivity else (spec if scorer is specificity else (sens + spec) / 2)
        values = sampled.mean(axis=0)
        point = float(np.mean([scorer(y, predictions[repeat]) for repeat in range(predictions.shape[0])]))
        return point, interval(values), int(np.isfinite(values).sum())
    values = []
    for _ in range(n):
        chosen = rng.integers(0, len(y), len(y))
        scores = [scorer(y[chosen], predictions[repeat, chosen]) for repeat in range(predictions.shape[0])]
        if all(np.isfinite(score) for score in scores):
            values.append(float(np.mean(scores)))
    point = float(np.mean([scorer(y, predictions[repeat]) for repeat in range(predictions.shape[0])]))
    return point, interval(values), len(values)


def auc(y, probability):
    labels = np.asarray(y)
    n_positive = int(np.sum(labels == 1))
    n_negative = int(np.sum(labels == 0))
    if n_positive == 0 or n_negative == 0:
        return np.nan
    ranks = rankdata(probability, method="average")
    return float((ranks[labels == 1].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def sensitivity(y, decisions):
    return float(np.mean(np.asarray(decisions)[np.asarray(y) == 1])) if np.any(np.asarray(y) == 1) else np.nan


def specificity(y, decisions):
    return float(np.mean(1 - np.asarray(decisions)[np.asarray(y) == 0])) if np.any(np.asarray(y) == 0) else np.nan


def balanced_accuracy(y, decisions):
    return float(balanced_accuracy_score(y, decisions)) if len(np.unique(y)) == 2 else np.nan


def spearman(y, prediction):
    value = spearmanr(y, prediction).statistic
    return float(value) if np.isfinite(value) else np.nan


def mae(y, prediction):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(prediction))))


def write_csv(path, rows, meta):
    if not rows:
        raise ValueError("No result rows")
    output = [{**row, **meta} for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def write_json(path, value, meta):
    path.write_text(json.dumps({**meta, **value}, indent=2) + "\n", encoding="utf-8")
