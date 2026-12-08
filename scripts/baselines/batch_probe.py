"""Test whether DEC-13 processing removes batch cues in statistics or CNN features."""

import csv
import json

import numpy as np
from common import IMAGE_COLUMNS, REPORTS, auc, bootstrap_metric, image_transform, load, write_csv, write_json
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def run():
    cfg, data, _, meta = load()
    with (REPORTS / "processed_manifest.csv").open(encoding="utf-8", newline="") as stream:
        processed = {r["image_id"]: r for r in csv.DictReader(stream)}
    stats = cfg["processed_batch_probe_features"]
    x_stats = np.array([[float(processed[identifier][name]) for name in stats] for identifier in data.image_id])
    x_image = data[IMAGE_COLUMNS]
    y = (data.batch == "JPEG").astype(int).to_numpy()
    groups = data.sha256.to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    methods = {
        "processed_stats_logistic": (
            x_stats,
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=42)),
                ]
            ),
        ),
        "processed_stats_forest": (
            x_stats,
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=cfg["rf_n_estimators"],
                            min_samples_leaf=cfg["rf_min_samples_leaf"],
                            max_features=cfg["rf_max_features"],
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        "cnn_features_pca32_logistic": (
            x_image,
            Pipeline(
                [
                    ("image", image_transform(cfg)),
                    ("clf", LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=42)),
                ]
            ),
        ),
    }
    results = []
    predictions = []
    for name, (features, model) in methods.items():
        oof = np.full(len(y), np.nan)
        assigned_fold = np.full(len(y), -1)
        fold_counts = []
        for fold, (train, test) in enumerate(cv.split(features, y, groups)):
            model.fit(features.iloc[train] if hasattr(features, "iloc") else features[train], y[train])
            test_x = features.iloc[test] if hasattr(features, "iloc") else features[test]
            oof[test] = model.predict_proba(test_x)[:, 1]
            assigned_fold[test] = fold
            fold_counts.append({"fold": fold, "test_n": len(test), "JPEG_n": int(y[test].sum())})
        value, ci, valid = bootstrap_metric(y, oof[None, :], auc, cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
        results.append(
            {
                "model": name,
                "outcome": "JPEG batch versus jpg",
                "n": len(y),
                "JPEG_n": int(y.sum()),
                "jpg_n": int(len(y) - y.sum()),
                "auroc": value,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "bootstrap_valid": valid,
                "fold_counts": json.dumps(fold_counts),
            }
        )
        predictions.extend(
            {
                "model": name,
                "image_id": identifier,
                "batch": batch,
                "fold": int(assigned_fold[i]),
                "probability_JPEG": float(oof[i]),
            }
            for i, (identifier, batch) in enumerate(zip(data.image_id, data.batch, strict=True))
        )
    write_csv(REPORTS / "batch_probe.csv", results, meta)
    write_csv(REPORTS / "batch_predictions.csv", predictions, meta)
    write_json(
        REPORTS / "batch_probe_summary.json",
        {
            "processed_stats_features": stats,
            "models": list(methods),
            "interpretation": "AUROC above chance means batch style remains detectable after DEC-13 processing.",
        },
        meta,
    )
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
