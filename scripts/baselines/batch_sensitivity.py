"""Evaluate frozen classifiers across and within the two source-image batches."""

import csv
import json

import numpy as np
from common import REPORTS, auc, bootstrap_metric, classifier, load, write_csv, write_json
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

MODELS = (("B0_age", "B0"), ("B2_image", "B2"), ("B3_image_age", "B3"))


def run():
    cfg, data, _, meta = load()
    with (REPORTS / "binary_predictions.csv").open(encoding="utf-8", newline="") as stream:
        binary = list(csv.DictReader(stream))
    lookup = {(r["model"], int(r["repeat"]), r["image_id"]): float(r["probability_low_bmd"]) for r in binary}
    y = data.label_bin.to_numpy(dtype=int)
    rows = []
    predictions = []
    for source, target in (("jpg", "JPEG"), ("JPEG", "jpg")):
        train = np.flatnonzero(data.batch.to_numpy() == source)
        test = np.flatnonzero(data.batch.to_numpy() == target)
        for name, model_type in MODELS:
            base = classifier(cfg, model_type, seed=42)
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
            splits = list(inner.split(data.iloc[train], y[train], data.iloc[train].sha256))
            search = GridSearchCV(
                base,
                {"clf__C": cfg["logistic_C_grid"]},
                scoring="roc_auc",
                cv=splits,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(data.iloc[train], y[train])
            probability = search.predict_proba(data.iloc[test])[:, 1]
            value, ci, valid = bootstrap_metric(
                y[test], probability[None, :], auc, cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
            )
            rows.append(
                {
                    "analysis": "cross_batch",
                    "model": name,
                    "train_batch": source,
                    "test_batch": target,
                    "train_n": len(train),
                    "test_n": len(test),
                    "test_normal_n": int(np.sum(data.iloc[test].label3 == "normal")),
                    "test_osteopenia_n": int(np.sum(data.iloc[test].label3 == "osteopenia")),
                    "test_osteoporosis_n": int(np.sum(data.iloc[test].label3 == "osteoporosis")),
                    "auroc": value,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": valid,
                    "selected_C": search.best_params_["clf__C"],
                }
            )
            predictions.extend(
                {
                    "analysis": "cross_batch",
                    "model": name,
                    "train_batch": source,
                    "test_batch": target,
                    "image_id": data.iloc[position].image_id,
                    "label_bin": int(y[position]),
                    "probability_low_bmd": float(probability[i]),
                }
                for i, position in enumerate(test)
            )
            print(f"Cross-batch {name}: {source} -> {target} complete", flush=True)
    for batch in ("JPEG", "jpg"):
        subset = np.flatnonzero(data.batch.to_numpy() == batch)
        for name, _ in MODELS:
            probability = np.array(
                [[lookup[(name, repeat, data.iloc[i].image_id)] for i in subset] for repeat in range(3)]
            )
            value, ci, valid = bootstrap_metric(
                y[subset], probability, auc, cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
            )
            rows.append(
                {
                    "analysis": "within_batch_OOF",
                    "model": name,
                    "train_batch": "mixed outer-train",
                    "test_batch": batch,
                    "train_n": "varies",
                    "test_n": len(subset),
                    "test_normal_n": int(np.sum(data.iloc[subset].label3 == "normal")),
                    "test_osteopenia_n": int(np.sum(data.iloc[subset].label3 == "osteopenia")),
                    "test_osteoporosis_n": int(np.sum(data.iloc[subset].label3 == "osteoporosis")),
                    "auroc": value,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": valid,
                    "selected_C": "inner CV per outer fold",
                }
            )
    write_csv(REPORTS / "batch_sensitivity.csv", rows, meta)
    write_csv(REPORTS / "batch_sensitivity_predictions.csv", predictions, meta)
    write_json(
        REPORTS / "batch_sensitivity_summary.json",
        {
            "cross_batch": "Train on one entire batch, test on the other; C tuned within source batch.",
            "within_batch": (
                "Subgroup AUROC from the frozen mixed-batch outer-fold predictions; "
                "training folds include both batches."
            ),
            "uncertainty": "2000 bootstrap resamples of test-batch images",
        },
        meta,
    )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
