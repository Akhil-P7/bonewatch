"""Run frozen nested-CV binary baselines and paired image-added comparisons."""

import json
import time

import numpy as np
from common import (
    REPORTS,
    auc,
    balanced_accuracy,
    bootstrap_metric,
    classifier,
    interval,
    load,
    outer_splits,
    sensitivity,
    specificity,
    threshold_at_sensitivity,
    write_csv,
    write_json,
)
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict

SPECS = [
    ("B0_age", "B0", "logistic", "base"),
    ("B1_clinical_logistic", "B1", "logistic", "base"),
    ("B1_clinical_forest", "B1", "forest", "base"),
    ("B2_image", "B2", "logistic", "base"),
    ("B3_image_age", "B3", "logistic", "base"),
    ("B4_image_clinical", "B4", "logistic", "base"),
    ("B1_all_non_no_logistic", "B1", "logistic", "all_non_no_is_one"),
    ("B1_all_non_no_forest", "B1", "forest", "all_non_no_is_one"),
    ("B1_no_fracture_logistic", "B1", "logistic", "drop_fracture_fields"),
    ("B1_no_fracture_forest", "B1", "forest", "drop_fracture_fields"),
]


def paired_bootstrap(y, left, right, n, seed):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        chosen = rng.integers(0, len(y), len(y))
        if len(np.unique(y[chosen])) < 2:
            continue
        diffs.append(
            float(
                np.mean(
                    [auc(y[chosen], left[r, chosen]) - auc(y[chosen], right[r, chosen]) for r in range(left.shape[0])]
                )
            )
        )
    point = float(np.mean([auc(y, left[r]) - auc(y, right[r]) for r in range(left.shape[0])]))
    return point, interval(diffs), len(diffs)


def run():
    cfg, data, folds, meta = load()
    y = data.label_bin.to_numpy(dtype=int)
    class_batch = (data.label3 + "|" + data.batch).to_numpy()
    groups = data.sha256.to_numpy()
    predictions = []
    fold_details = []
    metric_rows = []
    probabilities = {}
    decisions = {}
    started = time.monotonic()
    for name, model_name, learner, variant in SPECS:
        print(f"Fitting {name}...", flush=True)
        features = data.copy(deep=False)
        if variant == "all_non_no_is_one":
            features = data.copy()
            features["fracture_any"] = (features.fracture_raw.str.strip().str.lower() != "no").astype(float)
            features["fracture_unknown"] = 0
        oof = np.full((3, len(data)), np.nan)
        predicted = np.full((3, len(data)), -1)
        for repeat, fold, train, test in outer_splits(data, folds):
            seed = cfg["seeds"][repeat]
            base = classifier(cfg, model_name, learner, variant, seed=seed)
            x_train, x_test = features.iloc[train], features.iloc[test]
            y_train = y[train]
            inner = StratifiedGroupKFold(n_splits=cfg["inner_folds"], shuffle=True, random_state=seed * 10 + fold)
            inner_splits = list(inner.split(x_train, class_batch[train], groups[train]))
            if learner == "logistic":
                search = GridSearchCV(
                    base,
                    {"clf__C": cfg["logistic_C_grid"]},
                    scoring="roc_auc",
                    cv=inner_splits,
                    n_jobs=1,
                    refit=True,
                    error_score="raise",
                )
                search.fit(x_train, y_train)
                fitted = search.best_estimator_
                selected_c = search.best_params_["clf__C"]
                inner_auc = float(search.best_score_)
            else:
                fitted = clone(base).fit(x_train, y_train)
                selected_c = "fixed RF"
                inner_auc = ""
            # The decision threshold uses only held-out predictions within the outer training fold.
            inner_oof = cross_val_predict(
                clone(fitted), x_train, y_train, cv=inner_splits, method="predict_proba", n_jobs=1
            )[:, 1]
            threshold = threshold_at_sensitivity(y_train, inner_oof, cfg["target_train_sensitivity"])
            test_probability = fitted.predict_proba(x_test)[:, 1]
            test_decision = (test_probability >= threshold).astype(int)
            oof[repeat, test] = test_probability
            predicted[repeat, test] = test_decision
            fold_details.append(
                {
                    "model": name,
                    "repeat": repeat,
                    "seed": seed,
                    "fold": fold,
                    "train_n": len(train),
                    "test_n": len(test),
                    "test_normal_n": int(np.sum(y[test] == 0)),
                    "test_low_bmd_n": int(np.sum(y[test] == 1)),
                    "selected_C": selected_c,
                    "inner_auroc": inner_auc,
                    "threshold_for_90pct_training_sensitivity": threshold,
                    "outer_test_auroc": auc(y[test], test_probability),
                }
            )
            predictions.extend(
                {
                    "model": name,
                    "image_id": data.iloc[i].image_id,
                    "repeat": repeat,
                    "fold": fold,
                    "label_bin": int(y[i]),
                    "batch": data.iloc[i].batch,
                    "probability_low_bmd": float(test_probability[j]),
                    "training_selected_threshold": threshold,
                    "decision_low_bmd": int(test_decision[j]),
                }
                for j, i in enumerate(test)
            )
        if not np.isfinite(oof).all() or np.any(predicted < 0):
            raise RuntimeError(f"Incomplete OOF predictions for {name}")
        probabilities[name] = oof
        decisions[name] = predicted
        for metric, scores, scorer in (
            ("AUROC", oof, auc),
            ("balanced_accuracy", predicted, balanced_accuracy),
            ("sensitivity", predicted, sensitivity),
            ("specificity", predicted, specificity),
        ):
            value, ci, valid = bootstrap_metric(y, scores, scorer, cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
            metric_rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "mean_over_repeats": value,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": valid,
                    "n_images": len(y),
                    "normal_n": int(np.sum(y == 0)),
                    "low_bmd_n": int(np.sum(y == 1)),
                }
            )
        print(f"  {name} done in {(time.monotonic() - started) / 60:.1f} min", flush=True)
        if time.monotonic() - started > 3600:
            raise RuntimeError("Binary model compute exceeded the 1-hour limit")
    comparisons = []
    for left, right in (
        ("B3_image_age", "B0_age"),
        ("B4_image_clinical", "B1_clinical_logistic"),
        ("B1_all_non_no_logistic", "B1_clinical_logistic"),
        ("B1_no_fracture_logistic", "B1_clinical_logistic"),
        ("B1_all_non_no_forest", "B1_clinical_forest"),
        ("B1_no_fracture_forest", "B1_clinical_forest"),
    ):
        value, ci, valid = paired_bootstrap(
            y, probabilities[left], probabilities[right], cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
        )
        comparisons.append(
            {
                "comparison": f"{left} minus {right}",
                "metric": "AUROC",
                "paired_difference": value,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "bootstrap_valid": valid,
                "n_images": len(y),
            }
        )
    write_csv(REPORTS / "binary_predictions.csv", predictions, meta)
    write_csv(REPORTS / "binary_fold_details.csv", fold_details, meta)
    write_csv(REPORTS / "binary_metrics.csv", metric_rows, meta)
    write_csv(REPORTS / "binary_comparisons.csv", comparisons, meta)
    write_json(
        REPORTS / "binary_summary.json",
        {
            "models": [name for name, *_ in SPECS],
            "outer_folds": 15,
            "threshold_selection": (
                "inner OOF predictions in each outer training fold; largest positive-score "
                "threshold giving >=90% observed sensitivity"
            ),
            "uncertainty": (
                "2000 image-level bootstrap samples; identical resampled indices across repeats and paired models"
            ),
            "seconds": time.monotonic() - started,
        },
        meta,
    )
    return metric_rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
