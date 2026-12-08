"""Evaluate Z-score, age-residual T-score, and T-score regression beyond age."""

import json
import time

import numpy as np
from common import REPORTS, interval, load, mae, outer_splits, ridge_pipeline, spearman, write_csv, write_json
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

MODELS = (
    "R1_z_image",
    "R2_t_residual_image",
    "R3_t_age",
    "R3_t_image_age",
    "Z_training_mean",
    "T_residual_training_mean",
    "T_training_mean",
)


def regression_bootstrap(truth, prediction, scorer, n, seed):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        chosen = rng.integers(0, truth.shape[1], truth.shape[1])
        scores = [scorer(truth[r, chosen], prediction[r, chosen]) for r in range(truth.shape[0])]
        if all(np.isfinite(v) for v in scores):
            values.append(float(np.mean(scores)))
    points = [scorer(truth[r], prediction[r]) for r in range(truth.shape[0])]
    point = float(np.mean(points)) if all(np.isfinite(v) for v in points) else None
    return point, interval(values), len(values)


def paired_bootstrap(truth, left, right, scorer, n, seed):
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n):
        chosen = rng.integers(0, truth.shape[1], truth.shape[1])
        score = [
            scorer(truth[r, chosen], left[r, chosen]) - scorer(truth[r, chosen], right[r, chosen])
            for r in range(truth.shape[0])
        ]
        if all(np.isfinite(v) for v in score):
            differences.append(float(np.mean(score)))
    point = float(np.mean([scorer(truth[r], left[r]) - scorer(truth[r], right[r]) for r in range(truth.shape[0])]))
    return point, interval(differences), len(differences)


def run():
    cfg, data, folds, meta = load()
    t = data.t_score.to_numpy(dtype=float)
    z = data.z_score.to_numpy(dtype=float)
    ages = data.age.to_numpy(dtype=float).reshape(-1, 1)
    class_batch = (data.label3 + "|" + data.batch).to_numpy()
    groups = data.sha256.to_numpy()
    truth = {model: np.full((3, len(data)), np.nan) for model in MODELS}
    predicted = {model: np.full((3, len(data)), np.nan) for model in MODELS}
    details = []
    started = time.monotonic()
    for repeat, fold, train, test in outer_splits(data, folds):
        seed = cfg["seeds"][repeat]
        x_train, x_test = data.iloc[train], data.iloc[test]
        inner = StratifiedGroupKFold(n_splits=cfg["inner_folds"], shuffle=True, random_state=seed * 10 + fold)
        inner_splits = list(inner.split(x_train, class_batch[train], groups[train]))
        age_model = LinearRegression().fit(ages[train], t[train])
        residual_train = t[train] - age_model.predict(ages[train])
        residual_test = t[test] - age_model.predict(ages[test])

        z_search = GridSearchCV(
            ridge_pipeline(cfg, "B2"),
            {"ridge__alpha": cfg["ridge_alpha_grid"]},
            cv=inner_splits,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        z_search.fit(x_train, z[train])
        z_prediction = z_search.predict(x_test)

        residual_scores = []
        for alpha in cfg["ridge_alpha_grid"]:
            errors = []
            for inner_train, inner_valid in inner_splits:
                inner_age = LinearRegression().fit(ages[train][inner_train], t[train][inner_train])
                inner_residual = t[train][inner_train] - inner_age.predict(ages[train][inner_train])
                valid_residual = t[train][inner_valid] - inner_age.predict(ages[train][inner_valid])
                fit = ridge_pipeline(cfg, "B2", alpha).fit(x_train.iloc[inner_train], inner_residual)
                errors.append(mae(valid_residual, fit.predict(x_train.iloc[inner_valid])))
            residual_scores.append(float(np.mean(errors)))
        residual_alpha = cfg["ridge_alpha_grid"][int(np.argmin(residual_scores))]
        residual_model = ridge_pipeline(cfg, "B2", residual_alpha).fit(x_train, residual_train)
        residual_prediction = residual_model.predict(x_test)

        t_search = GridSearchCV(
            ridge_pipeline(cfg, "B3"),
            {"ridge__alpha": cfg["ridge_alpha_grid"]},
            cv=inner_splits,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        t_search.fit(x_train, t[train])
        t_prediction = t_search.predict(x_test)

        values = {
            "R1_z_image": (z[test], z_prediction),
            "R2_t_residual_image": (residual_test, residual_prediction),
            "R3_t_age": (t[test], age_model.predict(ages[test])),
            "R3_t_image_age": (t[test], t_prediction),
            "Z_training_mean": (z[test], np.full(len(test), np.mean(z[train]))),
            "T_residual_training_mean": (residual_test, np.full(len(test), np.mean(residual_train))),
            "T_training_mean": (t[test], np.full(len(test), np.mean(t[train]))),
        }
        for model, (actual, estimate) in values.items():
            truth[model][repeat, test] = actual
            predicted[model][repeat, test] = estimate
        details.append(
            {
                "repeat": repeat,
                "seed": seed,
                "fold": fold,
                "train_n": len(train),
                "test_n": len(test),
                "z_ridge_alpha": z_search.best_params_["ridge__alpha"],
                "residual_ridge_alpha": residual_alpha,
                "t_image_age_ridge_alpha": t_search.best_params_["ridge__alpha"],
                "residual_inner_mae": min(residual_scores),
            }
        )
        print(
            f"Regression repeat {repeat}, fold {fold} complete; elapsed {(time.monotonic() - started) / 60:.1f} min",
            flush=True,
        )
        if time.monotonic() - started > 3600:
            raise RuntimeError("Regression compute exceeded the 1-hour limit")
    rows = []
    predictions = []
    for model in MODELS:
        if not np.isfinite(truth[model]).all() or not np.isfinite(predicted[model]).all():
            raise RuntimeError(f"Incomplete regression OOF predictions: {model}")
        for metric, scorer in (("Spearman", spearman), ("MAE", mae)):
            if model.endswith("training_mean") and metric == "Spearman":
                value, ci, valid = None, [None, None], 0
            else:
                value, ci, valid = regression_bootstrap(
                    truth[model], predicted[model], scorer, cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
                )
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean_over_repeats": value if value is not None else "undefined",
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": valid,
                    "n_images": len(data),
                    "target": "Z" if model.startswith(("R1", "Z_")) else ("T residual" if "residual" in model else "T"),
                }
            )
        predictions.extend(
            {
                "model": model,
                "repeat": repeat,
                "image_id": data.iloc[i].image_id,
                "actual_target": float(truth[model][repeat, i]),
                "predicted_target": float(predicted[model][repeat, i]),
            }
            for repeat in range(3)
            for i in range(len(data))
        )
    comparisons = []
    for left, right in (
        ("R1_z_image", "Z_training_mean"),
        ("R2_t_residual_image", "T_residual_training_mean"),
        ("R3_t_image_age", "R3_t_age"),
        ("R3_t_age", "T_training_mean"),
    ):
        metrics = (("MAE", mae),) if right.endswith("training_mean") else (("Spearman", spearman), ("MAE", mae))
        for metric, scorer in metrics:
            value, ci, valid = paired_bootstrap(
                truth[left],
                predicted[left],
                predicted[right],
                scorer,
                cfg["bootstrap_resamples"],
                cfg["bootstrap_seed"],
            )
            comparisons.append(
                {
                    "comparison": f"{left} minus {right}",
                    "metric": metric,
                    "paired_difference": value,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "bootstrap_valid": valid,
                    "n_images": len(data),
                }
            )
    write_csv(REPORTS / "regression_metrics.csv", rows, meta)
    write_csv(REPORTS / "regression_predictions.csv", predictions, meta)
    write_csv(REPORTS / "regression_fold_details.csv", details, meta)
    write_csv(REPORTS / "regression_comparisons.csv", comparisons, meta)
    write_json(
        REPORTS / "regression_summary.json",
        {
            "models": MODELS,
            "outer_folds": 15,
            "R2_definition": (
                "Within each outer training fold fit T ~ age, then predict its residual from image features. "
                "Inner alpha tuning refits T ~ age inside each inner training split."
            ),
            "uncertainty": "2000 image-level bootstrap samples, paired across repeats/models",
            "seconds": time.monotonic() - started,
        },
        meta,
    )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
