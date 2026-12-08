"""Publish the baseline report, plots, and Experiment_Log CSV from saved results."""
# ruff: noqa: E501  # Long Markdown prose is kept as readable sentences.

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "audit" / "D-01" / ".mplcache"))

import matplotlib

matplotlib.use("Agg")
import numpy as np
from common import REPORTS, load
from matplotlib import pyplot as plt
from sklearn.metrics import roc_curve


def read(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return f"{float(value):.3f}" if value not in (None, "", "undefined") else "undefined"


def cell(row, value="mean_over_repeats"):
    if row is None:
        return "—"
    if row[value] in (None, "", "undefined"):
        return "undefined"
    return f"{number(row[value])} [{number(row['ci_low'])}, {number(row['ci_high'])}]"


def markdown_table(headers, rows):
    return (
        "| "
        + " | ".join(headers)
        + " |\n|"
        + "|".join("---" for _ in headers)
        + "|\n"
        + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
    )


def plot_roc(data, binary):
    by = {(r["model"], int(r["repeat"]), r["image_id"]): float(r["probability_low_bmd"]) for r in binary}
    y = data.label_bin.to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, label in (("B0_age", "B0 age"), ("B2_image", "B2 image"), ("B3_image_age", "B3 image + age")):
        score = np.array(
            [np.mean([by[(name, repeat, identifier)] for repeat in range(3)]) for identifier in data.image_id]
        )
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Normal versus low BMD: mean OOF score across repeats",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_baselines.png", dpi=160)
    plt.close(fig)


def plot_z(data, regression):
    by = {(r["model"], int(r["repeat"]), r["image_id"]): float(r["predicted_target"]) for r in regression}
    estimate = np.array(
        [np.mean([by[("R1_z_image", repeat, identifier)] for repeat in range(3)]) for identifier in data.image_id]
    )
    actual = data.z_score.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(actual, estimate, s=22, alpha=0.6)
    low, high = min(actual.min(), estimate.min()), max(actual.max(), estimate.max())
    ax.plot([low, high], [low, high], linestyle="--", color="gray", linewidth=1)
    ax.set(
        xlabel="True Z-score", ylabel="OOF predicted Z-score (mean over repeats)", title="Image-only Z-score regression"
    )
    fig.tight_layout()
    fig.savefig(REPORTS / "z_predicted_vs_true.png", dpi=160)
    plt.close(fig)


def run():
    cfg, data, _, meta = load()
    bin_metrics = read("binary_metrics.csv")
    bin_compare = read("binary_comparisons.csv")
    reg_metrics = read("regression_metrics.csv")
    reg_compare = read("regression_comparisons.csv")
    batch_probe = read("batch_probe.csv")
    batch_sensitivity = read("batch_sensitivity.csv")
    binary_predictions = read("binary_predictions.csv")
    regression_predictions = read("regression_predictions.csv")
    pre = json.loads((REPORTS / "preprocessing_summary.json").read_text(encoding="utf-8"))
    preflight = json.loads((REPORTS / "preflight_summary.json").read_text(encoding="utf-8"))
    feature = json.loads((REPORTS / "feature_summary.json").read_text(encoding="utf-8"))
    plot_roc(data, binary_predictions)
    plot_z(data, regression_predictions)

    b = {(r["model"], r["metric"]): r for r in bin_metrics}
    r = {(row["model"], row["metric"]): row for row in reg_metrics}
    c = {row["comparison"]: row for row in bin_compare}
    impact = c["B3_image_age minus B0_age"]
    cross = {
        (row["model"], row["train_batch"], row["test_batch"]): row
        for row in batch_sensitivity
        if row["analysis"] == "cross_batch"
    }
    weak_direction = cross[("B3_image_age", "JPEG", "jpg")]
    weak_age = cross[("B0_age", "JPEG", "jpg")]
    residual_mae = next(
        row
        for row in reg_compare
        if row["comparison"] == "R2_t_residual_image minus T_residual_training_mean" and row["metric"] == "MAE"
    )
    if float(impact["ci_low"]) > 0:
        conclusion = "The image adds measurable AUROC beyond age in this internal evaluation."
    elif float(impact["ci_high"]) < 0:
        conclusion = "Adding the image lowers AUROC beyond age in this internal evaluation."
    else:
        conclusion = "The image has no clear AUROC gain beyond age in this internal evaluation."
    binary_names = [
        "B0_age",
        "B1_clinical_logistic",
        "B1_clinical_forest",
        "B2_image",
        "B3_image_age",
        "B4_image_clinical",
        "B1_all_non_no_logistic",
        "B1_all_non_no_forest",
        "B1_no_fracture_logistic",
        "B1_no_fracture_forest",
    ]
    binary_table = markdown_table(
        ["Model", "AUROC (95% CI)", "Balanced accuracy", "Sensitivity", "Specificity"],
        [
            (
                name,
                *(cell(b[(name, metric)]) for metric in ("AUROC", "balanced_accuracy", "sensitivity", "specificity")),
            )
            for name in binary_names
        ],
    )
    compare_table = markdown_table(
        ["Paired comparison", "AUROC difference (95% CI)"],
        [(row["comparison"], cell(row, "paired_difference")) for row in bin_compare],
    )
    fracture_messages = []
    for comparison in (
        "B1_all_non_no_logistic minus B1_clinical_logistic",
        "B1_no_fracture_logistic minus B1_clinical_logistic",
        "B1_all_non_no_forest minus B1_clinical_forest",
        "B1_no_fracture_forest minus B1_clinical_forest",
    ):
        row = c[comparison]
        clear = float(row["ci_low"]) > 0 or float(row["ci_high"]) < 0
        fracture_messages.append(
            f"{comparison}: {cell(row, 'paired_difference')} ({'clear AUROC change' if clear else 'no clear AUROC change'})."
        )
    regression_table = markdown_table(
        ["Model", "Spearman (95% CI)", "MAE (95% CI)"],
        [
            (name, cell(r[(name, "Spearman")]), cell(r[(name, "MAE")]))
            for name in (
                "R1_z_image",
                "Z_training_mean",
                "R2_t_residual_image",
                "T_residual_training_mean",
                "R3_t_age",
                "R3_t_image_age",
                "T_training_mean",
            )
        ],
    )
    regression_compare_table = markdown_table(
        ["Paired comparison", "Metric", "Difference (95% CI)"],
        [(row["comparison"], row["metric"], cell(row, "paired_difference")) for row in reg_compare],
    )
    probe_table = markdown_table(
        ["Batch probe", "AUROC (95% CI)"],
        [(row["model"], cell(row, "auroc")) for row in batch_probe],
    )
    batch_table = markdown_table(
        ["Analysis", "Model", "Train", "Test", "Test N / OP / OS", "AUROC (95% CI)"],
        [
            (
                row["analysis"],
                row["model"],
                row["train_batch"],
                row["test_batch"],
                f"{row['test_normal_n']}/{row['test_osteopenia_n']}/{row['test_osteoporosis_n']}",
                cell(row, "auroc"),
            )
            for row in batch_sensitivity
        ],
    )
    class_batch = read("class_batch_counts.csv")
    count_table = markdown_table(
        ["Class", "JPEG", "jpg", "Total"],
        [
            (
                label,
                next(int(row["n"]) for row in class_batch if row["class"] == label and row["batch"] == "JPEG"),
                next(int(row["n"]) for row in class_batch if row["class"] == label and row["batch"] == "jpg"),
                sum(int(row["n"]) for row in class_batch if row["class"] == label),
            )
            for label in ("normal", "osteopenia", "osteoporosis")
        ],
    )
    summary = [
        conclusion,
        f"The paired B3 minus B0 AUROC difference is {cell(impact, 'paired_difference')}.",
        f"B0 age-only AUROC is {cell(b[('B0_age', 'AUROC')])}; B2 image-only is {cell(b[('B2_image', 'AUROC')])}.",
        "The analysis uses 196 images after all 43 exact-duplicate-group files were excluded.",
        "Batch style remains strongly visible after common preprocessing and in ResNet features.",
        f"Training B3 on JPEG and testing jpg gives AUROC {cell(weak_direction, 'auroc')}, versus age-only {cell(weak_age, 'auroc')}.",
        f"Image prediction of age-adjusted T residual has MAE difference {cell(residual_mae, 'paired_difference')} versus the training mean.",
        "All estimates are internal out-of-fold results; no separate locked test set or external validation exists.",
    ]
    report = f"""# E-baselines-v0 · D-01

## 1. Summary

{chr(10).join(summary)}

## 2. Data

The clean [index summary](index_summary.json) and [class-by-batch counts](class_batch_counts.csv) are exact release counts,
not sampling estimates. DEC-12 removes every path in `audit/D-01/exact_duplicates.csv`.

{count_table}

The [fold manifest](fold_manifest.json) fixes 3 repeats of five class-by-batch stratified SHA-group folds,
seeds 42/43/44, in commit `{meta["split_commit"]}`. No separate locked test set was created.
The full mapping of unusual fracture-history values is in [fracture_mapping.csv](fracture_mapping.csv);
the two implausible ages were retained. The [cleaning log](cleaning_log.md) records each rule.

## 3. Preprocessing and batch check

All images were converted to grayscale, black-padded to square, resized bilinearly to 224×224 and scaled to [0,1].
Network input repeats the channel three times and applies ImageNet normalization. The [preflight](preflight_summary.json)
found {preflight["rgb_unequal_images"]} RGB exceptions in the raw release, {pre["rgb_unequal_retained"]} retained after exclusions;
their maximum channel difference was {preflight["max_channel_difference_0_255"]}/255.
The team approved retaining them. [Processed manifest](processed_manifest.csv), [sample sheet](processed_contact_sheet.png).

ResNet-50 V2 average-pool features were extracted once on CPU using torchvision {feature["torchvision"]} and
the SHA-verified ImageNet weights in [feature provenance](feature_summary.json).
The 5-fold batch probes show that common resizing did not remove preparation-batch cues:

{probe_table}

The probes use JPEG versus jpg as the batch outcome. Their [OOF predictions](batch_predictions.csv) and
[confidence intervals](batch_probe.csv) are saved. Batch identifiability alone does not establish disease-label leakage.

## 4. Results

### Binary: normal versus low BMD

Every model uses the 15 frozen outer folds. Logistic C is tuned by inner 3-fold CV over the preregistered grid;
random-forest settings are fixed in [baseline_v0.json](../configs/baseline_v0.json). The threshold is chosen from
inner OOF predictions inside each outer training fold to attain at least 90% observed low-BMD sensitivity.
The table shows means over three repeats with image-level 2,000-resample bootstrap 95% intervals.

{binary_table}

The two fracture sensitivity variants are shown for both B1 learners. [Per-fold thresholds and C values](binary_fold_details.csv),
[OOF predictions](binary_predictions.csv), [all binary metrics](binary_metrics.csv).

{compare_table}

Paired intervals use the same sampled image IDs across the compared models and all repeats.
The primary image-added tests are B3−B0 and B4−B1 logistic; the other rows test fracture coding.
Fracture sensitivity: {" ".join(fracture_messages)}

### Beyond-age regression

R1 predicts Z-score from image features. R2 fits T-score against age within each training fold, then predicts
the remaining T-score residual from images. R3 compares age-only with image-plus-age T-score prediction.
Ridge alpha is tuned by inner 3-fold CV; the R2 age model is refitted inside each inner training split.
Training-mean baselines are included. Spearman is undefined for a constant-mean predictor.

{regression_table}

{regression_compare_table}

[Regression predictions](regression_predictions.csv), [selected alphas](regression_fold_details.csv),
[all regression metrics](regression_metrics.csv).

### Cross-batch and within-batch sensitivity

Cross-batch models train on one entire batch and test on the other; C is tuned within the training batch only.
Within-batch rows are subgroup AUROCs from the frozen mixed-batch OOF predictions, so their training folds contain
both batches. N/OP/OS means normal/osteopenia/osteoporosis test-image counts.

{batch_table}

[Batch sensitivity predictions](batch_sensitivity_predictions.csv) and [full result rows](batch_sensitivity.csv).

## 5. Plots

![ROC curves for B0, B2 and B3](roc_baselines.png)

Curves use each image's mean OOF probability across the three repeats; the table reports mean AUROC over repeats.

![True versus predicted Z-score](z_predicted_vs_true.png)

## 6. Limitations

The dataset is small and imbalanced (27 normal images); the class groups have sharply different age distributions.
Although exact duplicate groups were removed, unverified near duplicates may remain. The two processing batches
are highly distinguishable, and a learned image feature can therefore encode source style. QUS acquisition site,
device and protocol remain unknown. T-score-derived labels on knee radiographs do not establish a clinical diagnosis.
No independent site, temporal cohort or locked external test was evaluated. Bootstrap intervals reflect image sampling
conditional on these fixed folds and labels; they do not measure external generalization.

## 7. Open questions

Can the team obtain an independent cohort with age and batch balance, QUS device/site metadata, and acquisition dates?
Can a clinician validate the target definition and the unresolved near-duplicate review list before clinical claims?
What licence terms govern redistribution of the images and derived features?

Run context: Git `{meta["git_commit"]}`; split commit `{meta["split_commit"]}`;
configuration SHA-256 `{meta["config_sha256"]}`; Python {meta["python"]}, NumPy {meta["numpy"]},
pandas {meta["pandas"]}, SciPy {meta["scipy"]}, scikit-learn {meta["sklearn"]},
openpyxl {meta["openpyxl"]}, Pillow {meta["pillow"]}, PyTorch {meta["torch"]},
torchvision {meta["torchvision"]}.

Reproduce from the repository root in the configured Python environment with the frozen raw release and verified
ResNet weights available: `python scripts/baselines/run_all.py`. The command verifies the committed fold hash; it does
not regenerate or retune the folds. Patient-level predictions, processed arrays and plot PNGs are generated locally
and excluded from Git.
"""
    (REPORTS / "E-baselines-v0.md").write_text(report, encoding="utf-8")

    today = "2026-12-08"
    columns = (
        "Exp ID",
        "Date",
        "Field (F2)",
        "Hypothesis",
        "Question",
        "Dataset ID (D-01)",
        "Split ID (folds.csv commit)",
        "Model / config",
        "Seeds",
        "Git commit",
        "Metric ID",
        "Result",
        "95% CI",
        "Locked test touched? (No)",
        "Run link",
        "Notes",
    )
    output = []
    model_rows = [
        (name, "AUROC", b[(name, "AUROC")], "Does the image add information beyond age?") for name in binary_names
    ]
    model_rows += [
        (name, "MAE", r[(name, "MAE")], "Do images predict an age-adjusted bone-density score?")
        for name in (
            "R1_z_image",
            "R2_t_residual_image",
            "R3_t_age",
            "R3_t_image_age",
            "Z_training_mean",
            "T_residual_training_mean",
            "T_training_mean",
        )
    ]
    model_rows += [
        (row["model"], "AUROC", row, "Does batch remain detectable after preprocessing?") for row in batch_probe
    ]
    for i, (name, metric, result, question) in enumerate(model_rows, 3):
        value_key = "auroc" if name in {row["model"] for row in batch_probe} else "mean_over_repeats"
        values = (
            f"E-{i:03}",
            today,
            "F2",
            "Image adds predictive information beyond age",
            question,
            "D-01",
            meta["split_commit"],
            name + " / configs/baseline_v0.json",
            "42,43,44",
            meta["git_commit"],
            metric,
            number(result[value_key]),
            f"[{number(result['ci_low'])}, {number(result['ci_high'])}]",
            "No",
            "reports/E-baselines-v0.md",
            "Internal CV; see detailed result CSVs",
        )
        row = dict(zip(columns, values, strict=True))
        row["Notes"] += (
            f"; Python {meta['python']}; NumPy {meta['numpy']}; pandas {meta['pandas']}; "
            f"SciPy {meta['scipy']}; scikit-learn {meta['sklearn']}; "
            f"openpyxl {meta['openpyxl']}; Pillow {meta['pillow']}; "
            f"PyTorch {meta['torch']}; torchvision {meta['torchvision']}"
        )
        output.append(row)
    with (REPORTS / "experiment_log_rows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    return {"conclusion": conclusion, "experiments": len(output), **meta}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
