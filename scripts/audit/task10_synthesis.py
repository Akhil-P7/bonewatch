"""Assemble the completed audit, workbook exports and an illustrative group-safe split."""
# ruff: noqa: E501  # Report prose and workbook result strings are intentionally long.

import csv
import json
import math
from collections import Counter

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from task04_class_counts import CLASSES, OUT, write_csv

AUDIT_DATE = "2026-12-08"


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def evidence(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def split_simulation():
    images = read("image_stats.csv")
    y = np.array([CLASSES.index(r["folder_label"]) for r in images])
    groups = np.array([r["sha256"] for r in images])
    target = np.array([round(sum(y == i) * 0.2) for i in range(3)])
    target_total = round(len(images) * 0.2)
    selection = None
    # Search deterministic candidate group splits for a near-20% class mix.
    splitter = GroupShuffleSplit(n_splits=5000, test_size=0.2, random_state=42)
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        counts = np.bincount(y[test], minlength=3)
        score = (sum(abs(counts - target)), abs(len(test) - target_total), tuple(abs(counts - target)))
        if selection is None or score < selection[0]:
            selection = (score, train, test, counts)
            if score[0] == 0 and score[1] == 0:
                break
    _, train, test, counts = selection
    test_set = set(test)
    output = [
        {
            "relative_path": r["relative_path"],
            "participant_id": r["participant_id"],
            "sha256": r["sha256"],
            "class": r["folder_label"],
            "illustrative_role": "test" if i in test_set else "development",
        }
        for i, r in enumerate(images)
    ]
    write_csv("illustrative_split.csv", tuple(output[0]), output)
    auc = 0.8
    n0 = int(counts[0])
    n1 = int(counts[1] + counts[2])
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n0 * n1))
    result = {
        "method": "Illustrative GroupShuffleSplit candidate search, seed 42, exact SHA-256 groups, 20% of groups; minimized class-count error across up to 5000 candidates. Not a locked test selection.",
        "image_counts": dict(Counter(r["folder_label"] for r in images)),
        "target_rounded_test_counts": dict(zip(CLASSES, map(int, target), strict=True)),
        "illustrative_test_counts": dict(zip(CLASSES, map(int, counts), strict=True)),
        "illustrative_test_images": len(test),
        "development_images": len(train),
        "test_unique_sha_groups": len({groups[i] for i in test}),
        "development_unique_sha_groups": len({groups[i] for i in train}),
        "cross_split_sha_groups": len({groups[i] for i in test} & {groups[i] for i in train}),
        "precision": {
            "assumed_auroc": auc,
            "normal_n": n0,
            "low_bmd_n": n1,
            "hanley_mcneil_standard_error": se,
            "normal_approximation_95_interval": [max(0, auc - 1.96 * se), min(1, auc + 1.96 * se)],
            "note": "Illustrative precision only; assumes independent correctly labeled cases, which the observed duplicate conflicts challenge.",
        },
    }
    (OUT / "split_precision.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run():
    split = split_simulation()
    metadata = evidence("metadata_summary.json")
    image = evidence("shortcut_probe.json")
    kind = evidence("image_type_summary.json")
    dup = evidence("duplicate_summary.json")
    integ = evidence("integrity.json")
    old = read("workbook_rows.csv")
    checks = [
        (r["Check"], r["Result"], r["Evidence (file / notebook link)"].replace("audit/D-01/", ""), r["Status"])
        for r in old[:6]
    ]
    checks[1] = (
        checks[1][0],
        "Workbook formula: T <= -2.5 osteoporosis; -2.5 < T <= -1 osteopenia; T > -1 normal. QUS site, operator and model NOT FOUND.",
        checks[1][2],
        checks[1][3],
    )
    checks += [
        (
            "Image quality and shortcuts",
            f"Image-statistics AUROC: logistic {image['probe_results']['image_stats_logistic']['mean_fold_auroc']:.3f}, forest {image['probe_results']['image_stats_random_forest']['mean_fold_auroc']:.3f}; age-only {image['probe_results']['age_only_logistic']['mean_fold_auroc']:.3f}. Batch predicted from statistics at AUROC {image['probe_results']['batch_from_image_stats_logistic']['mean_fold_auroc']:.3f}; 63 .JPEG all 1024x1024 RGB vs 176 larger .jpg.",
            "shortcut_probe.txt",
            "Problem found",
        ),
        (
            "T-scores and tabular fields",
            f"{metadata['participant_rows']} records, {metadata['missing_t_scores']} missing T-scores, {metadata['recorded_vs_workbook_rule_mismatches']} mismatches to workbook rule and {metadata['recorded_vs_prompt_who_mismatches']} to prompt cutoffs. Workbook-only ID N37. Age differs markedly by class.",
            "metadata_summary.json",
            "Done",
        ),
        (
            "Image type",
            f"All {kind['images']} files decode as 8-bit JPEG; 0 DICOM. Resolution {kind['width_min']}–{kind['width_max']} wide x {kind['height_min']}–{kind['height_max']} high. 90 sampled images appear frontal knee radiographs; laterality varies.",
            "image_type_summary.json",
            "Done",
        ),
    ]
    columns = (
        "Audit ID",
        "Dataset",
        "Check #",
        "Check",
        "Result",
        "Evidence (file / notebook link)",
        "Status",
        "Owner",
        "Date",
    )
    write_csv(
        "workbook_rows.csv",
        columns,
        [
            dict(
                zip(
                    columns,
                    (f"AU-{i:02}", "D-01", i, name, result, "audit/D-01/" + file, status, "", AUDIT_DATE),
                    strict=True,
                )
            )
            for i, (name, result, file, status) in enumerate(checks, 1)
        ],
    )
    registry = {
        "Size (as reported)": "239 images; 240 participant records",
        "Patient IDs?": "Yes, class-prefixed workbook IDs; exact images appear under different IDs",
        "Licence / access": "Public download; CC BY 4.0 on page; research-only restriction in README; clarify",
        "Local path / version / hash": f"data/raw/; V2; manifest SHA-256 {integ['sha256_of_manifest']}",
        "Audit status": "AU-01 through AU-09 complete; open human decisions and source questions",
        "Notes": "See audit/D-01/audit_report.md; do not change Verdict automatically",
    }
    write_csv("registry_update.csv", tuple(registry), [registry])
    table = "\n".join(
        f"| AU-{i:02} | {name} | {result} | [{file}]({file}) | {status} |"
        for i, (name, result, file, status) in enumerate(checks, 1)
    )
    ext = image["extension_counts"]
    probe = image["probe_results"]
    counts = split["illustrative_test_counts"]
    precision = split["precision"]
    report = f"""# D-01 dataset audit · AU-01 to AU-09

## 1. Summary

The frozen release has 239 knee radiograph JPEGs and 240 workbook participant records; N37 has no image.
All image filenames link to workbook IDs and recorded diagnoses agree with folder labels and T-score rules.
Eight byte-identical cross-label pairs remain unresolved; no images or labels were excluded or changed.
The 63 `.JPEG` files and 176 `.jpg` files have distinctly different dimensions and processing, yet both contain all classes.
Age alone predicts normal versus low BMD with mean 5-fold AUROC {probe["age_only_logistic"]["mean_fold_auroc"]:.3f}; this is a major cohort confound.
The licensed-use conflict and QUS acquisition site/device still require human clarification.

## 2. Dataset identity

Wani & Arora, Knee X-ray Osteoporosis Database, local V2, DOI 10.17632/fxjm8fb6mw.2.
The [source record](source.md) and bundled `data/raw/README.txt` disagree on use terms.
The [manifest](manifest.csv) freezes {integ["files_rehashed"]} files; [raw integrity](integrity.json) found {len(integ["differences"])} differences.

## 3. Audit results

| Audit ID | Check | Result | Evidence file | Status |
|---|---|---|---|---|
{table}

### AU-07: Image quality, age and the extension batches

[Per-image measurements](image_stats.csv) and [class summaries](image_stats_by_class.csv) include dimensions, aspect ratio,
JPEG mode, bit depth, bytes, grayscale mean/SD and near-black border fraction. The border is the outer 5% of each image,
with near-black defined as intensity <= 16/255. The [30-per-class contact sheets](contact_sheet_index.csv) and
[visual notes](visual_review.md) show variable framing, markers, burned-in text and borders across all classes.
No class-exclusive visual artifact was established by this sample.

The [5-fold shortcut probe](shortcut_probe.txt) used stratified SHA-grouped folds (seed 42; exact duplicate pixels stay in
one fold). The logistic and random-forest image-statistics mean AUROCs are
{probe["image_stats_logistic"]["mean_fold_auroc"]:.3f} and {probe["image_stats_random_forest"]["mean_fold_auroc"]:.3f}; neither exceeds the prompt's 0.65 flag.
The separate **age-only** logistic probe yields {probe["age_only_logistic"]["mean_fold_auroc"]:.3f} AUROC.
Class median ages in the [demographic table](demographics_by_class.csv) are 35, 50 and 65 years, respectively.
This does not prove an image model uses age, but older appearance and age-correlated disease can confound evaluation.

The [batch comparison](image_stats_by_extension.csv) shows all {ext[".JPEG"]} `.JPEG` files are 1024x1024 RGB;
the {ext[".jpg"]} `.jpg` files are larger (width {min(int(r["width"]) for r in read("image_stats.csv") if r["extension"] == ".jpg")}–{max(int(r["width"]) for r in read("image_stats.csv") if r["extension"] == ".jpg")}) and include grayscale images.
Image statistics predict the extension batch with mean AUROC {probe["batch_from_image_stats_logistic"]["mean_fold_auroc"]:.3f}
for both probe models. The [batch class counts](batch_class_counts.csv) are `.JPEG` 12/44/7 and `.jpg` 24/110/42
(normal/osteopenia/osteoporosis). Extension alone is a weak/unstable normal-vs-low-BMD signal
(logistic mean AUROC {probe["extension_only_logistic"]["mean_fold_auroc"]:.3f}).
The [workbook entry cross-tab](batch_provenance.csv) is exact: all `.JPEG` images map to literal diagnosis cells and all
`.jpg` images to formula cells. This supports distinct processing/workbook-entry batches, **not** collection dates:
no EXIF acquisition date was found. A model can identify batch style, even if these coarse statistics did not predict
diagnosis above 0.65 in the pooled release. Check performance within each batch and on a genuinely independent source
before interpreting clinical performance.

### AU-08 and AU-09 detail

The [profile](metadata_profile.csv) covers all 28 workbook columns with missing counts, type and range or category
frequencies. All 240 participants have numeric T-scores; [row-level checks](tscore_label_check.csv) show 0 recorded
diagnosis mismatches under either the workbook formula or the supplied cutoff convention. No score is exactly -1.0;
four are exactly -2.5. The workbook and supplied convention differ at -1.0. The [linkage check](metadata_summary.json)
finds N37 as the sole workbook-only ID, with no duplicate ID or multiple images per ID. Age and sex by class appear in
[demographics_by_class.csv](demographics_by_class.csv).

[Image-type counts](image_type_summary.json): all 239 files decode as JPEG, 134 RGB and 105 grayscale, at 8 bits per
channel. No DICOM files or acquisition dates are present. The bundled README calls them knee X-rays; the 90-file visual
sample is consistent with frontal radiographs. Side markers vary and laterality cannot be assigned to every file.
Original acquisition format and QUS measurement location remain NOT FOUND.

## 4. Findings that need a Decision_Log entry

- **AU-04:** The missing image for N37 changes the denominator: 36/154/49 image files versus 37/154/49 workbook rows.
- **AU-06:** {dup["exact_cross_label_pairs"]} byte-identical pairs in {dup["exact_cross_label_groups"]} groups have conflicting labels.
  Resolve them before final label selection or evaluation; do not silently remove them.
- **AU-07:** Age-only AUROC {probe["age_only_logistic"]["mean_fold_auroc"]:.3f} and the perfectly separable extension batches
  require age and batch sensitivity analyses. The extension groups also align exactly with literal versus formula
  diagnosis entry. Different acquisition dates are an unverified hypothesis.

## 5. Options for DEC-01, DEC-02 and DEC-03

- **DEC-02 label scheme:** Three recorded classes and numeric T-scores exist for all matched images, so three-class,
  binary normal-vs-low-BMD and T-score regression targets are technically constructible. The 36-image normal class,
  exact cross-label duplicates, unknown QUS measurement site and unverified literal-diagnosis rule limit each choice.
- **DEC-03 split:** Participant IDs map one-to-one to images but do not protect against identical images under different
  IDs. Group by exact SHA at minimum, then review near-duplicate candidates before choosing broader clusters.
  An [illustrative 20% group-safe split](illustrative_split.csv) has {counts["normal"]}/{counts["osteopenia"]}/{counts["osteoporosis"]}
  test images (normal/osteopenia/osteoporosis), {split["illustrative_test_images"]} total and 0 cross-split exact SHA groups.
  It is a simulation, not a locked test set. At AUROC 0.80, Hanley–McNeil SE is
  {precision["hanley_mcneil_standard_error"]:.3f}; the approximate 95% interval is
  {precision["normal_approximation_95_interval"][0]:.3f}–{precision["normal_approximation_95_interval"][1]:.3f},
  assuming independent correctly labeled cases ([calculation](split_precision.json)).
- **DEC-01 operating threshold:** A binary classifier would need an application-specific probability threshold,
  chosen on development data. T-score regression could use numeric cutoffs, but the -1.0 boundary and QUS protocol
  need confirmation. The audit does not select a threshold.

## 6. Open questions for the team

Can the depositor reconcile identical images with conflicting diagnoses and provide N37's image? Which licence terms
govern redistribution? What QUS device, site, operator and protocol generated the T-scores? Were the two extension
batches collected at different times or merely exported differently? Are acquisition dates and source DICOMs available?

## 7. Limitations

The shortcut probes use simple image summaries, not learned pixels; their fold AUROCs are descriptive on a small,
imbalanced, internally duplicated release. The batch separability is obvious from dimensions and does not by itself
establish label leakage. Contact-sheet review does not determine every image's view or laterality. The broad near-duplicate
screen produces candidate pairs, not verified patient matches. No label source was chosen and no image excluded.
"""
    (OUT / "audit_report.md").write_text(report, encoding="utf-8")
    return split


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
