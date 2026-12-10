"""Synthesize audit evidence, preserving explicit uncertainty and human review status."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
from adjudication import VERDICT, images
from common import OUT, PROC
from scipy.stats import chi2_contingency
from task02_labels import clinical

DATE = "2026-12-10"


def run():
    df = images()
    workbook = clinical()
    kept = df.loc[~df.drop_for_training]
    cohort = pd.read_csv(OUT / "linkage_report.csv").set_index("patient_id")
    views = pd.crosstab(kept.patient_id, kept.view).reindex(cohort.index, fill_value=0)
    views["all_AP"] = df.view.eq("AP").groupby(df.patient_id).sum().reindex(views.index, fill_value=0)
    views["all_lateral"] = df.view.eq("lateral").groupby(df.patient_id).sum().reindex(views.index, fill_value=0)
    views["category"] = np.select(
        [views.AP.eq(1) & views.lateral.eq(1), views.AP.eq(1), views.lateral.eq(1)],
        ["both", "AP only", "lateral only"],
        default="no image",
    )
    views.insert(0, "dataset", "D-10")
    views.to_csv(OUT / "adjudicated_views_per_patient.csv")
    val = pd.read_csv(OUT / "shortcut_probes.csv").set_index("probe")

    def auc(k):
        r = val.loc[k]
        return f"{r.auroc:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"

    # One label-blind observation per imaged patient for sensitivity to paired views.
    first = df.groupby("patient_id").agg(
        label=("label", "first"), station_code=("station_code", lambda s: s.mode().sort_values().iloc[0])
    )
    table = pd.crosstab(first.station_code, first.label)
    chi, p_station, dof, _ = chi2_contingency(table)
    table.columns = ["normal", "osteopenia", "osteoporosis"]
    table.insert(0, "dataset", "D-10")
    table.assign(chi_square=chi, p_value=p_station, df=dof).to_csv(OUT / "station_by_patient.csv")
    pos = int(first.label.gt(0).sum())
    neg = len(first) - pos
    a = 0.8
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = np.sqrt((a * (1 - a) + (pos - 1) * (q1 - a * a) + (neg - 1) * (q2 - a * a)) / (pos * neg))
    lo, hi = a - 1.96 * se, a + 1.96 * se
    stats = json.loads((OUT / "derivative_size.json").read_text())
    precision = dict(dataset="D-10", assumed_auroc=a, normal=neg, low_bmd=pos, ci_low=lo, ci_high=hi)
    (OUT / "precision.json").write_text(json.dumps(precision, indent=2) + "\n")
    visual = pd.read_csv(OUT / "visual_review.csv")
    sample = visual.loc[visual.in_class_sample]
    n_text = int(sample.burned_in_text.isin(["yes", "no"]).sum())
    n_hardware = int(sample.implant_or_hardware.isin(["yes", "no"]).sum())
    body_done = visual.lumbar_spine.eq("yes").all()
    type_done = visual.conventional_radiograph.eq("yes").all()
    corr = pd.read_csv(OUT / "correlations.csv").set_index(["x", "y"])

    def rho(x, y):
        r = corr.loc[(x, y)]
        return f"{r.spearman:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"

    counts = views.category.value_counts()
    repeats = len(df) - len(kept) - 2
    free = shutil.disk_usage(PROC).free
    manufacturer_p = pd.read_csv(OUT / "class_by_scanner.csv").groupby("field").p_value.first()
    view_p = pd.read_csv(OUT / "class_by_view_and_size.csv").groupby("field").p_value.first()["view"]
    identity = "1616 X-rays / 801 imaged patients; 803 workbook rows. Source reports 1620 X-rays."
    checks = [
        (
            "Source and licence",
            "Public first Zenodo release, CC BY-NC 4.0. Exact download date unavailable.",
            "source.md",
            "Done",
        ),
        (
            "Label provenance",
            "803/803 released classes agree with t_value. Anatomical region unresolved.",
            "label_region_comparison.csv",
            "Needs human",
        ),
        (
            "Body site",
            f"LSPINE on 1612/1616 headers. Visual lumbar findings: {visual.lumbar_spine.value_counts().to_dict()}.",
            "visual_review.csv",
            "Done" if body_done else "Needs human",
        ),
        (
            "Counts and linkage",
            identity + " Folders 442 and 600 have no images.",
            "linkage_report.csv",
            "Problem found",
        ),
        (
            "Patient identifiers",
            "Release patient ID joins folders and clinical rows. No identical clinical profiles under different IDs.",
            "identical_clinical_rows.csv",
            "Done",
        ),
        ("Duplicates", VERDICT, "duplicate_summary.json", "Done"),
        (
            "Image quality and shortcuts",
            f"Station AUROC {auc('batch_station_code')}. All-image station/class "
            f"p={manufacturer_p['station_code']:.4f}. Text reviewed on {n_text}/90 images.",
            "shortcut_probes.csv",
            "Problem found",
        ),
        (
            "Clinical fields",
            f"All 803 profiled. Released T vs age {rho('t_value', 'age')}.",
            "correlations.csv",
            "Done",
        ),
        (
            "Image type",
            f"1500 CR / 116 DX. Coded appearance: {visual.conventional_radiograph.value_counts().to_dict()}.",
            "image_type.json",
            "Done" if type_done else "Needs human",
        ),
    ]
    rows = [
        {
            "Audit ID": f"AU-{37 + i}",
            "Dataset": "D-10",
            "Check #": i + 1,
            "Check": k,
            "Result": r,
            "Evidence (file / notebook link)": "audit/D-10/" + f,
            "Status": s,
            "Owner": "",
            "Date": DATE,
        }
        for i, (k, r, f, s) in enumerate(checks)
    ]
    pd.DataFrame(rows).to_csv(OUT / "workbook_rows.csv", index=False)
    sha = hashlib.sha256((OUT / "manifest.csv").read_bytes()).hexdigest()
    pd.DataFrame(
        [
            dict(
                zip(
                    [
                        "Size (as reported)",
                        "Patient IDs?",
                        "Licence / access",
                        "Local path / version / hash",
                        "Audit status",
                        "Notes",
                    ],
                    [
                        "1620 radiographs reported; 1616 observed; 803 patients",
                        "Yes, released folder/workbook IDs",
                        "Public Zenodo; CC BY-NC 4.0",
                        "data/raw/LUMOS; first release; manifest SHA-256 " + sha,
                        f"AU-37 to AU-45 assessed; text {n_text}/90, hardware {n_hardware}/90 assessed",
                        "Two clinical-only patients. Released targets; scalar DXA region unresolved. See "
                        "audit/D-10/audit_report.md.",
                    ],
                )
            )
        ]
    ).to_csv(OUT / "registry_update.csv", index=False)
    text = [
        "# LUMOS D-10 audit",
        "## 1. Summary",
        f"Age alone gave AUROC {auc('age')} versus 0.94 in D-01. Age, sex and BMI together gave {auc('age_sex_BMI')}.",
        f"Station was recognizable from image statistics ({auc('batch_station_code')}). Class mix varied "
        f"weakly by station in an image-level test. {VERDICT}",
        f"{len(df)} images retained for audit. {len(kept)} standard views from {len(first)} patients are "
        "training-eligible. The released label region remains unresolved.",
        f"Reviewers assessed text on {n_text}/90 and hardware on {n_hardware}/90 sampled images.",
        "## 2. Dataset identity",
        "LUMOS, Shi et al., ACM MM 2025. Source and licence details are in [source.md](source.md). This "
        "audit covers the eight X-ray archives and clinical workbook. The CT collection is outside scope.",
        "The clinical cohort contains 289 normal, 291 osteopenia and 223 osteoporosis patients. The "
        "corresponding imaged counts are 288, 290 and 223. "
        f"The workbook records {workbook.gender.eq('Female').sum()} female patients and "
        f"{workbook.age.between(60, 79).sum()} people aged 60–79. See [demographics by "
        "class](demographics_by_class.csv).",
        "## 3. Audit results",
        "| Audit ID | Check | Result | Evidence | Status |\n|---|---|---|---|---|\n"
        + "\n".join(f"| AU-{37 + i} | {k} | {r} | [{f}]({f}) | {s} |" for i, (k, r, f, s) in enumerate(checks)),
        "## 4. Findings for the decision log",
        f"{VERDICT} Both strict candidates were rejected by the project owner on the local page. Three "
        "exact pairs occur within patients. No duplicate cluster IDs were assigned. [Reviewer "
        "decisions](visual_review_decisions.csv).",
        "Patient 312 images 3 and 4 are dynamic lateral views (flexion/extension), the only two images "
        "with header view NOT FOUND. Keep both in the manifest. "
        "The training rule drops those two, then retains the lowest numeric suffix for each standard "
        f"patient/view regardless of label. It marks {repeats} additional repeated standard views. "
        "The cap also applies to patients whose two available images share a projection. [Per-patient "
        "coverage](adjudicated_views_per_patient.csv).",
        "The clinical features allowlist comprises age, gender, ethnicity, height, weight and BMI. All "
        "DXA measurements remain unavailable to models as inputs. "
        "Use Osteoporosis for class, t_value for continuous T, and Z_L1-L4 as an explicitly regional "
        "secondary outcome. [Label evidence](label_provenance.md).",
        "Privacy decisions 1 and 2 authorize aggregate presence counting. AccessionNumber, OperatorsName "
        "and temporal fields were discarded after counting. "
        "Only coded site/station identifiers enter the audit. Anonymization markers and release folder "
        "IDs were compared locally. Temporal values, names and device serials were never exported. "
        "The header scan covered all 1616 images. Raw DICOMs and visual review materials stay local. [Tag "
        "counts](privacy_counts.csv) and [resolutions](privacy_stop.csv).",
        "## 5. Options and precision",
        f"Binary normal vs low BMD has {neg} negative and {pos} positive imaged patients. At assumed AUROC "
        f"0.80 the Hanley–McNeil approximate 95% interval is [{lo:.3f}, {hi:.3f}] when each patient "
        "contributes one prediction. It omits variation from model fitting. "
        "A three-class outcome preserves osteopenia. Regression on released t_value retains severity. A "
        "secondary beyond-age analysis can use Z_L1-L4 with age as the comparator. The Z and released T "
        "regions can differ.",
        f"An AP-only analysis has {int(views.AP.sum())} patients; lateral-only has {int(views.lateral.sum())}. "
        f"{counts['both']} have both, {counts['AP only']} only AP and {counts['lateral only']} only "
        "lateral. Separate projection models or a patient-level combination are possible. "
        "For a future preregistration, use five patient-grouped folds over three repeats stratified "
        "jointly by class and majority station_code, then check per-fold projection coverage. No final "
        "splits were created.",
        "Patient-grouped probes used five seed-42 folds and 2000 patient-cluster bootstrap resamples. "
        f"AUROC (95% CI): age {auc('age')}, sex {auc('sex')}, BMI {auc('BMI')}, combined {auc('age_sex_BMI')}, "
        f"image statistics {auc('image_statistics')}. The latter falls below 0.65. Manufacturer and model "
        f"were each recognizable at AUROC {val.loc['batch_ManufacturerModelName', 'auroc']:.3f}. One site "
        "makes site prediction unestimable.",
        f"Station/class p={manufacturer_p['station_code']:.4f} on all images and p={p_station:.4f} using "
        "the majority station per patient (alphabetic code breaks ties; all 801 patients have a single "
        f"station). Manufacturer/class p={manufacturer_p['Manufacturer']:.3f}, model/class "
        f"p={manufacturer_p['ManufacturerModelName']:.3f}, "
        f"adjudicated view/class p={view_p:.3f}. Several acquisition characteristics and text categories "
        "were tested without multiplicity adjustment. The nominal image-level p=0.0465 is exploratory and "
        "counts correlated observations. [Patient sensitivity](station_by_patient.csv), [size and "
        "view](class_by_view_and_size.csv).",
        f"Released T vs age Spearman {rho('t_value', 'age')} versus −0.74 in D-01. L1–L4 Z vs age "
        f"{rho('Z_L1-L4', 'age')} versus −0.24 for D-01 Z. T vs BMI {rho('t_value', 'BMI')}. "
        "The six regional comparisons use complete pairs and report their denominators. See "
        "[correlations](correlations.csv), [within-sex BMD/T concordance](dxa_consistency.csv) and "
        "[regional agreement](regional_agreement.csv).",
        "## 6. Open questions",
        "Can the authors identify the scalar T/BMD region, DXA reference population, meaning/units of s_, "
        "and intended views for the two empty patient folders? "
        "Patient 442 is workbook row 443 (osteopenia, age 53, female); patient 600 is row 601 (normal, "
        "age 69, female). Two expected views each would account for the four missing files arithmetically. "
        "Both remain in clinical analyses. The individual X-ray/DXA interval is NOT FOUND. The authors "
        "state a maximum of six months.",
        "## 7. Limitations and verification",
        "The 2419 macOS sidecars stay in the source manifest and are excluded from every image count. The "
        "clinical profile includes plausibility checks; exact acquisition timing of nonidentical repeat "
        "images cannot be determined.",
        f"The derivative contains {stats['images']} 16-bit lossless PNGs, "
        f"{stats['directory_bytes'] / 1e9:.3f} GB including its manifest. The 20-image estimate was "
        f"{stats['estimated_bytes'] / 1e9:.3f} GB. "
        f"Free space at report generation was {free / 1e9:.2f} GB. Full stored intensity range, rescale, "
        "polarity correction and area interpolation were applied without display windowing. [Size and "
        "disk guard](derivative_size.json).",
        "Local contact sheets are in local_only/, including processed_orientation.png. The "
        "class-frequency table gives reviewed denominators and leaves unobserved frequencies blank. "
        "No masking was applied. Header stripping does not remove burned-in text. "
        "[Class-specific text frequencies](burned_in_by_class.csv) and [per-image observations](visual_review.csv).",
    ]
    from task10_findings import extended_findings

    text.insert(text.index("## 6. Open questions"), extended_findings())
    (OUT / "audit_report.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
