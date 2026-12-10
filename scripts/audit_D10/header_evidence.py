"""Release-ID linkage, view coverage and coded batch counts before Checkpoint 2."""

import json

import pandas as pd
from common import CONFIG, OUT
from scipy.stats import chi2_contingency


def run():
    meta = pd.read_csv(OUT / "dicom_metadata.csv")
    meta["patient_id"] = meta.image_id.str.extract(r"^lumos_x_(\d+)_", expand=False).astype(int)
    cohort = pd.read_csv(OUT / "linkage_report.csv").set_index("patient_id")
    meta["class"] = meta.patient_id.map(cohort.Osteoporosis)
    views = pd.crosstab(meta.patient_id, meta.view).reindex(cohort.index, fill_value=0)
    views = views.reindex(columns=["AP", "lateral", "NOT FOUND"], fill_value=0)
    views["image_count"] = views.sum(axis=1)
    if not views.image_count.equals(cohort.image_count):
        raise ValueError("Manifest and header counts disagree")
    views["image_available"] = views.image_count.gt(0)
    views["category"] = "no image"
    for patient, r in views.iterrows():
        if r.image_count:
            views.at[patient, "category"] = (
                "incomplete view metadata"
                if r["NOT FOUND"]
                else ("both" if r.AP and r.lateral else "AP only" if r.AP else "lateral only")
            )
    views.insert(0, "dataset", CONFIG["dataset"])
    views.to_csv(OUT / "views_per_patient.csv")
    rows = []
    for field in [
        "site_code",
        "station_code",
        "Manufacturer",
        "ManufacturerModelName",
        "view",
        "Modality",
        "PhotometricInterpretation",
    ]:
        table = pd.crosstab(meta[field], meta["class"]).reindex(columns=[0, 1, 2], fill_value=0)
        chi, p, dof = (None, None, 0) if len(table) == 1 else chi2_contingency(table, correction=False)[:3]
        for level, counts in table.iterrows():
            rows.append(
                dict(
                    dataset=CONFIG["dataset"],
                    field=field,
                    level=level,
                    normal=int(counts[0]),
                    osteopenia=int(counts[1]),
                    osteoporosis=int(counts[2]),
                    chi_square=chi,
                    p_value=p,
                    df=dof,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "class_by_scanner.csv", index=False)
    summary = dict(
        dataset=CONFIG["dataset"],
        images=len(meta),
        views=meta.view.value_counts().to_dict(),
        view_evidence=meta.view_source.value_counts().to_dict(),
        body_site=meta.BodyPartExamined.value_counts().to_dict(),
        modalities=meta.Modality.value_counts().to_dict(),
        patient_views=views.category.value_counts().to_dict(),
        sites=meta.site_code.nunique(),
        stations=meta.station_code.nunique(),
    )
    (OUT / "header_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
