import pandas as pd
from common import CONFIG, OUT
from task02_labels import clinical


def run():
    df = clinical()
    manifest = pd.read_csv(OUT / "manifest.csv")
    images = manifest.loc[~manifest.is_sidecar & manifest.member_kind.eq("dicom_named_file")].copy()
    images["patient_id"] = images.member_path.str.extract(r"^lumos_x_(\d+)/", expand=False).astype(int)
    folders = (
        manifest.loc[manifest.member_kind.eq("directory"), "member_path"]
        .str.extract(r"^lumos_x_(\d+)/$", expand=False)
        .astype(int)
    )
    if df.patient_id.duplicated().any() or folders.duplicated().any():
        raise RuntimeError("Repeated clinical ID or patient folder: review before linking")
    link = df[["patient_id", "excel_row", "age", "gender", "Osteoporosis"]].merge(
        folders.rename("patient_id"), on="patient_id", how="outer", indicator="folder_link", validate="one_to_one"
    )
    link.insert(0, "dataset", CONFIG["dataset"])
    link["image_count"] = link.patient_id.map(images.patient_id.value_counts()).fillna(0).astype(int)
    link["image_available"] = link.image_count.gt(0)
    link.to_csv(OUT / "linkage_report.csv", index=False)
    link.loc[~link.image_available].to_csv(OUT / "missing_images.csv", index=False)
    hist = link.image_count.value_counts().sort_index().rename_axis("images_per_patient").reset_index(name="patients")
    hist.insert(0, "dataset", CONFIG["dataset"])
    hist.to_csv(OUT / "images_per_patient.csv", index=False)
    counts = (
        link.groupby("Osteoporosis")
        .agg(
            clinical_patients=("patient_id", "size"),
            patients_with_images=("image_available", "sum"),
            image_files=("image_count", "sum"),
        )
        .reset_index()
    )
    counts.insert(0, "dataset", CONFIG["dataset"])
    counts.to_csv(OUT / "counts.csv", index=False)
    shortfall = 1620 - len(images)
    missing = int((~link.image_available).sum())
    msg = (
        f"# Open question for the authors\n\nThe README reports 1,620 X-rays. The verified release contains "
        f"{len(images):,} image members "
        f"and {int(manifest.is_sidecar.sum()):,} excluded macOS sidecar entries. "
        f"{missing} clinical records have no corresponding images "
        "(see missing_images.csv). If each was intended to have one AP and one lateral view, "
        f"{missing} x 2 = {missing * 2} would explain the {shortfall}-file shortfall numerically. "
        "The missing views cannot be verified from an empty folder. "
        "Can the authors confirm the intended views and availability? "
        "Both records remain in the clinical cohort.\n"
    )
    (OUT / "open_questions.md").write_text(msg, encoding="utf-8")


if __name__ == "__main__":
    run()
