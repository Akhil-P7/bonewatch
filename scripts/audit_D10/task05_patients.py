import pandas as pd
from common import CONFIG, OUT
from task02_labels import clinical


def run():
    df = clinical()
    profile = df.drop(columns=["patient_id", "excel_row", "Osteoporosis"])
    dup = df.loc[profile.duplicated(keep=False), ["patient_id", "excel_row"]].copy()
    dup.insert(0, "dataset", CONFIG["dataset"])
    dup.to_csv(OUT / "identical_clinical_rows.csv", index=False)
    links = pd.read_csv(OUT / "linkage_report.csv")
    text = (
        f"Source: meta workbook and manifest.csv. {len(df)} rows, {df.patient_id.nunique()} distinct clinical IDs. "
        f"{int(links.folder_link.eq('both').sum())} IDs match a numbered patient folder. "
        f"{len(dup)} records have identical complete profiles across demographics and DXA columns "
        "(missing values compared in matching positions). Matching profiles alone cannot establish identity. "
        "A patient is the proposed grouping unit; duplicate-image review is pending.\n"
    )
    (OUT / "patient_ids.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run()
