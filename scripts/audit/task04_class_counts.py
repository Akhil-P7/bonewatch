"""Compare D-01 image folders with recorded spreadsheet diagnoses (AU-04)."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from openpyxl import load_workbook

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "audit" / "D-01"
CLASSES = ("normal", "osteopenia", "osteoporosis")
PHOTO_EXT = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data" / "raw")
    return parser.parse_args()


def write_csv(name, columns, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_release(raw):
    """Link exact full filename stems to workbook IDs. Preserve both source labels."""
    with (OUT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        paths = [PurePosixPath(row["relative_path"]) for row in csv.DictReader(f)]
    (book,) = [p for p in paths if p.suffix.lower() == ".xlsx"]
    workbook = load_workbook(raw / book, read_only=True, data_only=True)
    by_id = defaultdict(list)
    summaries = {}
    missing_ids = []
    records = []
    try:
        sheet = workbook["Sheet2"]
        rows = iter(sheet.values)
        columns = next(rows)
        for row_number, values in enumerate(rows, start=2):
            row = dict(zip(columns, values, strict=True))
            if all(v is None for v in values):
                continue
            if (
                row["S.No"] is None
                and row["Patient Id"] is None
                and row["Diagnosis"] is None
                and row["Menopause Age"] in {"max", "min", "avg"}
            ):
                summaries[row_number] = row["Menopause Age"]
                continue
            record = {
                "participant_id": row["Patient Id"] or "",
                "worksheet_row": row_number,
                "metadata_label": row["Diagnosis"] or "",
            }
            records.append(record)
            if record["participant_id"]:
                by_id[record["participant_id"]].append(record)
            else:
                missing_ids.append(row_number)
    finally:
        workbook.close()
    images = []
    for path in paths:
        if path.suffix.lower() not in PHOTO_EXT:
            continue
        matches = by_id.get(path.stem, [])
        image = {
            "relative_path": path.as_posix(),
            "folder_label": path.parent.name,
            "filename_id": path.stem,
            "participant_id": "",
            "worksheet_row": "",
            "metadata_label": "",
            "match_status": "ambiguous" if matches else "unmatched",
        }
        if len(matches) == 1:
            image.update(matches[0], match_status="matched")
        images.append(image)
    return book.as_posix() + "#Sheet2", records, images, summaries, missing_ids


def ratio(counts):
    values = [counts[label] for label in CLASSES]
    return max(values) / min(values) if min(values) else None


def run(raw):
    book, records, images, summaries, missing = read_release(raw)
    by_folder = Counter(row["folder_label"] for row in images)
    by_meta = Counter(row["metadata_label"] for row in records)
    folder_ids, meta_ids = defaultdict(set), defaultdict(set)
    for row in images:
        if row["participant_id"]:
            folder_ids[row["folder_label"]].add(row["participant_id"])
    for row in records:
        if row["participant_id"]:
            meta_ids[row["metadata_label"]].add(row["participant_id"])
    cols = (
        "class",
        "folder_images",
        "linked_ids_by_folder",
        "metadata_rows",
        "metadata_unique_ids",
        "provided_comparison_A",
        "provided_comparison_B",
        "image_minus_A",
        "image_minus_B",
    )
    supplied = dict(zip(CLASSES, zip((37, 154, 49), (34, 206, 69), strict=True), strict=True))
    table = []
    for label in dict.fromkeys([*CLASSES, *by_folder, *by_meta]):
        a, b = supplied.get(label, (None, None))
        values = (
            label,
            by_folder[label],
            len(folder_ids[label]),
            by_meta[label],
            len(meta_ids[label]),
            a,
            b,
            by_folder[label] - a if a is not None else "",
            by_folder[label] - b if b is not None else "",
        )
        table.append(dict(zip(cols, values, strict=True)))
    write_csv("class_counts.csv", cols, table)
    comparable = [r for r in images if r["match_status"] == "matched" and r["metadata_label"]]
    conflicts = [r for r in comparable if r["folder_label"] != r["metadata_label"]]
    write_csv("label_disagreements.csv", tuple(images[0]), conflicts)
    summary = {
        "sources": [
            "manifest.csv (image parent directory)",
            book + " (Patient Id, Diagnosis)",
            "D-01 audit prompt (published comparison counts supplied by team; citations NOT FOUND in release)",
        ],
        "image_count": len(images),
        "participant_records": len(records),
        "nonparticipant_summary_rows": summaries,
        "unique_metadata_ids": len({r["participant_id"] for r in records if r["participant_id"]}),
        "rows_with_missing_id": missing,
        "matched_comparable_images": len(comparable),
        "folder_vs_recorded_diagnosis_disagreements": len(conflicts),
        "noncomparable_images": len(images) - len(comparable),
        "imbalance_definition": "Largest class count / smallest class count among the three requested classes",
        "folder_image_imbalance": ratio(by_folder),
        "metadata_row_imbalance": ratio(by_meta),
        "diagnosis_source": "Bundled workbook literal or saved formula result, read without recalculation.",
        "inference": "Internal agreement only. The IDs carry a class prefix (README.txt).",
    }
    (OUT / "class_count_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(arguments().raw_dir), indent=2))
