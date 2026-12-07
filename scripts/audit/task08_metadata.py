"""Profile the participant workbook and compare saved diagnoses with T-score rules."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook
from task04_class_counts import CLASSES, OUT, REPO, read_release, write_csv


def workbook_rows(raw):
    book = next(raw.rglob("*.xlsx"))
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        rows = list(wb["Sheet2"].values)
    finally:
        wb.close()
    headers = list(rows[0])
    records = []
    for row_number, values in enumerate(rows[1:], 2):
        row = dict(zip(headers, values, strict=True))
        if row["Patient Id"] is not None:
            row["_row"] = row_number
            records.append(row)
    return book, headers, records


def numeric(value):
    if isinstance(value, bool) or value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def label_workbook(score):
    if score <= -2.5:
        return "osteoporosis"
    if score <= -1.0:
        return "osteopenia"
    return "normal"


def label_requested_who(score):
    # Explicit convention in the supplied audit prompt; -1.0 is normal.
    if score <= -2.5:
        return "osteoporosis"
    if score < -1.0:
        return "osteopenia"
    return "normal"


def run(raw):
    book, headers, records = workbook_rows(raw)
    _, _, images, _, _ = read_release(raw)
    id_counts = Counter(r["Patient Id"] for r in records)
    image_counts = Counter(r["participant_id"] for r in images if r["participant_id"])
    profile = []
    for header in headers:
        values = [r[header] for r in records]
        valid = [v for v in values if v is not None and str(v).strip() != ""]
        parsed = [numeric(v) for v in valid]
        is_number = bool(valid) and sum(v is not None for v in parsed) / len(valid) >= 0.9
        if is_number:
            nums = [v for v in parsed if v is not None]
            minimum, maximum = min(nums), max(nums)
            example = ""
        else:
            minimum = maximum = ""
            common = Counter(str(v).strip() for v in valid)
            example = "; ".join(f"{k}: {v}" for k, v in common.most_common(12))
        profile.append(
            {
                "column": header,
                "inferred_type": "numeric" if is_number else "categorical/text",
                "participant_rows": len(records),
                "missing": len(records) - len(valid),
                "non_numeric_nonmissing": sum(v is None for v in parsed) if is_number else "",
                "unique_nonmissing": len({str(v) for v in valid}),
                "minimum": minimum,
                "maximum": maximum,
                "top_values": example,
            }
        )
    write_csv("metadata_profile.csv", tuple(profile[0]), profile)

    checks = []
    for row in records:
        score = numeric(row["T-score Value"])
        recorded = str(row["Diagnosis"] or "").strip().lower()
        folder = next((x["folder_label"] for x in images if x["participant_id"] == row["Patient Id"]), "")
        workbook = label_workbook(score) if score is not None else ""
        who = label_requested_who(score) if score is not None else ""
        checks.append(
            {
                "worksheet_row": row["_row"],
                "participant_id": row["Patient Id"],
                "t_score": score if score is not None else "",
                "recorded_diagnosis": recorded,
                "folder_label": folder,
                "workbook_rule_label": workbook,
                "prompt_who_rule_label": who,
                "recorded_vs_workbook_rule": "match" if recorded == workbook else "mismatch",
                "recorded_vs_prompt_who": "match" if recorded == who else "mismatch",
                "folder_vs_workbook_rule": "match"
                if folder == workbook
                else ("no_image" if not folder else "mismatch"),
            }
        )
    write_csv("tscore_label_check.csv", tuple(checks[0]), checks)

    demographics = []
    for label in CLASSES:
        subset = [r for r in records if str(r["Diagnosis"] or "").lower() == label]
        ages = [numeric(r["Age"]) for r in subset]
        ages = [a for a in ages if a is not None]
        genders = Counter(str(r["Gender"] or "MISSING").strip().lower() for r in subset)
        demographics.append(
            {
                "class": label,
                "records": len(subset),
                "age_n": len(ages),
                "age_min": min(ages) if ages else "",
                "age_median": statistics.median(ages) if ages else "",
                "age_mean": statistics.mean(ages) if ages else "",
                "age_max": max(ages) if ages else "",
                "female": genders["female"],
                "male": genders["male"],
                "other_or_missing": len(subset) - genders["female"] - genders["male"],
            }
        )
    write_csv("demographics_by_class.csv", tuple(demographics[0]), demographics)
    summary = {
        "source": f"{book.relative_to(raw).as_posix()}#Sheet2, participant rows only",
        "participant_rows": len(records),
        "image_files": len(images),
        "unique_recorded_ids": len(id_counts),
        "image_ids": len(image_counts),
        "duplicate_recorded_ids": sorted(k for k, v in id_counts.items() if v != 1),
        "workbook_only_ids": sorted(id_counts.keys() - image_counts.keys()),
        "image_only_ids": sorted(image_counts.keys() - id_counts.keys()),
        "ids_with_multiple_images": sorted(k for k, v in image_counts.items() if v != 1),
        "missing_t_scores": sum(r["t_score"] == "" for r in checks),
        "recorded_vs_workbook_rule_mismatches": sum(r["recorded_vs_workbook_rule"] == "mismatch" for r in checks),
        "recorded_vs_prompt_who_mismatches": sum(r["recorded_vs_prompt_who"] == "mismatch" for r in checks),
        "folder_vs_workbook_rule_mismatches": sum(r["folder_vs_workbook_rule"] == "mismatch" for r in checks),
        "exact_minus_one_scores": sum(r["t_score"] == -1.0 for r in checks),
        "exact_minus_two_point_five_scores": sum(r["t_score"] == -2.5 for r in checks),
        "rule_note": (
            "Workbook formula in Sheet2 uses <= -1 for osteopenia. "
            "Prompt convention uses >= -1 for normal. "
            "WHO applicability to QUS knee-label provenance is unverified."
        ),
    }
    (OUT / "metadata_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    print(json.dumps(run(parser.parse_args().raw_dir), indent=2))
