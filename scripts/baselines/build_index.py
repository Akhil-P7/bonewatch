"""Build the DEC-12 clean index without changing the frozen raw release."""

import csv
import json
import math
import platform
import re
import subprocess
from collections import Counter
from pathlib import Path

from openpyxl import __version__ as openpyxl_version
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
AUDIT = ROOT / "audit" / "D-01"
INDEX = ROOT / "data" / "index" / "D-01_clean.csv"
REPORTS = ROOT / "reports"
EXPECTED = {"normal": 27, "osteopenia": 127, "osteoporosis": 42}
YES_NO = {
    "Joint Pain:": "joint_pain",
    "Smoker": "smoker",
    "Alcoholic": "alcoholic",
    "Diabetic": "diabetic",
    "Hypothyroidism": "hypothyroidism",
    "Seizer Disorder": "seizure_disorder",
    "Estrogen Use": "estrogen_use",
    "Dialysis:": "dialysis",
    "Family History of Osteoporosis": "family_history_osteoporosis",
}


def text(value):
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def number(value):
    if value is None or str(value).strip() == "":
        return ""
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite workbook value {value!r}")
    return result


def binary(value, name):
    cleaned = text(value)
    if cleaned not in {"yes", "no"}:
        raise ValueError(f"Unexpected {name}: {value!r}")
    return int(cleaned == "yes")


def fracture(value):
    raw = text(value)
    if raw == "no":
        code, rule = 0, "no"
    elif raw == "yes":
        code, rule = 1, "yes"
    elif "injury" in raw or raw in {"knee replaced", "hand joint", "lab technician", "head"}:
        code, rule = "", "ambiguous"
    elif "fracture" in raw:
        code, rule = 1, "explicit fracture"
    else:
        # All remaining non-no entries are named body parts in the reviewed 47-value vocabulary.
        code, rule = 1, "body-part only"
    if code != 1 or raw == "yes":
        site = "unknown"
    elif "hip" in raw:
        site = "hip"
    elif any(word in raw for word in ("vertebral", "spine", "spinal", "lumbar")):
        site = "spine"
    elif "wrist" in raw:
        site = "wrist"
    else:
        site = "other"
    return code, site, rule


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    REPORTS.mkdir(exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    book = next(RAW.rglob("*.xlsx"))
    workbook = load_workbook(book, read_only=True, data_only=True)
    try:
        values = list(workbook["Sheet2"].values)
    finally:
        workbook.close()
    headers = values[0]
    records = {v[1]: dict(zip(headers, v, strict=True)) for v in values[1:] if v[1] is not None}
    fracture_counts = Counter(str(r["History of Fracture"]) for r in records.values())
    mapping = []
    for raw, count in sorted(fracture_counts.items()):
        code, site, rule = fracture(raw)
        mapping.append(
            {
                "fracture_raw": raw,
                "fracture_any": code,
                "fracture_site": site,
                "mapping_rule": rule,
                "workbook_count": count,
                "git_commit": commit,
                "python": platform.python_version(),
                "openpyxl": openpyxl_version,
            }
        )
    write_csv(REPORTS / "fracture_mapping.csv", mapping)

    excluded = {r["relative_path"] for r in read_csv(AUDIT / "exact_duplicates.csv")}
    manifest = {r["relative_path"]: r["sha256"] for r in read_csv(AUDIT / "manifest.csv")}
    inventory = read_csv(AUDIT / "inventory.csv")
    if len(excluded) != 43:
        raise RuntimeError(f"DEC-12 expected 43 excluded files, found {len(excluded)}")
    output = []
    for image in inventory:
        path = image["relative_path"]
        if path in excluded:
            continue
        record = records[image["participant_id"]]
        label = image["folder_label"]
        if text(record["Diagnosis"]) != label:
            raise RuntimeError(f"Folder and workbook labels disagree: {path}")
        height = number(record["height  (meter)"])
        weight = number(record["Weight (KG) "])
        bmi_source = number(record["BMI: "])
        bmi_recomputed = weight / height**2
        age = number(record["Age"])
        sex = text(record["Gender"])
        if sex not in {"male", "female"}:
            raise ValueError(f"Unknown sex: {sex}")
        menopause = number(record["Menopause Age"])
        pregnancy = number(record["Number of Pregnancies"])
        frac_raw = str(record["History of Fracture"])
        frac_any, frac_site, _ = fracture(frac_raw)
        row = {
            "image_id": image["participant_id"],
            "path": path,
            "sha256": manifest[path],
            "batch": "JPEG" if Path(path).suffix == ".JPEG" else "jpg",
            "label3": label,
            "label_bin": int(label != "normal"),
            "t_score": number(record["T-score Value"]),
            "z_score": number(record["Z-Score Value"]),
            "age": age,
            "age_implausible": int(age < 18 or age > 100),
            "sex": sex,
            "menopause_age": menopause,
            "menopause_age_missing_or_na": int(menopause == ""),
            "menopause_age_not_applicable": int(sex == "male" and menopause == ""),
            "pregnancies": pregnancy,
            "pregnancies_missing": int(pregnancy == ""),
            "height_m": height,
            "weight_kg": weight,
            "bmi_source": bmi_source,
            "bmi_recomputed": bmi_recomputed,
            "bmi_disagreement": int(abs(bmi_source - bmi_recomputed) > 0.1),
            "fracture_raw": frac_raw,
            "fracture_any": frac_any,
            "fracture_site": frac_site,
            "fracture_unknown": int(frac_any == ""),
            "occupation": text(record["Occupation "]),
            "walking_km": number(record["Maximum Walking distance (km)"]),
            "eating_habits": text(record["Daily Eating habits"]),
            "medical_history": text(record["Medical History"]),
            "obesity": text(record["Obesity"]),
            "site": text(record["Site"]),
        }
        for source, target in YES_NO.items():
            row[target] = binary(record[source], source)
        output.append(row)
    counts = Counter(r["label3"] for r in output)
    if len(output) != 196 or counts != EXPECTED:
        raise RuntimeError(f"DEC-12 counts differ: {len(output)} images, {counts}. STOP.")
    if len({r["sha256"] for r in output}) != len(output):
        raise RuntimeError("Exact duplicate images remain after DEC-12 exclusions")
    write_csv(INDEX, output)
    batch_counts = [
        {
            "class": label,
            "batch": batch,
            "n": sum(r["label3"] == label and r["batch"] == batch for r in output),
            "git_commit": commit,
            "python": platform.python_version(),
            "openpyxl": openpyxl_version,
        }
        for label in ("normal", "osteopenia", "osteoporosis")
        for batch in ("JPEG", "jpg")
    ]
    write_csv(REPORTS / "class_batch_counts.csv", batch_counts)
    summary = {
        "git_commit": commit,
        "python": platform.python_version(),
        "openpyxl": openpyxl_version,
        "source": str(book.relative_to(ROOT)),
        "excluded_images": len(excluded),
        "clean_images": len(output),
        "class_counts": dict(counts),
        "class_batch_counts": batch_counts,
        "age_implausible_ids": [r["image_id"] for r in output if r["age_implausible"]],
        "bmi_disagreement_ids": [r["image_id"] for r in output if r["bmi_disagreement"]],
        "fracture_unknown_ids": [r["image_id"] for r in output if r["fracture_unknown"]],
        "missing_menopause_age": sum(r["menopause_age_missing_or_na"] for r in output),
    }
    (REPORTS / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "cleaning_log.md").write_text(
        "# D-01 clean-index rules\n\n"
        "Source: data/raw/Osteoporosis_Knee_X-ray/patient details.xlsx, Sheet2; "
        "audit/D-01/manifest.csv and exact_duplicates.csv. Raw files are read-only.\n\n"
        "- DEC-12: remove all 43 image paths in exact_duplicates.csv from the index; keep no exact SHA duplicates.\n"
        "- Labels: normal=0; osteopenia and osteoporosis=1. "
        "Keep three-class label, T-score and Z-score as targets only.\n"
        "- Batch: case-sensitive filename suffix JPEG or jpg.\n"
        "- Yes/no workbook columns: trim, lowercase, map yes=1 and no=0; reject other tokens.\n"
        "- Fracture history: apply the team's mapping in fracture_mapping.csv. Preserve fracture_raw; "
        "make ambiguous entries missing in fracture_any, set fracture_unknown=1, and preserve fracture_site. "
        "Models impute fracture_any=0 inside each training fold; fracture_unknown records ambiguity. "
        "The sensitivity variants code every non-no entry as 1 and remove fracture fields.\n"
        "- BMI: recompute weight_kg/height_m^2 and flag absolute disagreement >0.1 BMI units. "
        "The supplied workbook BMI matches exactly.\n"
        "- Age: retain and flag values <18 or >100; OS29=17 and OS27=107 are not corrected.\n"
        "- Menopause age: numeric where present; missing_or_na=1 otherwise and "
        "not_applicable=1 for missing male entries. Unreported female values remain missing.\n"
        "- Pregnancy count: numeric where present, with a missing indicator.\n"
        "- Free-text occupation, eating habits and medical history: lowercase and collapse whitespace; "
        "do not infer clinical meaning from abbreviations or typos.\n"
        "- Constant Site and Alcoholic fields remain in the index for provenance but are excluded from modeling. "
        "IDs, filenames, batch, Diagnosis, T-score, Z-score and derivatives are never predictors.\n"
        f"\nBuild commit: {commit}. Python {platform.python_version()}; openpyxl {openpyxl_version}.\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
