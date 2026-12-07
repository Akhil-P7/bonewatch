"""Describe image quality, compare extension batches, and run shortcut probes."""
# ruff: noqa: E501  # Report strings and tabular audit rows remain legible in source.

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from task04_class_counts import CLASSES, OUT, REPO, write_csv
from task08_metadata import numeric, workbook_rows

SEED = 42
STATS = (
    "width",
    "height",
    "aspect_ratio",
    "bit_depth",
    "file_size_bytes",
    "intensity_mean",
    "intensity_std",
    "near_black_border_fraction",
)


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def image_stats(raw):
    inventory = read_csv("inventory.csv")
    manifest = {r["relative_path"]: r for r in read_csv("manifest.csv")}
    _, _, records = workbook_rows(raw)
    by_id = {r["Patient Id"]: r for r in records}
    rows = []
    for item in inventory:
        path = item["relative_path"]
        with Image.open(raw / path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
            h, w = gray.shape
            border = max(1, int(round(min(h, w) * 0.05)))
            mask = np.zeros((h, w), dtype=bool)
            mask[:border, :] = mask[-border:, :] = True
            mask[:, :border] = mask[:, -border:] = True
            edge = gray[mask]
            exif = im.getexif()
            exif_dates = {str(exif.get(tag)) for tag in (306, 36867, 36868) if exif.get(tag)}
            bit_depth = 16 if im.mode.startswith("I;16") else (8 if im.mode in {"L", "RGB", "RGBA", "P"} else "")
            source = by_id[item["participant_id"]]
            rows.append(
                {
                    "relative_path": path,
                    "participant_id": item["participant_id"],
                    "folder_label": item["folder_label"],
                    "sha256": item["sha256"],
                    "extension": Path(path).suffix,
                    "width": w,
                    "height": h,
                    "aspect_ratio": w / h,
                    "file_format": im.format,
                    "color_mode": im.mode,
                    "bit_depth": bit_depth,
                    "file_size_bytes": int(manifest[path]["size_bytes"]),
                    "intensity_mean": float(gray.mean()),
                    "intensity_std": float(gray.std()),
                    "near_black_border_fraction": float(np.mean(edge <= 16)),
                    "border_width_pixels": border,
                    "age": numeric(source["Age"]) or "",
                    "t_score": numeric(source["T-score Value"]) if numeric(source["T-score Value"]) is not None else "",
                    "sex": str(source["Gender"] or "").strip().lower(),
                    "exif_date_count": len(exif_dates),
                }
            )
    write_csv("image_stats.csv", tuple(rows[0]), rows)
    return rows


def describe(rows, key, outname):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = []
    for group, members in sorted(groups.items()):
        entry = {
            key: group,
            "n": len(members),
            "formats": "; ".join(f"{k}:{v}" for k, v in sorted(Counter(r["file_format"] for r in members).items())),
            "modes": "; ".join(f"{k}:{v}" for k, v in sorted(Counter(r["color_mode"] for r in members).items())),
            "bit_depths": "; ".join(
                f"{k}:{v}" for k, v in sorted(Counter(str(r["bit_depth"]) for r in members).items())
            ),
        }
        for name in (*STATS, "age", "t_score"):
            vals = [float(r[name]) for r in members if r[name] != ""]
            entry[name + "_min"] = min(vals) if vals else ""
            entry[name + "_median"] = statistics.median(vals) if vals else ""
            entry[name + "_max"] = max(vals) if vals else ""
        result.append(entry)
    write_csv(outname, tuple(result[0]), result)


def contact_sheets(raw, rows):
    rng = random.Random(SEED)
    index = []
    for label in CLASSES:
        members = sorted((r for r in rows if r["folder_label"] == label), key=lambda r: r["relative_path"])
        sample = rng.sample(members, min(30, len(members)))
        sheet = Image.new("RGB", (1200, 1080), "white")
        pen = ImageDraw.Draw(sheet)
        pen.text((8, 5), f"D-01 {label}: 30 random files; seed {SEED}", fill="black")
        for i, item in enumerate(sample):
            with Image.open(raw / item["relative_path"]) as source:
                thumb = ImageOps.contain(source.convert("L"), (190, 175))
            x = (i % 6) * 200 + (200 - thumb.width) // 2
            y = (i // 6) * 210 + 28
            sheet.paste(thumb, (x, y))
            pen.text(((i % 6) * 200 + 3, y + 177), Path(item["relative_path"]).name, fill="black")
            index.append({"class": label, "position": i + 1, "relative_path": item["relative_path"]})
        sheet.save(OUT / f"contact_{label}.png")
    write_csv("contact_sheet_index.csv", tuple(index[0]), index)


def probe(rows, features, outcome, model_name):
    x = np.array([[float(r[name]) if r[name] != "" else np.nan for name in features] for r in rows], dtype=float)
    y = np.array([int(outcome(r)) for r in rows])
    # Distinct IDs each have one image, but several IDs have identical bytes. Group SHA
    # so exact duplicate pixels never cross train/test folds.
    groups = np.array([r["sha256"] for r in rows])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(rows), np.nan)
    folds = []
    for fold, (train, test) in enumerate(cv.split(x, y, groups), 1):
        if model_name == "logistic":
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            )
        else:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1
                ),
            )
        model.fit(x[train], y[train])
        p = model.predict_proba(x[test])[:, 1]
        oof[test] = p
        folds.append(
            {
                "fold": fold,
                "train_n": len(train),
                "test_n": len(test),
                "positive_test_n": int(y[test].sum()),
                "negative_test_n": int(len(test) - y[test].sum()),
                "auroc": float(roc_auc_score(y[test], p)),
            }
        )
    return {
        "features": list(features),
        "folds": folds,
        "mean_fold_auroc": float(statistics.mean(f["auroc"] for f in folds)),
        "pooled_oof_auroc": float(roc_auc_score(y, oof)),
        "positive_n": int(y.sum()),
        "negative_n": int(len(y) - y.sum()),
    }


def run(raw):
    rows = image_stats(raw)
    describe(rows, "folder_label", "image_stats_by_class.csv")
    describe(rows, "extension", "image_stats_by_extension.csv")
    contact_sheets(raw, rows)
    batch = []
    for suffix in (".JPEG", ".jpg"):
        for label in CLASSES:
            subset = [r for r in rows if r["extension"] == suffix and r["folder_label"] == label]
            batch.append(
                {
                    "extension": suffix,
                    "class": label,
                    "n": len(subset),
                    "normal_vs_low_bmd_rate": int(label != "normal"),
                    "median_age": statistics.median(float(r["age"]) for r in subset if r["age"] != "")
                    if subset
                    else "",
                }
            )
    write_csv("batch_class_counts.csv", tuple(batch[0]), batch)
    book = next(raw.rglob("*.xlsx"))
    wb = load_workbook(book, read_only=True, data_only=False)
    try:
        diagnostic = {
            str(v[1]): {
                "worksheet_row": n,
                "diagnosis_entry": "formula" if isinstance(v[27], str) and v[27].startswith("=") else "literal",
            }
            for n, v in enumerate(wb["Sheet2"].values, 1)
            if n > 1 and v[1] is not None
        }
    finally:
        wb.close()
    provenance = []
    for r in rows:
        provenance.append(
            {
                "relative_path": r["relative_path"],
                "extension": r["extension"],
                "participant_id": r["participant_id"],
                "folder_label": r["folder_label"],
                "worksheet_row": diagnostic[r["participant_id"]]["worksheet_row"],
                "diagnosis_entry": diagnostic[r["participant_id"]]["diagnosis_entry"],
            }
        )
    write_csv("batch_provenance.csv", tuple(provenance[0]), provenance)
    for r in rows:
        r["extension_jpeg"] = int(r["extension"] == ".JPEG")
    results = {
        "image_stats_logistic": probe(rows, STATS, lambda r: r["folder_label"] != "normal", "logistic"),
        "image_stats_random_forest": probe(rows, STATS, lambda r: r["folder_label"] != "normal", "forest"),
        "age_only_logistic": probe(rows, ("age",), lambda r: r["folder_label"] != "normal", "logistic"),
        "extension_only_logistic": probe(
            rows, ("extension_jpeg",), lambda r: r["folder_label"] != "normal", "logistic"
        ),
        "batch_from_image_stats_logistic": probe(rows, STATS, lambda r: r["extension"] == ".JPEG", "logistic"),
        "batch_from_image_stats_random_forest": probe(rows, STATS, lambda r: r["extension"] == ".JPEG", "forest"),
    }
    summary = {
        "image_count": len(rows),
        "extension_counts": dict(Counter(r["extension"] for r in rows)),
        "exif_date_files": sum(r["exif_date_count"] > 0 for r in rows),
        "extension_by_diagnosis_entry": {
            f"{suffix}/{entry}": sum(r["extension"] == suffix and r["diagnosis_entry"] == entry for r in provenance)
            for suffix in (".JPEG", ".jpg")
            for entry in ("literal", "formula")
        },
        "near_black_definition": "outer 5% of grayscale image width/height; fraction of pixels <=16/255",
        "cv": "Five-fold StratifiedGroupKFold, shuffled seed 42; SHA-256 groups protect exact duplicate pixels across IDs; all rows retained.",
        "probe_results": results,
    }
    (OUT / "shortcut_probe.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "D-01 shortcut probe; normal vs low BMD (osteopenia + osteoporosis)",
        summary["cv"],
        "Image-statistics features: " + ", ".join(STATS),
        "Age-only and extension-only are separate checks; neither is part of image-statistics model.",
        "Extension batch prediction uses image statistics as features.",
    ]
    for name, result in results.items():
        lines.append(
            f"{name}: mean fold AUROC {result['mean_fold_auroc']:.3f}; pooled OOF AUROC {result['pooled_oof_auroc']:.3f}; fold AUROCs "
            + ", ".join(f"{f['auroc']:.3f}" for f in result["folds"])
        )
    (OUT / "shortcut_probe.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    print(json.dumps(run(parser.parse_args().raw_dir), indent=2))
