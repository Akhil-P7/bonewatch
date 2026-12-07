"""Summarize format, bit depth, dimensions and the recorded visual review."""
# ruff: noqa: E501  # Long source-evidence prose is intentionally kept as full sentences.

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from task04_class_counts import OUT, REPO


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run(raw):
    images = read("image_stats.csv")
    sampled = read("contact_sheet_index.csv")
    result = {
        "source": "image_stats.csv (all frozen image files); contact_sheet_index.csv (seed-42 visual review)",
        "images": len(images),
        "sampled_images": len(sampled),
        "formats": dict(Counter(r["file_format"] for r in images)),
        "extensions": dict(Counter(r["extension"] for r in images)),
        "color_modes": dict(Counter(r["color_mode"] for r in images)),
        "bits_per_channel": dict(Counter(str(r["bit_depth"]) for r in images)),
        "dimension_counts": {
            f"{w}x{h}": n for (w, h), n in sorted(Counter((r["width"], r["height"]) for r in images).items())
        },
        "width_min": min(int(r["width"]) for r in images),
        "width_max": max(int(r["width"]) for r in images),
        "height_min": min(int(r["height"]) for r in images),
        "height_max": max(int(r["height"]) for r in images),
        "dicom_files": sum(
            r["file_format"] == "DICOM" or Path(r["relative_path"]).suffix.lower() == ".dcm" for r in images
        ),
        "exif_acquisition_date_files": sum(int(r["exif_date_count"]) > 0 for r in images),
        "view_review": "All 90 sampled files appear to show frontal knee radiographs. This is visual screening, not original acquisition metadata.",
        "laterality_review": "Sample includes unilateral and bilateral knees. R/L markers appear on some images; some have no legible side marker. Side cannot be assigned to every file.",
        "modality_evidence": "Bundled README.txt:2-3,7-9,12 calls them knee X-rays; JPEG decodes and visual review are consistent with conventional radiographs. Original DICOM or device acquisition metadata: NOT FOUND.",
    }
    (OUT / "image_type_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (OUT / "visual_review.md").write_text(
        "# AU-07 / AU-09 visual review\n\n"
        "Reviewed all three 30-file seed-42 [contact sheets](contact_sheet_index.csv), 90 file placements total. "
        "The images appear to show frontal knee radiographs. There are unilateral and bilateral views in each class. "
        "R/L side markers and small burned-in text appear on some images, while other images lack clear markers. "
        "Dark borders and framing vary within and across classes; no class-exclusive marker was established by this visual sample. "
        "Examples: N16.jpg and OS15.jpg show bilateral knees with side markers; N25.jpg and OP150.jpg appear unilateral; "
        "N10.JPEG and OP42.JPEG are tighter bilateral crops. Some images show a circular white marker near an edge "
        "(N23.jpg, OS22.jpg), while others do not. No ruler was clearly identified in this contact-sheet review.\n\n"
        "The `.JPEG` batch is uniformly 1024x1024 RGB and typically has tighter framing. The `.jpg` batch has larger, "
        "variable dimensions and includes grayscale files. This is consistent with different processing or collection "
        "pipelines, but the release has no acquisition dates or device identifiers to establish when or why the batches arose. "
        "The contact sheets are [normal](contact_normal.png), [osteopenia](contact_osteopenia.png), and "
        "[osteoporosis](contact_osteoporosis.png); exact sampled filenames are in contact_sheet_index.csv.\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/raw")
    print(json.dumps(run(parser.parse_args().raw_dir), indent=2))
