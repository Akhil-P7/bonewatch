"""Check exclusion counts, RGB channel equality, and frozen raw-file hashes."""

import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
AUDIT = ROOT / "audit" / "D-01"
REPORTS = ROOT / "reports"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run():
    REPORTS.mkdir(exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    environment = {
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": pillow_version,
    }
    manifest = read_csv(AUDIT / "manifest.csv")
    differences = [
        row["relative_path"]
        for row in manifest
        if not (RAW / row["relative_path"]).is_file()
        or (RAW / row["relative_path"]).stat().st_size != int(row["size_bytes"])
        or sha256(RAW / row["relative_path"]) != row["sha256"]
    ]
    if differences:
        raise RuntimeError(f"Frozen raw files differ: {differences[:10]}")
    excluded = {r["relative_path"] for r in read_csv(AUDIT / "exact_duplicates.csv")}
    images = read_csv(AUDIT / "inventory.csv")
    if len(excluded) != 43 or len(images) != 239:
        raise RuntimeError("Unexpected audit inventory or exact-exclusion size")
    result = []
    for item in images:
        rel = item["relative_path"]
        with Image.open(RAW / rel) as image:
            mode = image.mode
            if mode == "RGB":
                pixels = np.asarray(image, dtype=np.int16)
                differences = np.maximum.reduce(
                    [
                        np.abs(pixels[:, :, 0] - pixels[:, :, 1]),
                        np.abs(pixels[:, :, 0] - pixels[:, :, 2]),
                        np.abs(pixels[:, :, 1] - pixels[:, :, 2]),
                    ]
                )
                max_difference = int(differences.max())
                nonidentical_fraction = float(np.mean(differences > 0))
            elif mode == "L":
                max_difference = 0
                nonidentical_fraction = 0.0
            else:
                raise RuntimeError(f"Unexpected image mode {mode}: {rel}")
        result.append(
            {
                "relative_path": rel,
                "image_id": item["participant_id"],
                "class": item["folder_label"],
                "batch": Path(rel).suffix,
                "excluded_DEC12": int(rel in excluded),
                "color_mode": mode,
                "rgb_channels_equal": "yes"
                if mode == "RGB" and max_difference == 0
                else ("no" if mode == "RGB" else "not_applicable"),
                "max_channel_difference_0_255": max_difference,
                "fraction_pixels_with_channel_difference": nonidentical_fraction,
                **environment,
            }
        )
    counts = Counter(r["class"] for r in result if not r["excluded_DEC12"])
    if len(result) - len(excluded) != 196 or counts != {"normal": 27, "osteopenia": 127, "osteoporosis": 42}:
        raise RuntimeError(f"Expected DEC-12 counts differ: {counts}")
    path = REPORTS / "preflight_rgb.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    summary = {
        **environment,
        "raw_files_rehashed": len(manifest),
        "raw_hash_differences": [],
        "images_before_exclusion": len(images),
        "excluded_images": len(excluded),
        "images_after_exclusion": len(images) - len(excluded),
        "retained_class_counts": dict(counts),
        "rgb_images": sum(r["color_mode"] == "RGB" for r in result),
        "rgb_unequal_images": sum(r["rgb_channels_equal"] == "no" for r in result),
        "retained_rgb_unequal_images": sum(r["rgb_channels_equal"] == "no" and not r["excluded_DEC12"] for r in result),
        "max_channel_difference_0_255": max(r["max_channel_difference_0_255"] for r in result),
        "rgb_unequal_by_batch_class": {
            f"{batch}/{label}": sum(
                r["rgb_channels_equal"] == "no" and r["batch"] == batch and r["class"] == label for r in result
            )
            for batch in (".JPEG", ".jpg")
            for label in ("normal", "osteopenia", "osteoporosis")
        },
        "status": (
            "Paused before preprocessing, fold freezing, or model fitting pending RGB and fracture-field decisions."
        ),
    }
    (REPORTS / "preflight_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
