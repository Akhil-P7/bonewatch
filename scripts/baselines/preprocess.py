"""Apply DEC-13 uniformly, saving float grayscale arrays and inspection PNGs."""

import csv
import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INDEX = ROOT / "data" / "index" / "D-01_clean.csv"
OUT = ROOT / "data" / "processed" / "D-01_224"
REPORTS = ROOT / "reports"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(array):
    values = np.asarray(array, dtype=np.float32)
    edge = np.concatenate(
        (values[:11, :].ravel(), values[-11:, :].ravel(), values[11:-11, :11].ravel(), values[11:-11, -11:].ravel())
    )
    counts = np.bincount(np.rint(values * 255).astype(np.uint8).ravel(), minlength=256)
    probabilities = counts[counts > 0] / counts.sum()
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p10": float(np.percentile(values, 10)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "zero_fraction": float(np.mean(values == 0)),
        "black_border_fraction": float(np.mean(edge <= 16 / 255)),
        "entropy": float(-(probabilities * np.log2(probabilities)).sum()),
    }


def make_sheet(rows):
    rng = random.Random(42)
    chosen = []
    panel = Image.new("RGB", (1200, 840), "white")
    pen = ImageDraw.Draw(panel)
    for band, batch in enumerate(("JPEG", "jpg")):
        members = sorted((r for r in rows if r["batch"] == batch), key=lambda r: r["image_id"])
        sample = rng.sample(members, 12)
        pen.text((8, band * 420 + 3), f"D-01 processed {batch}: 12 random images, seed 42", fill="black")
        for i, row in enumerate(sample):
            with Image.open(OUT / f"{row['image_id']}.png") as image:
                thumb = ImageOps.contain(image.convert("L"), (190, 175))
            x = (i % 6) * 200 + (200 - thumb.width) // 2
            y = band * 420 + (i // 6) * 200 + 25
            panel.paste(thumb, (x, y))
            pen.text(((i % 6) * 200 + 3, y + 177), f"{row['image_id']} ({batch})", fill="black")
            chosen.append(
                {
                    "batch": batch,
                    "position": i + 1,
                    "image_id": row["image_id"],
                    "git_commit": row["git_commit"],
                    "python": row["python"],
                    "numpy": row["numpy"],
                    "pillow": row["pillow"],
                }
            )
    panel.save(REPORTS / "processed_contact_sheet.png")
    with (REPORTS / "processed_contact_index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chosen[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    index = read_csv(INDEX)
    if len(index) != 196:
        raise RuntimeError("Expected 196 clean-index rows")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    config_hash = digest(ROOT / "configs" / "baseline_v0.json")
    rows = []
    exceptions = []
    for record in index:
        source = RAW / record["path"]
        with Image.open(source) as image:
            original_width, original_height, mode = image.width, image.height, image.mode
            if mode == "RGB":
                colors = np.asarray(image, dtype=np.int16)
                unequal = bool(np.any(colors[:, :, 0] != colors[:, :, 1]) or np.any(colors[:, :, 0] != colors[:, :, 2]))
                if unequal:
                    exceptions.append(record["image_id"])
            elif mode != "L":
                raise RuntimeError(f"Unexpected image mode {mode}")
            gray = image.convert("L")
            side = max(gray.size)
            square = Image.new("L", (side, side), color=0)
            left = (side - gray.width) // 2
            top = (side - gray.height) // 2
            square.paste(gray, (left, top))
            resized = square.resize((224, 224), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        if pixels.shape != (224, 224) or pixels.min() < 0 or pixels.max() > 1:
            raise RuntimeError("Processed-image shape or range invalid")
        target = OUT / f"{record['image_id']}.npy"
        np.save(target, pixels)
        resized.save(OUT / f"{record['image_id']}.png")
        rows.append(
            {
                "image_id": record["image_id"],
                "batch": record["batch"],
                "label3": record["label3"],
                "processed_npy": str(target.relative_to(ROOT)).replace("\\", "/"),
                "processed_sha256": digest(target),
                "original_width": original_width,
                "original_height": original_height,
                "original_mode": mode,
                "pad_left": left,
                "pad_top": top,
                "pad_side": side,
                "rgb_unequal": int(record["image_id"] in exceptions),
                **metrics(pixels),
                "git_commit": commit,
                "config_sha256": config_hash,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pillow": pillow_version,
            }
        )
    if len(exceptions) != 62:
        raise RuntimeError(f"Unexpected retained RGB exception count: {len(exceptions)}")
    manifest = REPORTS / "processed_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    make_sheet(rows)
    summary = {
        "git_commit": commit,
        "config_sha256": config_hash,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": pillow_version,
        "processed_images": len(rows),
        "rgb_unequal_retained": len(exceptions),
        "output_shape": [224, 224],
        "scaled_range": [0, 1],
        "transform": "PIL RGB/L to L; centered black square pad; 224x224 bilinear; float32 /255",
        "network_input": "Repeat channel 3x; normalize with ImageNet mean/std during ResNet extraction",
    }
    (REPORTS / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
