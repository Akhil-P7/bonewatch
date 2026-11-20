"""Audit step 1: list every image with its hash, size and a perceptual hash.

Usage:  python -m bonewatch.data.inventory D-01 [--root path/to/images]

Output: data/interim/<ID>/inventory.csv  and a printed summary.
The label is taken from the image's parent folder name; check this is right for
each dataset (Dataset_Audit check 2) and override with --label-from if not.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from bonewatch.paths import interim_dir, raw_dir

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _hash_pair(img: Image.Image) -> tuple[str, str]:
    g = ImageOps.grayscale(img) if img.mode not in ("L", "I;16") else img.convert("L")
    return str(imagehash.phash(g)), str(imagehash.phash(ImageOps.mirror(g)))


def build_inventory(root: Path, label_from: str = "parent") -> pd.DataFrame:
    rows = []
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
    for p in tqdm(files, desc="inventory"):
        rel = p.relative_to(root).as_posix()
        label = p.parent.name if label_from == "parent" else ""
        row = {"rel_path": rel, "label": label, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        try:
            with Image.open(p) as im:
                im.load()
                row.update(width=im.width, height=im.height, mode=im.mode)
                row["phash"], row["phash_flip"] = _hash_pair(im)
        except Exception as e:  # unreadable or corrupt file: record, do not crash
            row["error"] = repr(e)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    out = {"n_images": len(df), "per_label": df["label"].value_counts().to_dict()}
    out["n_unreadable"] = int(df["error"].notna().sum()) if "error" in df else 0
    dup = df[df.duplicated("sha256", keep=False)]
    out["n_exact_duplicate_images"] = len(dup)
    out["n_exact_duplicate_groups"] = dup["sha256"].nunique()
    if {"width", "height"} <= set(df.columns):
        res = df.assign(res=df["width"].astype("Int64").astype(str) + "x" + df["height"].astype("Int64").astype(str))
        out["resolution_by_label"] = pd.crosstab(res["label"], res["res"]).to_dict("index")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset_id")
    ap.add_argument("--root", type=Path, default=None, help="image folder (default data/raw/<ID>)")
    ap.add_argument("--label-from", choices=["parent", "none"], default="parent")
    a = ap.parse_args()
    root = a.root or raw_dir(a.dataset_id)
    if not root.exists():
        raise SystemExit(f"{root} does not exist. Download the dataset first (docs/DATA_ACCESS.md).")
    df = build_inventory(root, a.label_from)
    out = interim_dir(a.dataset_id) / "inventory.csv"
    df.to_csv(out, index=False)
    s = summarise(df)
    print(f"\nWrote {out}")
    print(f"Images: {s['n_images']}   unreadable: {s['n_unreadable']}")
    print(f"Exact duplicates: {s['n_exact_duplicate_images']} images in {s['n_exact_duplicate_groups']} groups")
    print("Per label:", s["per_label"])
    print("Log these numbers in the workbook: Dataset_Audit checks 4 and 6.")


if __name__ == "__main__":
    main()
