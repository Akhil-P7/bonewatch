"""Stream radiographs to full-range integer PNGs with area-weighted resizing."""

import hashlib
import io
import json
import logging
import shutil
import time
import warnings
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd
from adjudication import images
from common import OUT, PROC, ZIPS
from PIL import Image
from pydicom.pixels import pixel_array
from scipy.sparse import csr_matrix


@lru_cache(maxsize=256)
def area_weights(source, target):
    edges = np.linspace(0, source, target + 1)
    starts = np.floor(edges[:-1]).astype(int)
    ends = np.ceil(edges[1:]).astype(int)
    out = np.repeat(np.arange(target), ends - starts)
    positions = np.arange(len(out)) + np.repeat(starts - np.r_[0, np.cumsum(ends - starts)[:-1]], ends - starts)
    weights = (np.minimum(positions + 1, edges[out + 1]) - np.maximum(positions, edges[out])) * target / source
    return csr_matrix((weights.astype("float32"), (out, positions)), shape=(target, source))


def encode(row, archive):
    raw = archive.read(row.member_path)
    if hashlib.sha256(raw).hexdigest() != row.sha256:
        raise ValueError(f"Source digest mismatch at {row.Index}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pixel_array(io.BytesIO(raw), raw=True)
    rows, cols = a.shape
    h, w = [round(1024 * x / max(rows, cols)) for x in (rows, cols)]
    arr = (area_weights(cols, w) @ (area_weights(rows, h) @ a.astype("float32")).T).T
    slope = 1 if row.RescaleSlope == "NOT FOUND" else float(row.RescaleSlope)
    intercept = 0 if row.RescaleIntercept == "NOT FOUND" else float(row.RescaleIntercept)
    ceiling = (2 ** int(row.BitsStored) - 1) * slope + intercept
    arr = arr * slope + intercept
    if row.PhotometricInterpretation == "MONOCHROME1":
        arr = ceiling + intercept - arr
    arr = np.rint(arr)
    if arr.min() < 0 or arr.max() > 65535:
        raise ValueError(f"Rescaled intensity unrepresentable at {row.Index}")
    buffer = io.BytesIO()
    Image.fromarray(arr.astype("uint16")).save(buffer, format="PNG", compress_level=1)
    data = buffer.getvalue()
    spacing = row.PixelSpacing if row.PixelSpacing != "NOT FOUND" else row.ImagerPixelSpacing
    new = "NOT FOUND"
    if spacing != "NOT FOUND":
        dy, dx = map(float, spacing.split("\\"))
        new = f"{dy * rows / h:.12g}\\{dx * cols / w:.12g}"
    entry = dict(
        dataset="D-10",
        image_id=row.Index,
        patient_id=row.patient_id,
        zip_name=row.zip_name,
        member_path=row.member_path,
        source_sha256=row.sha256,
        orig_rows=rows,
        orig_cols=cols,
        orig_pixel_spacing=spacing,
        new_rows=h,
        new_cols=w,
        new_pixel_spacing=new,
        header_view=row.header_view,
        view=row.view,
        view_variant=row.view_variant,
        drop_for_training=bool(row.drop_for_training),
        photometric=row.PhotometricInterpretation,
        png_sha256=hashlib.sha256(data).hexdigest(),
        png_bytes=len(data),
    )
    return data, entry


def run():
    logging.getLogger("pydicom").disabled = True
    df = images()
    if any(PROC.is_relative_to(p) for p in (ZIPS, ZIPS.parent)):
        raise ValueError("Derivative may not overlap raw sources")
    PROC.mkdir(parents=True, exist_ok=True)
    manifest = PROC / "processed_manifest.csv"
    if manifest.exists():
        prior = pd.read_csv(manifest).set_index("image_id", verify_integrity=True)
        if set(prior.index) != set(df.index):
            raise ValueError("Unexpected derivative population")
        for r in prior.itertuples():
            path = PROC / str(r.patient_id) / (r.Index + ".png")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != r.png_sha256:
                raise ValueError(f"Derivative verification failed at {r.Index}")
            if (
                r.source_sha256 != df.at[r.Index, "sha256"]
                or r.drop_for_training != df.at[r.Index, "drop_for_training"]
            ):
                raise ValueError(f"Stale derivative manifest at {r.Index}")
        shutil.copyfile(manifest, OUT / manifest.name)
        return
    start = time.monotonic()
    sample = df.sample(20, random_state=42)
    total = 0
    for name, group in sample.groupby("zip_name"):
        with ZipFile(ZIPS / name) as archive:
            for r in group.itertuples():
                total += len(encode(r, archive)[0])
    estimate = round(total / 20 * len(df))
    minutes = (time.monotonic() - start) / 20 * len(df) / 60
    free = shutil.disk_usage(PROC).free
    guard = dict(
        dataset="D-10",
        sample_images=20,
        sample_bytes=total,
        estimated_bytes=estimate,
        estimated_minutes=minutes,
        free_bytes_before=free,
        reserve_bytes=3_000_000_000,
    )
    guardfile = OUT / "derivative_size.json"
    guardfile.write_text(json.dumps(guard, indent=2) + "\n")
    print(f"20-image estimate {estimate:,} bytes, {minutes:.1f} minutes; {free:,} bytes free", flush=True)
    if free - estimate < guard["reserve_bytes"] or minutes > 60:
        raise RuntimeError("Sample estimate exceeds disk or time limit")
    entries = []
    for name, group in df.groupby("zip_name"):
        with ZipFile(ZIPS / name) as archive:
            for r in group.itertuples():
                data, entry = encode(r, archive)
                path = PROC / str(r.patient_id) / (r.Index + ".png")
                path.parent.mkdir(exist_ok=True)
                if shutil.disk_usage(PROC).free - len(data) < guard["reserve_bytes"]:
                    raise RuntimeError("Disk reserve reached")
                temp = path.with_suffix(".tmp")
                temp.write_bytes(data)
                temp.replace(path)
                entries.append(entry)
        print(f"Processed {len(entries)}/{len(df)}", flush=True)
    pd.DataFrame(entries).to_csv(manifest, index=False)
    shutil.copyfile(manifest, OUT / manifest.name)
    guard.update(
        images=len(entries),
        png_bytes=sum(x["png_bytes"] for x in entries),
        directory_bytes=sum(p.stat().st_size for p in PROC.rglob("*") if p.is_file()),
        free_bytes_after=shutil.disk_usage(PROC).free,
    )
    guardfile.write_text(json.dumps(guard, indent=2) + "\n")


if __name__ == "__main__":
    run()
