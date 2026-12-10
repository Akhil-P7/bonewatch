"""Compare decoded pixels and perceptual hashes locally. Human judgements are separate."""

import hashlib
import io
import json
import logging
import time
import warnings
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import imagehash
import numpy as np
import pandas as pd
from common import CONFIG, OUT, ZIPS
from PIL import Image
from pydicom.pixels import pixel_array
from task03_site import image_entries

LOCAL = OUT / "local_only"
CLASSES = ["normal", "osteopenia", "osteoporosis"]


def records():
    meta = pd.read_csv(OUT / "dicom_metadata.csv").set_index("image_id", verify_integrity=True)
    listing = pd.DataFrame(image_entries())[["dataset", "member_path", "sha256", "zip_name"]]
    listing["image_id"] = [PurePosixPath(s).stem for s in listing.member_path]
    listing["patient_id"] = listing.image_id.str.split("_").str[2].astype(int)
    clinical = pd.read_csv(OUT / "linkage_report.csv").set_index("patient_id", verify_integrity=True)
    listing["label"] = listing.patient_id.map(clinical.Osteoporosis)
    df = listing.set_index("image_id", verify_integrity=True).join(
        meta.drop(columns=["dataset", "patient_id"], errors="ignore"), validate="one_to_one"
    )
    if len(df) != 1616 or df[["label", "Modality"]].isna().any().any():
        raise ValueError("Incomplete clinical/image join")
    return df


def scan(df):
    thumbs = LOCAL / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    cache = LOCAL / "hash_chunks"
    cache.mkdir(exist_ok=True)

    def chunk(job):
        archive, group = job
        key = hashlib.sha256((Path(__file__).read_text() + group.to_csv()).encode()).hexdigest()
        target = cache / (key + ".json")
        if target.is_file() and all((thumbs / (i + ".png")).is_file() for i in group.index):
            return json.loads(target.read_text())
        output = []
        with ZipFile(ZIPS / archive) as z:
            for row in group.itertuples():
                # Decode the pixel module only. No diagnostic strings or free-text headers are exported.
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pixels = pixel_array(io.BytesIO(z.read(row.member_path)), raw=True)
                except Exception:
                    raise RuntimeError(f"Pixel decode failed at {row.Index}; audit paused without exclusion.") from None
                if pixels.ndim != 2 or pixels.dtype.kind not in "ui" or pixels.dtype.itemsize > 2:
                    raise ValueError(f"Unexpected pixel format at {row.Index}")
                raw = np.ascontiguousarray(pixels, dtype=pixels.dtype.newbyteorder("<"))
                sha = hashlib.sha256(memoryview(raw)).hexdigest()
                slope = 1.0 if row.RescaleSlope == "NOT FOUND" else float(row.RescaleSlope)
                intercept = 0.0 if row.RescaleIntercept == "NOT FOUND" else float(row.RescaleIntercept)
                if slope == 0 or row.PhotometricInterpretation not in {"MONOCHROME1", "MONOCHROME2"}:
                    raise ValueError(f"Invalid grayscale transform at {row.Index}")
                lo, hi = np.percentile(raw, [1, 99])
                # A linear rescale cancels under percentile normalization except for its sign.
                low = int(raw.min())
                levels = np.arange(low, int(raw.max()) + 1, dtype=np.float64)
                table = np.clip((levels - lo) / max(hi - lo, 1.0), 0, 1)
                if (slope < 0) != (row.PhotometricInterpretation == "MONOCHROME1"):
                    table = 1 - table
                gray = Image.fromarray(np.rint(255 * table).astype("uint8")[raw.astype("int32") - low])
                square = gray.resize((256, 256), Image.Resampling.LANCZOS)
                ph = str(imagehash.phash(square))
                dh = str(imagehash.dhash(square))
                gray.thumbnail((256, 256), Image.Resampling.LANCZOS)
                gray.save(thumbs / (row.Index + ".png"))
                output.append(
                    dict(
                        dataset=CONFIG["dataset"],
                        image_id=row.Index,
                        patient_id=row.patient_id,
                        label=row.label,
                        shape=f"{raw.shape[0]}x{raw.shape[1]}",
                        dtype=raw.dtype.str,
                        pixel_sha256=sha,
                        phash=ph,
                        dhash=dh,
                        rescaled_mean=float(raw.mean() * slope + intercept),
                        rescaled_sd=float(raw.std() * abs(slope)),
                        rescaled_p01=min(lo * slope + intercept, hi * slope + intercept),
                        rescaled_p99=max(lo * slope + intercept, hi * slope + intercept),
                    )
                )
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(output))
        temp.replace(target)
        return output

    jobs = [
        (archive, group.iloc[i : i + 12])
        for archive, group in df.groupby("zip_name", sort=False)
        for i in range(0, len(group), 12)
    ]
    start = time.monotonic()
    output = chunk(jobs[0])
    estimate = (time.monotonic() - start) * len(df) / len(output)
    print(f"Single-worker upper estimate: {estimate / 60:.1f} minutes; using 3 workers.", flush=True)
    if estimate > 3600:
        raise RuntimeError("Single-worker estimate exceeds one hour; request guidance")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for part in pool.map(chunk, jobs[1:]):
            output.extend(part)
            if len(output) // 120 != (len(output) - len(part)) // 120:
                print("Saved signatures:", len(output), flush=True)
    result = pd.DataFrame(output)
    result.to_csv(OUT / "pixel_signatures.csv", index=False)
    return result


def compare(df, sig):
    import heapq
    from itertools import combinations

    sig = sig.set_index("image_id").loc[df.index]
    ids = list(sig.index)
    patients = sig.patient_id.to_numpy()
    ph = np.array([int(v, 16) for v in sig.phash], dtype=np.uint64)
    dh = np.array([int(v, 16) for v in sig.dhash], dtype=np.uint64)
    exact = set()
    for _, g in sig.groupby(["shape", "dtype", "pixel_sha256"]):
        exact.update(tuple(sorted(p)) for p in combinations(g.index, 2))
    histogram = np.zeros((65, 65), dtype="int64")
    closest = []
    strict = []
    for i, a in enumerate(ids):
        js = np.flatnonzero(patients[i + 1 :] != patients[i]) + i + 1
        pdist = np.bitwise_count(ph[i] ^ ph[js])
        ddist = np.bitwise_count(dh[i] ^ dh[js])
        np.add.at(histogram, (pdist, ddist), 1)
        # Stable tie break by image order after total, maximum, and pHash distances.
        ranks = np.lexsort((js, pdist, np.maximum(pdist, ddist), pdist.astype(int) + ddist))
        for k in ranks[:30]:
            p, d = int(pdist[k]), int(ddist[k])
            closest.append((p + d, max(p, d), p, i, int(js[k]), d))
        closest = heapq.nsmallest(30, closest)
        for k in np.flatnonzero((pdist <= 6) & (ddist <= 6)):
            strict.append((a, ids[js[k]], int(pdist[k]), int(ddist[k])))
    dist = pd.DataFrame(
        [(CONFIG["dataset"], p, d, int(histogram[p, d])) for p, d in zip(*np.nonzero(histogram))],
        columns=["dataset", "phash_distance", "dhash_distance", "cross_patient_pairs"],
    )
    dist.to_csv(OUT / "hamming_distribution.csv", index=False)

    def pair(a, b, p, d):
        return dict(
            dataset=CONFIG["dataset"],
            image_a=a,
            image_b=b,
            label_a=CLASSES[int(sig.at[a, "label"])],
            label_b=CLASSES[int(sig.at[b, "label"])],
            phash_distance=p,
            dhash_distance=d,
            exact_pixels=tuple(sorted((a, b))) in exact,
            strict_candidate=p <= 6 and d <= 6,
        )

    nearest = pd.DataFrame([pair(ids[i], ids[j], p, d) for _, _, p, i, j, d in closest])
    nearest.to_csv(OUT / "closest30.csv", index=False)
    candidates = pd.DataFrame([pair(*args) for args in strict], columns=nearest.columns)
    candidates.to_csv(OUT / "near_candidates.csv", index=False)
    cols = ["dataset", "image_a", "image_b", "same_patient", "label_agrees"]
    exactrows = [
        [
            CONFIG["dataset"],
            a,
            b,
            bool(sig.at[a, "patient_id"] == sig.at[b, "patient_id"]),
            bool(sig.at[a, "label"] == sig.at[b, "label"]),
        ]
        for a, b in sorted(exact)
    ]
    pd.DataFrame(exactrows, columns=cols).to_csv(OUT / "exact_pixel_pairs.csv", index=False)
    # Log all same-patient combinations for the 3/4-image groups, keeping repeat and view distinct.
    extra = []
    for patient, g in df.groupby("patient_id"):
        if len(g) <= 2:
            continue
        for a, b in combinations(g.index, 2):
            i, j = ids.index(a), ids.index(b)
            va, vb = g.at[a, "view"], g.at[b, "view"]
            extra.append(
                dict(
                    dataset=CONFIG["dataset"],
                    patient_id=patient,
                    image_a=a,
                    image_b=b,
                    view_a=va,
                    view_b=vb,
                    same_decoded_pixels=tuple(sorted((a, b))) in exact,
                    phash_distance=int(ph[i] ^ ph[j]).bit_count(),
                    dhash_distance=int(dh[i] ^ dh[j]).bit_count(),
                    view_relation=("same" if va == vb else "different") if "NOT FOUND" not in (va, vb) else "unknown",
                    timing="not assessed under privacy decision 2",
                )
            )
    pd.DataFrame(extra).to_csv(OUT / "extra_image_pairs.csv", index=False)
    summary = dict(
        dataset=CONFIG["dataset"],
        images=len(df),
        patients=int(df.patient_id.nunique()),
        cross_patient_pairs=int(histogram.sum()),
        exact_pairs=len(exact),
        exact_cross_patient=sum(not r[3] for r in exactrows),
        exact_cross_patient_discordant=sum(not r[3] and not r[4] for r in exactrows),
        strict_cross_patient_candidates=len(strict),
        review_status="pending local visual review",
    )
    (OUT / "duplicate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)


def run():
    logging.getLogger("pydicom").disabled = True
    df = records()
    compare(df, scan(df))


if __name__ == "__main__":
    run()
