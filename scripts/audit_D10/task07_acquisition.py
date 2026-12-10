"""Flag unusually long spine acquisitions from physical field of view and image cues."""

import numpy as np
import pandas as pd
from adjudication import images
from common import OUT
from PIL import Image
from scipy.signal import find_peaks
from scipy.stats import fisher_exact
from task07_visual import contact


def cues(path):
    # The thumbnail is polarity-corrected. Summarize repeated bright edge marks
    # and horizontal intensity discontinuities without recognizing any text.
    with Image.open(path) as im:
        a = np.asarray(im, dtype=float) / 255
    width = max(3, round(a.shape[1] * 0.12))
    edges = np.column_stack([a[:, :width], a[:, -width:]])
    trace = np.quantile(edges, 0.95, axis=1)
    peaks = find_peaks(trace, prominence=0.15, distance=2)[0]
    jumps = np.abs(np.diff(np.median(a[:, width:-width], axis=1)))
    return len(peaks), float(np.max(jumps))


def run():
    df = images()
    delta = df.PixelSpacing.where(df.PixelSpacing.ne("NOT FOUND"), df.ImagerPixelSpacing)
    height = df.Rows * pd.to_numeric(delta.str.split("\\").str[0], errors="raise")
    aspect = df.Rows / df.Columns
    local = OUT / "local_only"
    audit = pd.DataFrame({"dataset": "D-10", "height_mm": height, "aspect_ratio": aspect}, index=df.index)
    audit[["edge_peaks", "largest_row_jump"]] = [cues(local / "thumbs" / (i + ".png")) for i in df.index]
    # Guard against narrow collimated lumbar views. Cues support interpretation;
    # standalone edges, station, marker or a missing body-part header are nonspecific.
    eligible = df.Modality.isin(["CR", "DX"]) & aspect.ge(1.5)
    flagged = eligible & height.ge(550)
    audit["image_type"] = np.where(flagged, "full_spine", "standard_lumbar")
    audit["body_part_header"] = df.BodyPartExamined
    if audit.at["lumos_x_013_1", "image_type"] != "full_spine":
        raise ValueError("Owner-confirmed full-spine example missed")
    audit.to_csv(OUT / "image_type_evidence.csv")
    for name in ["manifest.csv", "dicom_metadata.csv"]:
        f = pd.read_csv(OUT / name, dtype=str, keep_default_na=False)
        if name == "manifest.csv":
            keys = f.member_path.str.rsplit("/", n=1).str[-1].str.replace(r"\.[^.]+$", "", regex=True)
            f["image_type"] = keys.map(audit.image_type).where(
                f.member_kind.eq("dicom_named_file") & f.is_sidecar.eq("False")
            )
        else:
            f["image_type"] = f.image_id.map(audit.image_type)
        f.to_csv(OUT / name, index=False)
    sel = pd.concat([g.sample(min(20, len(g)), random_state=42) for _, g in audit.groupby("image_type")])
    contact(df.loc[sel.index], "full_spine_comparison.png", local / "thumbs")
    sel[["dataset", "image_type"]].to_csv(OUT / "image_type_sheet_index.csv")
    joined = df.drop(columns="image_type", errors="ignore").join(audit.image_type)
    counts = joined.groupby(["label", "view", "station_code", "image_type"]).size().rename("images").reset_index()
    counts.insert(0, "dataset", "D-10")
    counts.to_csv(OUT / "image_type_counts.csv", index=False)
    # Fisher-Freeman-Halton exact test when there are only two positives.
    from scipy.stats import MonteCarloMethod

    t = pd.crosstab(joined.image_type, joined.label)
    p1 = fisher_exact(t, method=MonteCarloMethod(n_resamples=49999, rng=np.random.default_rng(42))).pvalue
    patients = joined.groupby("patient_id").agg(
        label=("label", "first"), positive=("image_type", lambda v: v.eq("full_spine").any())
    )
    p2 = fisher_exact(
        pd.crosstab(patients.positive, patients.label),
        method=MonteCarloMethod(n_resamples=49999, rng=np.random.default_rng(42)),
    ).pvalue
    pd.DataFrame(
        [
            dict(dataset="D-10", unit=unit, p_value=p, method="Fisher Monte Carlo; 49999 draws, seed 42")
            for unit, p in [("image", p1), ("patient", p2)]
        ]
    ).to_csv(OUT / "image_type_tests.csv", index=False)
