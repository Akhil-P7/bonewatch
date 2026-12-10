"""Apply the owner's checkpoint decisions without changing archived header evidence."""

from pathlib import PurePosixPath

import pandas as pd
from common import OUT
from task06_duplicates import records

DYNAMIC = {"lumos_x_312_3", "lumos_x_312_4"}
REJECTED = {("lumos_x_081_2", "lumos_x_446_2"), ("lumos_x_681_2", "lumos_x_729_2")}
VERDICT = "No cross-patient duplicates after visual review of all candidates (0 exact, 2 near-candidates rejected)."


def images():
    frame = records().rename(columns={"view": "header_view"})
    if set(frame.index[frame.header_view.eq("NOT FOUND")]) != DYNAMIC:
        raise ValueError("Missing header views differ from the adjudicated images")
    frame["view"] = frame.header_view.mask(frame.index.isin(DYNAMIC), "lateral")
    frame["view_variant"] = "standard"
    frame.loc[list(DYNAMIC), "view_variant"] = "dynamic_lateral"
    frame["drop_for_training"] = frame.index.isin(DYNAMIC)
    standard = frame.loc[~frame.drop_for_training].copy()
    standard["number"] = standard.index.str.rsplit("_", n=1).str[-1].astype(int)
    ordered = standard.sort_values("number")
    repeated = ordered.duplicated(["patient_id", "view"])
    frame.loc[ordered.index[repeated], "drop_for_training"] = True
    return frame


def run():
    frame = images()
    listing = pd.read_csv(OUT / "manifest.csv")
    keys = [PurePosixPath(s).stem for s in listing.member_path]
    for field in ("header_view", "view", "view_variant", "drop_for_training"):
        listing[field] = frame[field].reindex(keys).to_numpy()
    listing.to_csv(OUT / "manifest.csv", index=False)
    decisions = [
        ("081/446", "not duplicates"),
        ("681/729", "not duplicates (different lateral posture)"),
        ("lumos_x_312_3 and lumos_x_312_4", "dynamic lateral views (flexion/extension)"),
    ]
    pd.DataFrame(decisions, columns=["item", "decision"]).assign(
        reviewer="Project owner (visual review); Codex (transcription)",
        date="2026-12-10",
        method="visual review on local page; decisions entered manually via instructions (no JSON export)",
    ).to_csv(OUT / "visual_review_decisions.csv", index=False)
    pairs = pd.read_csv(OUT / "near_candidates.csv")
    if set(zip(pairs.image_a, pairs.image_b)) != REJECTED:
        raise ValueError("Candidate list changed since review")
    from review_decisions import import_review

    import_review()
