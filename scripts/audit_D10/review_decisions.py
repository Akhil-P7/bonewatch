"""Import only coded review choices. No narrative fields or image uploads."""

import argparse
import json
from pathlib import Path

import pandas as pd
from common import CONFIG, OUT


def import_review(path=None):
    exact = pd.read_csv(OUT / "exact_pixel_pairs.csv")
    nearest = pd.read_csv(OUT / "closest30.csv")
    strict = pd.read_csv(OUT / "near_candidates.csv")
    pairs = pd.concat([nearest, strict], ignore_index=True).drop_duplicates(["image_a", "image_b"])
    sites = pd.read_csv(OUT / "site_sample.csv")
    reviewed_pairs, individual = [], []
    ids = set(sites.image_id)
    pair_keys = {f"{r.image_a}|{r.image_b}" for r in pairs.itertuples()}
    source = OUT / "local_only" / "checkpoint2_selections.json"
    if path is None and source.exists():
        path = source
    data = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(data, dict) or set(data) - (ids | pair_keys):
        raise ValueError("Unexpected review key; nothing imported")
    from adjudication import DYNAMIC, REJECTED

    for a, b in REJECTED:
        data[f"{a}|{b}"] = {"same_radiograph": "no"}
    for key in sorted(ids):
        v = data.get(key, dict(lumbar_spine="", visual_view="", burned_in_text="", types=[]))
        if key in DYNAMIC:
            v["visual_view"] = "lateral"
        if (
            set(v) != {"lumbar_spine", "visual_view", "burned_in_text", "types"}
            or v["lumbar_spine"] not in {"", "yes", "no", "uncertain"}
            or v["visual_view"] not in {"", "AP", "lateral", "other", "uncertain"}
            or v["burned_in_text"] not in {"", "yes", "no"}
            or not isinstance(v["types"], list)
            or set(v["types"]) - {"name", "date", "number", "marker", "other"}
            or (v["burned_in_text"] == "yes") != bool(v["types"])
        ):
            raise ValueError("Invalid review category; nothing imported")
        individual.append(
            dict(
                dataset=CONFIG["dataset"],
                image_id=key,
                lumbar_spine=v["lumbar_spine"] or "pending",
                visual_view=v["visual_view"] or "pending",
                burned_in_text=v["burned_in_text"] or "pending",
                text_types="|".join(sorted(set(v["types"]))),
            )
        )
    detected = [
        dict(dataset=CONFIG["dataset"], image_a=r.image_a, image_b=r.image_b, evidence="identical decoded pixels")
        for r in exact.itertuples()
        if not r.same_patient
    ]
    for r in pairs.itertuples():
        v = data.get(f"{r.image_a}|{r.image_b}", {"same_radiograph": ""})
        if set(v) != {"same_radiograph"} or v["same_radiograph"] not in {"", "yes", "no", "uncertain"}:
            raise ValueError("Invalid pair review category; nothing imported")
        verdict = v["same_radiograph"] or "pending"
        reviewed_pairs.append(
            dict(
                dataset=CONFIG["dataset"],
                image_a=r.image_a,
                image_b=r.image_b,
                strict_candidate=r.strict_candidate,
                visual_match=verdict,
            )
        )
        if r.strict_candidate and verdict == "yes" and not r.exact_pixels:
            detected.append(
                dict(
                    dataset=CONFIG["dataset"],
                    image_a=r.image_a,
                    image_b=r.image_b,
                    evidence="both hashes and visual confirmation",
                )
            )
    if path and path.resolve() != source.resolve():
        source.write_text(json.dumps(data, indent=2), encoding="utf-8")
    pd.DataFrame(reviewed_pairs).to_csv(OUT / "pair_review.csv", index=False)
    pd.DataFrame(individual).to_csv(OUT / "site_visual_review.csv", index=False)
    pd.DataFrame(detected, columns=["dataset", "image_a", "image_b", "evidence"]).to_csv(
        OUT / "duplicate_pairs.csv", index=False
    )
    summary = json.loads((OUT / "duplicate_summary.json").read_text())
    candidates = [r for r in reviewed_pairs if r["strict_candidate"]]
    summary["near_visually_confirmed"] = sum(r["visual_match"] == "yes" for r in candidates)
    summary["near_awaiting_review"] = sum(r["visual_match"] in {"pending", "uncertain"} for r in candidates)
    summary["review_status"] = (
        "no strict candidates"
        if not candidates
        else "strict candidate review pending"
        if summary["near_awaiting_review"]
        else "strict candidate review complete"
    )
    (OUT / "duplicate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("review", nargs="?", type=Path)
    import_review(parser.parse_args().review)
