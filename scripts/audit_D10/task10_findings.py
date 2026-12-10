"""Render field-specific visual denominators and acquisition findings for synthesis."""

import pandas as pd
from common import OUT


def extended_findings():
    v = pd.read_csv(OUT / "visual_findings_by_class.csv")
    lines = [
        "### Visual observations and field of view",
        "Akhil Pandey coded the offline review. Frequencies below use only yes/no responses within the "
        "seeded 30-per-class sample. "
        "Supplemental checkpoint images contribute only to the privacy list. Unanswered responses and "
        "uncertain judgments stay outside the denominators.",
        "| Finding | Normal | Osteopenia | Osteoporosis | Exploratory p |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, g in v.groupby("finding", sort=False):
        vals = [
            f"{int(r.present)}/{r.reviewed} ({r.percent:.1f}%)" if r.reviewed else "Unreviewed"
            for r in g.sort_values("label").itertuples()
        ]
        p = g.p_value.iloc[0]
        lines.append("| " + " | ".join([name, *vals, "No variation" if pd.isna(p) else f"{p:.3f}"]) + " |")
    possible = pd.read_csv(OUT / "possible_identifying_text.csv").image_id
    lines += [
        "",
        "Possible identifying text (release image IDs only): " + ", ".join(possible) + ".",
        "",
        "The 90-image sample has limited power. Text types use all images reviewed for text as the "
        "denominator. Tests use Monte Carlo Fisher tests with 49,999 draws and no multiplicity adjustment.",
        "",
        "The detector flagged 2/1,616 images (normal 0, osteopenia 2, osteoporosis 0). Both are patient "
        "013, one AP and one lateral, at station_A. "
        "The owner confirmed the AP example on the local page. Its paired lateral is inferred from geometry. "
        "The rule requires CR/DX, height ≥550 mm and height/width ≥1.5. The flagged fields are "
        "approximately 761 mm high; all remaining fields are at most 434 mm. "
        "Repeated edge marks and horizontal brightness changes are recorded as supportive, nonspecific cues. "
        "A ruler was recorded for the known example. Image-level Fisher p=0.341; patient-level p=1.000. "
        "One positive patient precludes estimating a patient-held-out image-type recognition AUROC.",
        "",
        "The local comparison sheet contains both detections and 20 seed-42 non-detections. This is a "
        "geometry screen with one visually confirmed positive; sensitivity to cropped or unusually scaled "
        "whole-spine acquisitions is unknown. "
        "Future options are to exclude the flagged acquisitions, to crop and validate a lumbar region, or "
        "to retain them and balance image_type where feasible. The two positives belong to one patient "
        "and cannot be distributed over five patient-disjoint test folds. No acquisition-type exclusion "
        "or cropping was applied.",
        "",
        "Across sex/region groups, BMD and regional T are strongly rank-correlated yet have discordant pairs. "
        "[Pair counts and correlations](dxa_consistency.csv). Regional T vs age and Z vs age for all six "
        "definitions, plus released T vs age and BMI, are in [correlations.csv](correlations.csv). "
        "No released scalar Z exists. Thresholding L1–L4 T disagrees with 46/802 observed released "
        "classes; the six-region minimum disagrees with 131/802.",
    ]
    return "\n".join(lines)
