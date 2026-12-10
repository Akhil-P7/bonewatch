"""Prepare offline visual review and import only enumerated, non-identifying choices."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from adjudication import images
from checkpoint2 import options, previews
from common import OUT, PROC
from PIL import Image, ImageDraw, ImageOps

LOCAL = OUT / "local_only"
FIELDS = [
    "lumbar_spine",
    "conventional_radiograph",
    "burned_in_text",
    "side_marker",
    "ruler",
    "implant_or_hardware",
    "vertebral_fracture",
    "severe_degeneration",
]
TYPES = {"name", "date", "number", "marker", "other"}


def contact(group, name, directory):
    sheet = Image.new("RGB", (1000, ((len(group) + 3) // 4) * 235), "#171b1d")
    draw = ImageDraw.Draw(sheet)
    for i, (key, r) in enumerate(group.iterrows()):
        x, y = i % 4 * 250, i // 4 * 235
        with Image.open(directory / (key + ".png")) as im:
            thumb = ImageOps.contain(im, (245, 206))
            sheet.paste(thumb, (x + (250 - thumb.width) // 2, y))
        draw.text((x + 4, y + 210), f"{key}  {r['view']}", fill="white")
    sheet.save(LOCAL / name)


def run():
    df = images()
    sample = pd.concat([g.sample(30, random_state=42) for _, g in df.groupby("label")])
    singles = pd.read_csv(OUT / "site_sample.csv").image_id
    keys = list(dict.fromkeys([*sample.index, *singles]))
    needed = [k for k in keys if not (LOCAL / "review_images" / (k + ".png")).is_file()]
    if needed:
        previews(df, set(needed))
    for label, g in sample.groupby("label"):
        contact(g, f"quality_class_{label}.png", LOCAL / "review_images")
    panels = []
    for key in keys:
        inputs = "".join(
            options(k, ["yes", "no", "uncertain"] if k != "burned_in_text" else ["yes", "no"]) for k in FIELDS
        )
        inputs += (
            "<fieldset><legend>Burned-in text types</legend>"
            + "".join(f'<label><input type="checkbox" value="{v}">{v}</label>' for v in sorted(TYPES))
            + "</fieldset>"
        )
        panels.append(
            f'<article data-id="{key}"><h3>{key}</h3><a href="review_images/{key}.png"><img loading="lazy" '
            f'src="review_images/{key}.png"></a>{inputs}</article>'
        )
    template = Path(__file__).with_name("local_review.html").read_text(encoding="utf-8")
    page = (
        template[: template.index("<h1>")]
        + (
            '<h1>LUMOS image quality review</h1><header><button id="save">Save coded selections</button> '
            '<span id="status"></span></header><p>Review the 90 sampled radiographs first. '
            'Additional checkpoint images '
            "follow. Use uncertain where a finding cannot be judged. If identifying text is suspected, stop and report "
            "the release image ID only. Never transcribe the text. The page saves choices on this device.</p>"
        )
        + "".join(panels)
        + template[template.index("<script>") :]
    )
    (LOCAL / "task7.html").write_text(
        page.replace("d10-cp2-v1", "d10-quality-v1").replace("d10-checkpoint2-review.json", "task7_selections.json"),
        encoding="utf-8",
    )
    source = LOCAL / "task7_selections.json"
    saved = json.loads(source.read_text(encoding="utf-8-sig")) if source.exists() else {}
    if set(saved) - set(keys):
        raise ValueError("Unrecognized review image")
    # Preserve previously committed, validated codes on a clean checkout.
    dest = OUT / "visual_review.csv"
    prior = pd.read_csv(dest, keep_default_na=False).set_index("image_id") if dest.exists() else pd.DataFrame()
    output = []
    for key in keys:
        values = saved.get(key, {})
        if not values and key in prior.index:
            values = {k: prior.at[key, k] for k in FIELDS}
            values["types"] = prior.at[key, "text_types"].split("|") if prior.at[key, "text_types"] else []
        if set(values) - (set(FIELDS) | {"types"}):
            raise ValueError("Unexpected review field")
        row = dict(dataset="D-10", image_id=key, label=df.at[key, "label"], in_class_sample=key in sample.index)
        for f in FIELDS:
            v = values.get(f) or "pending"
            valid = {"yes", "no", "pending"} if f == "burned_in_text" else {"yes", "no", "uncertain", "pending"}
            if v not in valid:
                raise ValueError("Unrecognized review code")
            row[f] = v
        types = values.get("types", [])
        if not isinstance(types, list) or set(types) - TYPES or (row["burned_in_text"] == "yes") != bool(types):
            raise ValueError("Review text presence and categories disagree")
        row["text_types"] = "|".join(sorted(set(types)))
        output.append(row)
    result = pd.DataFrame(output)
    result.to_csv(dest, index=False)
    freq = []
    for c, g in result[result.in_class_sample].groupby("label"):
        reviewed = g.burned_in_text.isin(["yes", "no"]).sum()
        yes = g.burned_in_text.eq("yes").sum()
        freq.append(
            dict(
                dataset="D-10",
                label=c,
                sampled=len(g),
                reviewed=reviewed,
                pending=len(g) - reviewed,
                text_present=yes if reviewed else None,
                fraction=yes / reviewed if reviewed else None,
            )
        )
    pd.DataFrame(freq).to_csv(OUT / "burned_in_by_class.csv", index=False)
    from task07_review_summary import summarize

    summarize(result)


def processed_sheet():
    df = images()
    sample = pd.concat(
        [g.sample(2, random_state=42) for _, g in df.loc[~df.drop_for_training].groupby(["label", "view"])]
    )
    directory = LOCAL / "processed_previews"
    directory.mkdir(exist_ok=True)
    for key, r in sample.iterrows():
        with Image.open(PROC / str(r.patient_id) / (key + ".png")) as im:
            a = np.asarray(im).astype("float32")
        lo, hi = np.percentile(a, [1, 99])
        im = Image.fromarray(np.uint8(np.clip((a - lo) / max(1, hi - lo), 0, 1) * 255))
        im.thumbnail((600, 600))
        im.save(directory / (key + ".png"))
    contact(sample, "processed_orientation.png", directory)


if __name__ == "__main__":
    run()
