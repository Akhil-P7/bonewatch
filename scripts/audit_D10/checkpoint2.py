"""Build the local-only review sheets and summarize numerical evidence at Checkpoint 2."""

import io
import json
import logging
import warnings
from html import escape
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from common import CONFIG, OUT, ZIPS
from PIL import Image, ImageDraw, ImageOps
from pydicom.pixels import pixel_array
from task06_duplicates import LOCAL, records


def render_preview(raw, row):
    slope = 1.0 if row.RescaleSlope == "NOT FOUND" else float(row.RescaleSlope)
    intercept = 0.0 if row.RescaleIntercept == "NOT FOUND" else float(row.RescaleIntercept)
    plane = raw.astype("float32") * slope + intercept
    if row.PhotometricInterpretation == "MONOCHROME1":
        plane = -plane
    lo, hi = np.percentile(plane, [1, 99])
    image = Image.fromarray(np.uint8(np.rint(np.clip((plane - lo) / max(hi - lo, 1e-8), 0, 1) * 255)))
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    return image


def previews(df, selected):
    dest = LOCAL / "review_images"
    dest.mkdir(parents=True, exist_ok=True)
    logging.getLogger("pydicom").disabled = True
    for archive, group in df.loc[sorted(selected)].groupby("zip_name"):
        with ZipFile(ZIPS / archive) as z:
            for r in group.itertuples():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    raw = pixel_array(io.BytesIO(z.read(r.member_path)), raw=True)
                render_preview(raw, r).save(dest / (r.Index + ".png"))


def sheets(nearest, site, df):
    sheet = Image.new("RGB", (1440, 10 * 235), "#15191b")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(nearest.itertuples()):
        x, y = (i % 3) * 480, (i // 3) * 235
        for j, (key, label) in enumerate([(r.image_a, r.label_a), (r.image_b, r.label_b)]):
            with Image.open(LOCAL / "review_images" / (key + ".png")) as im:
                thumb = ImageOps.contain(im, (226, 180))
            sheet.paste(thumb, (x + j * 240 + (240 - thumb.width) // 2, y + 22))
            draw.text((x + 6 + j * 240, y + 207), key + " / " + label, fill="white")
        draw.text((x + 6, y + 3), f"{i + 1}.  pHash {r.phash_distance}   dHash {r.dhash_distance}", fill="white")
    sheet.save(LOCAL / "closest30.png")
    sheet = Image.new("RGB", (4 * 268, ((len(site) + 3) // 4) * 270), "#15191b")
    draw = ImageDraw.Draw(sheet)
    for i, key in enumerate(site):
        x, y = (i % 4) * 268, (i // 4) * 270
        with Image.open(LOCAL / "review_images" / (key + ".png")) as im:
            thumb = ImageOps.contain(im, (260, 239))
        sheet.paste(thumb, (x + (268 - thumb.width) // 2, y))
        draw.text((x + 4, y + 247), key + " / " + df.at[key, "view"], fill="white")
    sheet.save(LOCAL / "site_sample.png")


def options(key, choices):
    return (
        "<label>"
        + escape(key.replace("_", " "))
        + ' <select data-key="'
        + key
        + '"><option value="">Pending</option>'
        + "".join("<option>" + escape(v) + "</option>" for v in choices)
        + "</select></label>"
    )


def image_link(key):
    source = "review_images/" + key + ".png"
    return f'<a href="{source}" target="_blank"><img loading="lazy" src="{source}" alt="{escape(key)}"></a>'


def page(df, site, pairs):
    sections = []
    for r in pairs.itertuples():
        sections.append(
            f'<article data-id="{r.image_a}|{r.image_b}"><h3>{r.image_a} and {r.image_b}</h3>'
            + image_link(r.image_a)
            + image_link(r.image_b)
            + f"<p>{r.label_a} / {r.label_b} &nbsp; pHash {r.phash_distance} &nbsp; dHash {r.dhash_distance}</p>"
            + options("same_radiograph", ["yes", "no", "uncertain"])
            + "</article>"
        )
    photos = []
    for key in site:
        photos.append(
            f'<article data-id="{key}"><h3>{key}</h3>'
            + image_link(key)
            + options("lumbar_spine", ["yes", "no", "uncertain"])
            + options("visual_view", ["AP", "lateral", "other", "uncertain"])
            + options("burned_in_text", ["yes", "no"])
            + "<fieldset><legend>Text types if present</legend>"
            + "".join(
                f'<label><input type="checkbox" value="{v}">{v}</label>'
                for v in ("name", "date", "number", "marker", "other")
            )
            + "</fieldset></article>"
        )
    template = Path(__file__).with_name("local_review.html").read_text(encoding="utf-8")
    (LOCAL / "checkpoint2.html").write_text(
        template.replace("{{PAIRS}}", "".join(sections)).replace("{{IMAGES}}", "".join(photos)), encoding="utf-8"
    )


def run():
    df = records()
    nearest = pd.read_csv(OUT / "closest30.csv")
    strict = pd.read_csv(OUT / "near_candidates.csv")
    pairs = pd.concat([nearest, strict], ignore_index=True).drop_duplicates(["image_a", "image_b"])
    site = sorted(
        set(df.sample(12, random_state=CONFIG["seed"]).index)
        | set(df.index[(df["view"] == "NOT FOUND") | (df.BodyPartExamined == "NOT FOUND")])
    )
    # Include both images from strict candidate pairs in the per-image privacy review.
    site = sorted(set(site) | set(strict.image_a) | set(strict.image_b))
    selected = set(site) | set(pairs.image_a) | set(pairs.image_b)
    import shutil

    estimate = len(selected) * 960 * 960 * 1.02 + 12_000_000
    if estimate > 500_000_000 and shutil.disk_usage(LOCAL).free - estimate < 3_000_000_000:
        raise RuntimeError("Insufficient space for local review")
    previews(df, selected)
    sheets(nearest, site, df)
    page(df, site, pairs)
    site_rows = df.loc[site, ["dataset", "patient_id", "view", "BodyPartExamined", "Modality"]]
    site_rows.to_csv(OUT / "site_sample.csv")
    allpairs = pd.read_csv(OUT / "extra_image_pairs.csv")
    extras = []
    for patient, g in allpairs.groupby("patient_id"):
        views = df.loc[df.patient_id.eq(patient), "view"].value_counts()
        extras.append(
            dict(
                dataset=CONFIG["dataset"],
                patient_id=patient,
                image_count=int(views.sum()),
                AP=views.get("AP", 0),
                lateral=views.get("lateral", 0),
                view_unknown=views.get("NOT FOUND", 0),
                exact_repeat_pairs=int(g.same_decoded_pixels.sum()),
                same_view_distinct_pixel_pairs=int(((g.view_relation == "same") & ~g.same_decoded_pixels).sum()),
                different_view_pairs=int(g.view_relation.eq("different").sum()),
                timing="unavailable by privacy decision",
            )
        )
    pd.DataFrame(extras).to_csv(OUT / "extra_image_summary.csv", index=False)
    summary = json.loads((OUT / "duplicate_summary.json").read_text())
    header = json.loads((OUT / "header_summary.json").read_text())
    report = OUT / "audit_report.md"
    prior = report.read_text(encoding="utf-8").split("## Checkpoint 2")[0].rstrip()
    notes = [
        "## Checkpoint 2",
        f"Matched {summary['patients']} patients to {summary['images']} archived X-rays. "
        f"Header modalities: {header['modalities']}. "
        f"LSPINE is recorded on {header['body_site'].get('LSPINE', 0)} images. "
        f"Header view counts: {header['views']}. Visual site/view review is pending in local_only/checkpoint2.html.",
        f"Decoded-pixel SHA-256 found {summary['exact_pairs']} identical pairs, "
        f"including {summary['exact_cross_patient']} across patients. "
        f"Among {summary['cross_patient_pairs']:,} cross-patient pairs, {summary['strict_cross_patient_candidates']} "
        "met both 64-bit Hamming thresholds (at most six for each). See exact_pixel_pairs.csv and near_candidates.csv. "
        "Perceptual candidates require local visual confirmation. No patient or image was excluded.",
        "Hashes use 256 px grayscale renderings, rescale slope sign and MONOCHROME1 polarity, "
        "with 1st/99th percentile clipping. "
        "Exact comparisons require matching shape, sample type and SHA-256 of decoded little-endian pixel bytes. "
        "Pair ranking uses total distance, then the larger distance, pHash and manifest order.",
        "See extra_image_summary.csv for all eight patients with three or four images. "
        "Repeated views with differing "
        "pixels do not establish whether a repeat exposure or a second export took place. "
        "Acquisition timing is unavailable under privacy decision 2.",
        f"Header-based batch counts: {header['sites']} coded site(s), {header['stations']} coded stations. "
        "Image-level contingency tables are in class_by_scanner.csv. Paired views from a patient are correlated; "
        "these descriptive chi-square tests do not establish patient-level independence or model reliance. "
        "Task 7 probes and burned-in text frequency by class follow the review checkpoint. No masking applied.",
    ]
    report.write_text(prior + "\n\n" + "\n\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
