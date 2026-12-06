"""Render a reproducible local sample for the body-site review."""

import random

from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageOps
from task04_class_counts import CLASSES, OUT, arguments, read_release, write_csv


def run(raw):
    rng = random.Random(42)
    _, _, images, _, _ = read_release(raw)
    sample = []
    panel = Image.new("RGB", (840, 900), "white")
    draw = ImageDraw.Draw(panel)
    for row, label in enumerate(CLASSES):
        paths = sorted(r["relative_path"] for r in images if r["folder_label"] == label)
        for col, path in enumerate(rng.sample(paths, 3)):
            with Image.open(raw / path) as src:
                thumb = ImageOps.contain(src.convert("L"), (270, 265))
            x, y = col * 280, row * 300
            panel.paste(thumb, (x + (280 - thumb.width) // 2, y))
            draw.text((x + 5, y + 268), f"{label}/{path.split('/')[-1]}", fill="black")
            sample.append({"cell": f"R{row + 1}C{col + 1}", "relative_path": path})
    panel.save(OUT / "site_sample.png")
    write_csv("site_sample.csv", ("cell", "relative_path"), sample)
    # Observations from visual review of these specific frozen images.
    reviewed = {
        "N16.jpg": "bilateral; R and L visible",
        "N10.JPEG": "bilateral; no clear side markers",
        "N25.jpg": "unilateral; no clear side marker",
        "OP16.JPEG": "bilateral; R visible",
        "OP150.jpg": "unilateral; no clear side marker",
        "OP130.jpg": "unilateral; no clear side marker",
        "OS8.jpg": "bilateral; no clear side markers",
        "OS15.jpg": "bilateral; R and L visible",
        "OS49.jpg": "unilateral; no clear side marker",
    }
    for item in sample:
        item.update(site="knee", view="appears frontal", laterality=reviewed[item["relative_path"].split("/")[-1]])
    write_csv("site_review.csv", tuple(sample[0]), sample)
    (book,) = raw.rglob("*.xlsx")
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        sites = [r[25] for r in list(wb["Sheet2"].values)[1:] if r[1] is not None]
    finally:
        wb.close()
    (OUT / "site_metadata.txt").write_text(
        f"{book.name}, Sheet2!Z (Site), all rows with Patient Id: {len(sites)}; "
        f"distinct values: {sorted(set(sites))}.\n"
        "README.txt:2–3,12 identifies knee radiographs. The Z column does not specify the QUS acquisition site. "
        "QUS anatomical site and agreement/mismatch with the image site: NOT FOUND.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    run(arguments().raw_dir)
