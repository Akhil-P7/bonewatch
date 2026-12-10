"""Combine non-identifying technical evidence and the local visual review."""

import json

import pandas as pd
from adjudication import images
from common import OUT


def run():
    df = images()
    vis = pd.read_csv(OUT / "visual_review.csv")
    obj = dict(
        dataset="D-10",
        images=len(df),
        modalities=df.Modality.value_counts().to_dict(),
        rows_range=[int(df.Rows.min()), int(df.Rows.max())],
        columns_range=[int(df.Columns.min()), int(df.Columns.max())],
        body_part=df.BodyPartExamined.value_counts().to_dict(),
        visual_conventional=vis.conventional_radiograph.value_counts().to_dict(),
        visual_lumbar=vis.lumbar_spine.value_counts().to_dict(),
    )
    (OUT / "image_type.json").write_text(json.dumps(obj, indent=2) + "\n")
