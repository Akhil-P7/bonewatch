import json
from pathlib import Path

import pytest

from data.lumos_loader import ALLOWED_INPUTS, column_role, model_features


def test_lumos_features_match_reviewed_workbook_schema():
    root = Path(__file__).resolve().parents[1]
    sheet = json.loads((root / "audit/D-10/workbook_schema.json").read_text())["sheets"][0]
    roles = {col: column_role(col) for col in sheet["columns"]}
    assert roles == sheet["column_roles"]
    allowed = {"age", "gender", "ethnicity", "height", "weight", "BMI"}
    assert set(ALLOWED_INPUTS) == allowed == {k for k, v in roles.items() if v == "allowed_input"}
    row = {k: i for i, k in enumerate(sheet["columns"])}
    row["unreviewed"] = "must never enter X"
    assert model_features(row) == {k: row[k] for k in allowed}
    assert sum(v == "dxa_derived_never_input" for v in roles.values()) == 43
    with pytest.raises(ValueError, match="Unreviewed"):
        column_role("unreviewed")


@pytest.fixture(scope="module")
def local_records():
    from data.lumos_loader import LumosRecords

    root = Path(__file__).resolve().parents[1]
    paths = (root / "data/processed/D-10_1024", root / "data/raw/LUMOS", root / "audit/D-10")
    if not (paths[0] / "processed_manifest.csv").exists():
        pytest.skip("Local D-10 derivative required")
    return LumosRecords(*paths), paths


def test_five_images_and_training_selection(local_records):
    import numpy as np
    import pandas as pd

    from data.lumos_loader import Z_REGION, LumosRecords

    records, paths = local_records
    manifest = pd.read_csv(paths[0] / "processed_manifest.csv").set_index("image_id")
    assert set(records.frame.index) == set(manifest.index)
    assert records.frame.dataset.eq("D-10").all()
    for image_id in manifest.sample(5, random_state=42).index:
        item = records.record(image_id)
        source = manifest.loc[image_id]
        assert item["image"].shape == (source.new_rows, source.new_cols)
        assert item["image"].dtype == np.float32 and max(item["image"].shape) == 1024
        assert 0 <= item["image"].min() < item["image"].max() <= 1
        assert item["patient_id"] == source.patient_id and item["image_available"] is True
        assert item["z_region"] == Z_REGION and isinstance(item["t_score"], float)
        assert item["image_type"] in {"standard_lumbar", "full_spine"}
        assert set(item["features"]) == set(ALLOWED_INPUTS)
        assert len(item["pixel_spacing"]) == 2 and min(item["pixel_spacing"]) > 0
    training = LumosRecords(*paths, training_only=True).frame
    standard = records.frame[records.frame.view_variant.eq("standard")].copy()
    standard["number"] = standard.index.str.rsplit("_", n=1).str[-1].astype(int)
    lowest = standard.sort_values("number").drop_duplicates(["patient_id", "view"])
    assert set(training.index) == set(lowest.index) and len(training) == 1590
    assert not training.drop_for_training.any()
    assert set(records.frame.index[records.frame.header_view.eq("NOT FOUND")]) == {"lumos_x_312_3", "lumos_x_312_4"}


def test_polarity_and_png_geometry(local_records):
    import hashlib
    import io
    import warnings
    from zipfile import ZipFile

    import numpy as np
    from PIL import Image
    from pydicom.pixels import pixel_array

    records, paths = local_records
    for photometric, group in records.frame.groupby("photometric"):
        row = group.iloc[0]
        full = records.record(row.image_id, original=True)
        with ZipFile(records.zips / row.zip_name) as archive, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = pixel_array(io.BytesIO(archive.read(row.member_path)), raw=True)
        orig = raw.astype("float32") / (2 ** int(row.BitsStored) - 1)
        expected = 1 - orig if photometric == "MONOCHROME1" else orig
        np.testing.assert_allclose(full["image"], expected, atol=1e-6)
        small = records.record(row.image_id)
        # The center of each output cell samples the same anatomy after area averaging.
        resized = Image.fromarray(expected).resize((row.new_cols, row.new_rows), Image.Resampling.BOX)
        assert np.corrcoef(np.asarray(resized).ravel(), small["image"].ravel())[0, 1] > 0.98
        assert hashlib.sha256(row.image.read_bytes()).hexdigest() == row.png_sha256
        np.testing.assert_allclose(
            np.array(full["pixel_spacing"]) * raw.shape,
            np.array(small["pixel_spacing"]) * small["image"].shape,
            rtol=1e-8,
        )
    assert (paths[2] / "local_only/processed_orientation.png").exists()


def test_review_files_stay_local():
    import subprocess

    root = Path(__file__).resolve().parents[1]
    assert subprocess.check_output(["git", "ls-files", "--", "audit/D-10/local_only"], cwd=root) == b""
    subprocess.run(["git", "check-ignore", "-q", "audit/D-10/local_only/task7.html"], cwd=root, check=True)
