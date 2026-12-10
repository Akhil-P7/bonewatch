"""D-10 workbook roles and projection for tabular model inputs."""

ALLOWED_INPUTS = ("age", "gender", "ethnicity", "height", "weight", "BMI")
REGIONS = ("L1-L2", "L1-L3", "L1-L4", "L2-L3", "L2-L4", "L3-L4")
DXA_FIELDS = {"bmd"} | {
    f"{prefix}_{region}" for prefix in ("bmd", "bmc", "s", "T", "Z", "avgh", "avgw") for region in REGIONS
}


def column_role(column):
    if column in ALLOWED_INPUTS:
        return "allowed_input"
    if column in {"Osteoporosis", "t_value"}:
        return "label"
    if column == "patient_id":
        return "id"
    if column in DXA_FIELDS:
        return "dxa_derived_never_input"
    raise ValueError(f"Unreviewed D-10 workbook column: {column}")


def model_features(row):
    """Project by an explicit allowlist; IDs, outcomes and DXA measurements cannot pass."""
    return {key: row[key] for key in ALLOWED_INPUTS}


Z_REGION = "L1-L4 (regional; may differ from the region behind t_value for some patients)"


class LumosRecords:
    """One radiograph per record, with deferred pixel loading.

    training_only retains the lowest-numbered standard image per patient and view,
    ignoring labels. Dynamic lateral views are audit-only. All source images remain
    accessible when training_only is False.
    """

    def __init__(self, proc_dir, meta_dir, audit_dir, zip_dir=None, *, training_only=False):
        from pathlib import Path

        import pandas as pd

        self.proc = Path(proc_dir)
        self.zips = Path(zip_dir) if zip_dir else Path(meta_dir) / "zips"
        manifest = pd.read_csv(self.proc / "processed_manifest.csv").set_index("image_id", verify_integrity=True)
        meta = pd.read_csv(Path(audit_dir) / "dicom_metadata.csv").set_index("image_id", verify_integrity=True)
        for table in (manifest, meta):
            if table.empty or not table.dataset.eq("D-10").all():
                raise ValueError("Expected records from exactly one dataset ID: D-10")
        if set(meta.index) != set(manifest.index):
            raise ValueError("D-10 metadata and derivative IDs disagree")
        sheet = pd.read_excel(Path(meta_dir) / "lumos_clinical_data.xlsx", sheet_name="meta")
        for column in sheet:
            column_role(column)
        fields = list(ALLOWED_INPUTS) + ["Osteoporosis", "t_value", "bmd", "Z_L1-L4"]
        frame = manifest.join(meta[["image_type", "Manufacturer", "BitsStored", "RescaleSlope", "RescaleIntercept"]])
        frame = frame.join(
            sheet.set_index("patient_id", verify_integrity=True)[fields], on="patient_id", validate="many_to_one"
        )
        if frame.Osteoporosis.isna().any() or not frame.drop_for_training.isin([True, False]).all():
            raise ValueError("Incomplete label or view eligibility")
        if training_only:
            frame = frame.loc[~frame.drop_for_training].copy()
            if frame.duplicated(["patient_id", "view"]).any() or frame.view_variant.ne("standard").any():
                raise ValueError("Invalid D-10 training view selection")
        frame["image_id"] = frame.index
        frame["image"] = [self.proc / str(r.patient_id) / (r.Index + ".png") for r in frame.itertuples()]
        frame["image_available"] = True
        frame["body_site"] = "lumbar_spine"
        frame["manufacturer"] = frame.Manufacturer
        frame["label3"] = frame.Osteoporosis.astype(int)
        frame["label_bin"] = (frame.label3 > 0).astype(int)
        frame["t_score"], frame["z_score"] = frame.t_value, frame["Z_L1-L4"]
        frame["z_region"], frame["dxa_region"] = Z_REGION, "NOT FOUND"
        frame["sex"], frame["bmi"] = frame.gender, frame.BMI
        self.frame = frame

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        return self.record(self.frame.index[index])

    def record(self, image_id, *, original=False):
        import numpy as np
        from PIL import Image

        row = self.frame.loc[image_id]
        lo = 0 if row.RescaleIntercept == "NOT FOUND" else float(row.RescaleIntercept)
        slope = 1 if row.RescaleSlope == "NOT FOUND" else float(row.RescaleSlope)
        span = (2 ** int(row.BitsStored) - 1) * slope
        if original:
            import hashlib
            import io
            import warnings
            from zipfile import ZipFile

            from pydicom.pixels import pixel_array

            with ZipFile(self.zips / row.zip_name) as archive:
                data = archive.read(row.member_path)
            if hashlib.sha256(data).hexdigest() != row.source_sha256:
                raise ValueError("D-10 source digest mismatch")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plane = pixel_array(io.BytesIO(data), raw=True).astype("float32") * slope + lo
            if row.photometric == "MONOCHROME1":
                plane = (2 * lo + span) - plane
            spacing = row.orig_pixel_spacing
        else:
            with Image.open(row.image) as im:
                plane = np.asarray(im, dtype="float32")
            spacing = row.new_pixel_spacing
        pixel = np.clip((plane - lo) / span, 0, 1).astype("float32")
        string_fields = (
            "image_id",
            "dataset",
            "body_site",
            "view",
            "view_variant",
            "image_type",
            "manufacturer",
            "sex",
            "dxa_region",
            "z_region",
        )
        result = {k: str(row[k]) for k in string_fields}
        result.update({k: int(row[k]) for k in ("patient_id", "label_bin", "label3")})
        result.update({k: float(row[k]) for k in ("age", "bmi", "t_score", "z_score", "bmd")})
        result.update(
            image=pixel,
            image_available=True,
            pixel_spacing=None if spacing == "NOT FOUND" else tuple(map(float, spacing.split("\\"))),
            drop_for_training=bool(row.drop_for_training),
            features=model_features(row),
        )
        return result
