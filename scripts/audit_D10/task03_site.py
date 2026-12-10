"""Count DICOM attributes in memory. Gate all per-image exports on the complete privacy scan."""

import csv
import logging
import re
import warnings
from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile

import pydicom
from common import CONFIG, OUT, ZIPS, write_csv
from pydicom.multival import MultiValue
from task00_inventory import is_sidecar

PERSON = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientAddress",
    "OtherPatientIDs",
    "AccessionNumber",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
)
TEMPORAL = ("StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate", "StudyTime")
DEVICE = ("InstitutionName", "InstitutionAddress", "StationName", "DeviceSerialNumber")
PRIVATE = (*PERSON, *TEMPORAL, *DEVICE)
HEADER = (
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "SeriesDescription",
    "Manufacturer",
    "ManufacturerModelName",
    "Rows",
    "Columns",
    "BitsAllocated",
    "BitsStored",
    "PixelSpacing",
    "ImagerPixelSpacing",
    "WindowCenter",
    "WindowWidth",
    "RescaleSlope",
    "RescaleIntercept",
    "PhotometricInterpretation",
    "KVP",
    "ExposureIndex",
)
PLACEHOLDERS = {
    "anon",
    "anonymous",
    "anonymized",
    "anonymised",
    "unknown",
    "na",
    "none",
    "removed",
    "redacted",
    "deidentified",
}
RESOLUTION = (
    "Institution-level field approved by project owner. Report presence counts; "
    "represent institution and station by anonymous codes. Discard original values."
)


def components(value):
    values = value if isinstance(value, (list, tuple, MultiValue)) else [value]
    return [str(v).strip() for v in values if v is not None and str(v).strip()]


def placeholder(tag, value, patient):
    flat = re.sub(r"[\s^_./-]", "", value.casefold())
    if flat in PLACEHOLDERS or flat == f"lumosx{patient:03}":
        return True
    if tag == "PatientBirthDate" and value == "00000000":
        return True
    if tag in {"PatientID", "PatientName", "OtherPatientIDs"} and value in {str(patient), f"{patient:03}"}:
        return True
    return False


def image_entries():
    with (OUT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["is_sidecar"] != str(is_sidecar(row["member_path"])):
                raise ValueError("Sidecar marker disagrees with member path")
            if row["is_sidecar"] == "False" and row["member_kind"] == "dicom_named_file":
                yield row


def code(mapping, value, prefix):
    if not value:
        return "NOT FOUND"
    if value not in mapping:
        i = len(mapping) + 1
        suffix = ""
        while i:
            i, r = divmod(i - 1, 26)
            suffix = chr(65 + r) + suffix
        mapping[value] = prefix + "_" + suffix
    return mapping[value]


def numeric(ds, tag):
    vals = components(ds.get(tag))
    try:
        return "\\".join(str(float(v)) for v in vals) if vals else "NOT FOUND"
    except ValueError:
        return "NOT FOUND"


def view_info(ds):
    for tag in ("ViewPosition", "SeriesDescription"):
        text = str(ds.get(tag, "")).upper().strip()
        for view, pat in [("AP", r"\bAP\b|ANTEROPOSTERIOR"), ("lateral", r"\b(?:LL|RL|LAT|LATERAL)\b")]:
            if re.search(pat, text):
                return view, tag
    return "NOT FOUND", "NOT FOUND"


def run():
    entries = list(image_entries())
    if len(entries) != 1616:
        raise ValueError("Unexpected scan denominator")
    rows = []
    present, suspect = Counter(), Counter()
    maps = {k: {} for k in ("institution", "station", "maker", "model")}
    logger = logging.getLogger("pydicom")
    before = logger.disabled
    logger.disabled = True
    try:
        for archive in dict.fromkeys(r["zip_name"] for r in entries):
            with ZipFile(ZIPS / archive) as z:
                for e in entries:
                    if e["zip_name"] != archive:
                        continue
                    p = PurePosixPath(e["member_path"])
                    patient = int(p.parent.name.rsplit("_", 1)[-1])
                    with warnings.catch_warnings(), z.open(e["member_path"]) as f:
                        warnings.simplefilter("ignore")
                        try:
                            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=[*PRIVATE, *HEADER])
                            for k in PRIVATE:
                                values = components(ds.get(k))
                                present[k] += bool(values)
                                if k in PERSON and k not in {"AccessionNumber", "OperatorsName"}:
                                    suspect[k] += any(not placeholder(k, v, patient) for v in values)
                                del values
                                if k not in {"StationName", "InstitutionName"} and k in ds:
                                    del ds[k]
                            view, source = view_info(ds)
                            row = dict(
                                dataset=CONFIG["dataset"],
                                image_id=p.stem,
                                patient_id=patient,
                                view=view,
                                view_source=source,
                            )
                            for tag, field, key, prefix in [
                                ("InstitutionName", "site_code", "institution", "site"),
                                ("StationName", "station_code", "station", "station"),
                                ("Manufacturer", "Manufacturer", "maker", "maker"),
                                ("ManufacturerModelName", "ManufacturerModelName", "model", "model"),
                            ]:
                                row[field] = code(maps[key], str(ds.get(tag, "")).strip(), prefix)
                            for field, allowed in {
                                "Modality": {"DX", "CR", "RF", "CT", "DR"},
                                "BodyPartExamined": {
                                    "LSPINE",
                                    "LUMBAR",
                                    "LUMBAR SPINE",
                                    "SPINE",
                                    "L SPINE",
                                    "L-SPINE",
                                    "ABDOMEN",
                                    "PELVIS",
                                },
                                "PhotometricInterpretation": {"MONOCHROME1", "MONOCHROME2"},
                                "ViewPosition": {"AP", "PA", "LAT", "LATERAL", "LL", "RL"},
                            }.items():
                                v = str(ds.get(field, "")).upper().strip()
                                row[field] = v if v in allowed else "NOT FOUND"
                            for k in HEADER[6:]:
                                if k != "PhotometricInterpretation":
                                    row[k] = numeric(ds, k)
                            rows.append(row)
                        except Exception:
                            raise RuntimeError(f"Unreadable DICOM header at {p.stem}; scan incomplete") from None
            print("Headers examined:", len(rows), flush=True)
    finally:
        logger.disabled = before
    counts = [
        dict(
            tag=k,
            images_scanned=len(rows),
            present_nonempty=present[k],
            anonymised_nonempty=present[k] - suspect[k]
            if k in PERSON and k not in {"AccessionNumber", "OperatorsName"}
            else "",
            needs_review=suspect[k] if k in PERSON and k not in {"AccessionNumber", "OperatorsName"} else "",
        )
        for k in PRIVATE
    ]
    write_csv("privacy_counts.csv", list(counts[0]), counts)
    stops = [dict(image_id="lumos_x_001_1", tag="InstitutionName", resolution=RESOLUTION)]
    decision2 = (
        "Privacy decision 2: AccessionNumber, OperatorsName and all acquisition/study/series/content "
        "dates and study time are discarded after aggregate presence counting. No temporal comparison "
        "for repeat acquisitions. No image or header uploaded. Local review outputs stay in local_only/."
    )
    for tag in ("AccessionNumber", "OperatorsName", *TEMPORAL):
        stops.append(
            dict(image_id="", tag=tag, resolution="Approved for aggregate presence counting only; discard values.")
        )
    if any(suspect.values()):
        stops.extend(
            dict(image_id="", tag=k, resolution=f"Open: {suspect[k]} images need review. Values withheld.")
            for k in PERSON
            if suspect[k]
        )
    write_csv("privacy_stop.csv", list(stops[0]), stops)
    report = [
        "# D-10 interim audit",
        "## DICOM privacy review",
        RESOLUTION,
        decision2,
        f"Scanned all {len(rows)} eligible image headers after sidecar filtering. See privacy_counts.csv. "
        "Counts refer to images with at least one nonblank component. Multiple values within an image count once.",
        "Person-level checks compare case-insensitive anonymization markers after separator normalization "
        "(anon, anonymous, anonymized, anonymised, unknown, NA, none, removed, redacted, deidentified), "
        "the release folder ID, and for patient name/ID fields the numeric folder ID. "
        "An all-zero birth date is a placeholder. "
        "Birth date is person-level. Other dates and study time are presence-only. "
        "No reverse mapping or original identifying attribute values are saved.",
        "Temporal fields present: " + (", ".join(k for k in TEMPORAL if present[k]) or "none") + ".",
        "Person-level review required. Image tasks stopped."
        if any(suspect.values())
        else "Header privacy gate passed.",
    ]
    (OUT / "audit_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    if any(suspect.values()):
        raise SystemExit("Privacy stop after full scan. See aggregate counts.")
    write_csv("dicom_metadata.csv", list(rows[0]), rows)


if __name__ == "__main__":
    run()
