"""CSV headers must not expose personal, temporal, institution, device or DICOM identity fields."""

import csv
import gzip
import re
from pathlib import Path

from pydicom.datadict import DicomDictionary

ROOT = Path(__file__).resolve().parents[1]
# Source patient_id is the release's numeric folder/workbook key, distinct from the DICOM PatientID.
FORBIDDEN = frozenset(
    tag.casefold()
    for tag in (
        "PatientName PatientID PatientBirthDate PatientAddress OtherPatientIDs OtherPatientIDsSequence "
        "AccessionNumber StudyDate SeriesDate AcquisitionDate ContentDate StudyTime SeriesTime AcquisitionTime "
        "ContentTime AcquisitionDateTime ReferringPhysicianName PerformingPhysicianName OperatorsName "
        "InstitutionName InstitutionAddress StationName DeviceSerialNumber StudyInstanceUID "
        "SeriesInstanceUID SOPInstanceUID PatientBirthTime StudyID"
    ).split()
)


# Include all standard date/time and person-name keywords, including retired entries.
TEMPORAL_AND_NAME = {
    entry[4].casefold() for entry in DicomDictionary.values() if entry[0] in {"DA", "DT", "TM", "PN"} and entry[4]
}


def prohibited_column(col):
    # DICOM has generic keywords such as Date. Match complete tokens so "candidate" remains valid.
    words = re.findall(r"[a-z0-9]+", col.casefold())
    return (
        any(
            "".join(words[i:j]) in (FORBIDDEN | TEMPORAL_AND_NAME)
            for i in range(len(words))
            for j in range(i + 1, len(words) + 1)
        )
        if col != "patient_id"
        else False
    )


def test_privacy_keyword_boundaries():
    assert all(prohibited_column(col) for col in ["StudyDate", "scan_study_time", "dates/ContentDate", "PatientID"])
    assert not prohibited_column("strict_candidate")


def test_all_d10_csv_headers_exclude_identifying_and_temporal_tags():
    paths = list((ROOT / "audit/D-10").rglob("*.csv")) + list((ROOT / "audit/D-10").glob("*.csv.gz"))
    assert paths
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f))
        # These two workbook/decision fields are the audit action date only.
        action_date = {"workbook_rows.csv": "Date", "visual_review_decisions.csv": "date"}.get(path.name)
        if action_date is not None:
            with path.open(newline="", encoding="utf-8-sig") as f:
                assert all(row[action_date] == "2026-12-10" for row in csv.DictReader(f))
        bad = [c for c in header if c != action_date and prohibited_column(c)]
        assert not bad, (path.relative_to(ROOT), bad)


def test_dicom_metadata_has_only_approved_keys_technical_fields_and_codes():
    path = ROOT / "audit/D-10/dicom_metadata.csv"
    allowed = set(
        (
            "dataset image_id patient_id image_type view view_source site_code station_code "
            "Manufacturer ManufacturerModelName "
            "Modality BodyPartExamined PhotometricInterpretation ViewPosition Rows Columns BitsAllocated BitsStored "
            "PixelSpacing ImagerPixelSpacing WindowCenter WindowWidth RescaleSlope RescaleIntercept KVP ExposureIndex"
        ).split()
    )
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert set(reader.fieldnames) == allowed
        for row in reader:
            for field, prefix in [("site_code", "site_"), ("station_code", "station_")]:
                code = row[field].removeprefix(prefix)
                assert row[field] == "NOT FOUND" or (
                    row[field].startswith(prefix) and code.isalpha() and code.isupper()
                )
