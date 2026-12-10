"""Checkpoint 1: verify raw files, hash every archive member, and inventory workbook structure."""

import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile

from common import CONFIG, META, OUT, ROOT, ZIPS, environment, verify_md5, write_csv
from openpyxl import load_workbook

# Match only the anonymous structural IDs documented for this release.
PATIENT = re.compile(r"lumos_x_(\d{3})/", re.I)
IMAGE = re.compile(r"lumos_x_(\d{3})/lumos_x_(\d{3})_(\d+)\.dcm", re.I)


def is_sidecar(path):
    return path.startswith("__MACOSX/") or PurePosixPath(path).name.startswith("._")


def classify(path):
    if is_sidecar(path):
        return "macos_sidecar"
    if PATIENT.fullmatch(path):
        return "directory"
    m = IMAGE.fullmatch(path)
    if m and m[1] == m[2]:
        return "dicom_named_file"
    raise ValueError("Unexpected archive member naming pattern; review before publishing member paths.")


def inventory():
    rows, archives, tree = [], [], []
    patients, image_folders = set(), set()
    counts = Counter()
    names = [n for n in CONFIG["md5"] if n.endswith(".zip")]
    if set(names) != {p.name for p in ZIPS.glob("*.zip")}:
        raise ValueError("Unexpected ZIP set")
    total_bytes = 0
    for name in names:
        with ZipFile(ZIPS / name) as z:
            total_bytes += sum(m.file_size for m in z.infolist())
    done = 0
    projected = None
    start = time.monotonic()
    for name in names:
        with ZipFile(ZIPS / name) as z:
            local = Counter()
            dirs = set()
            tree.append(name + "/")
            for member in sorted(z.infolist(), key=lambda i: i.filename):
                path = member.filename
                kind = classify(path)
                with z.open(member) as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
                rows.append(
                    dict(
                        dataset=CONFIG["dataset"],
                        zip_name=name,
                        member_path=path,
                        size_bytes=member.file_size,
                        sha256=sha,
                        member_kind=kind,
                        is_sidecar=is_sidecar(path),
                    )
                )
                tree.append("  " + path)
                if kind == "directory":
                    dirs.add(path.rstrip("/"))
                elif kind == "dicom_named_file":
                    image_folders.add(path.split("/")[0])
                local[kind] += 1
                done += member.file_size
                if projected is None and done >= 128 * 1024**2:
                    projected = (time.monotonic() - start) * total_bytes / done
                    print(f"Estimated full member hashing time: {projected / 60:.1f} min", flush=True)
                    if projected > 3600:
                        raise RuntimeError("Hashing estimate exceeds 1 hour. Ask before proceeding.")
            patients.update(dirs)
            counts.update(local)
            archives.append(
                dict(dataset=CONFIG["dataset"], zip_name=name, **local, first_folder=min(dirs), last_folder=max(dirs))
            )
            print(f"{name}: {sum(local.values())} members hashed", flush=True)
    write_csv("manifest.csv", list(rows[0]), rows)
    write_csv("archive_counts.csv", list(archives[0]), archives)
    summary = dict(
        dataset=CONFIG["dataset"],
        archives=len(names),
        members=len(rows),
        **counts,
        distinct_patient_folders=len(patients),
        distinct_folders_with_images=len(image_folders),
        folders_without_image_members=sorted(patients - image_folders),
        non_directory_members=len(rows) - counts["directory"],
        uncompressed_bytes=done,
        md5_files_checked=len(CONFIG["md5"]),
        md5_mismatches=0,
        readme_xrays=1620,
        archive_minus_readme_xrays=counts["dicom_named_file"] - 1620,
    )
    top = [f"{k}: {v}" for k, v in summary.items()]
    (OUT / "tree.txt").write_text(
        "\n".join(top + ["", "Member paths (through depth 3 within each ZIP)"] + tree) + "\n", encoding="utf-8"
    )
    return summary


def workbook():
    sys.path.insert(0, str(ROOT / "src"))
    from data.lumos_loader import column_role

    path = META / "lumos_clinical_data.xlsx"
    wb = load_workbook(path, read_only=True, data_only=True)
    sheets = []
    try:
        for sheet in wb:
            values = sheet.values
            header = next(values)
            rows = sum(any(v is not None for v in row) for row in values)
            sheets.append(
                dict(
                    sheet=sheet.title,
                    nonempty_data_rows=rows,
                    header_row=1,
                    columns=list(header),
                    column_roles={k: column_role(k) for k in header},
                )
            )
    finally:
        wb.close()
    (OUT / "workbook_schema.json").write_text(
        json.dumps(dict(dataset=CONFIG["dataset"], source=path.name, sheets=sheets), indent=2) + "\n", encoding="utf-8"
    )


def readme_notes():
    # Notes tied to the verified README version in the config.
    readme = (META / "README.md").read_text(encoding="utf-8-sig")
    if "lumos_x_741_770_dcm.zip" not in readme:
        raise ValueError("Correction note no longer matches the verified documentation")
    notes = """# LUMOS README notes

Source: data/raw/LUMOS/README.md (checksum in md5_results.csv).

- Dataset Overview reports 803 patients, 1,620 lumbar radiographs in AP or lateral views and 280 CT scans. The
authors describe the DICOMs as anonymized. The inventory counts files; de-identification and view assignment
await inspection.
- The clinical workbook contains demographics, body measurements, DXA quantities and class labels. The README
defines class 0 (normal) for T >= -1.0, class 1 (osteopenia) strictly between -2.5 and -1.0, and class 2
(osteoporosis) for T <= -2.5. The DXA region used for the class is NOT FOUND in that rule.
- Repository Structure describes numbered patient folders containing numbered image files, with CT series
separate. Case on disk is preserved in manifest.csv.
- Repository Structure gives a filename correction: lumos_x_741_670_dcm.zip represents the 741-770 range. The
original filename is preserved. archive_counts.csv records the first and last observed folders.
- License names CC BY-NC 4.0. Citation requests credit to Shi et al., ACM MM 2025, DOI
10.1145/3746027.3758282.
"""
    (OUT / "readme_notes.md").write_text(notes, encoding="utf-8")


def run():
    environment()
    free = shutil.disk_usage(OUT).free
    verify_md5()
    summary = inventory()
    workbook()
    readme_notes()
    summary.update(free_bytes_before=free, free_bytes_after=shutil.disk_usage(OUT).free)
    (OUT / "checkpoint1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
