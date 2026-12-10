"""Shared D-10 audit paths, integrity checks and environment provenance."""

import csv
import hashlib
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(os.getenv("D10_CONFIG", ROOT / "configs/audit_D10.json")).read_text())


def directory(key):
    return (ROOT / os.getenv(key.upper(), CONFIG[key])).resolve()


META, ZIPS, PROC, OUT = map(directory, ["meta_dir", "zip_dir", "proc_dir", "out_dir"])
if any(OUT.is_relative_to(raw) for raw in (META, ZIPS)):
    raise ValueError("Output directory overlaps raw inputs")


def write_csv(name, fields, rows):
    tmp = OUT / (name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT / name)


def environment():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"Python: {platform.python_version()}", f"Seed: {CONFIG['seed']}"]
    for name in ("pydicom", "numpy", "pandas", "scikit-learn", "Pillow", "openpyxl", "scipy", "ImageHash"):
        try:
            v = version(name)
        except PackageNotFoundError:
            v = "NOT INSTALLED"
        lines.append(f"{name}: {v}")
    (OUT / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_md5():
    rows = []
    for name, expected in CONFIG["md5"].items():
        path = (ZIPS if name.endswith(".zip") else META) / name
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        ok = actual == expected
        rows.append(
            dict(
                dataset=CONFIG["dataset"],
                file=name,
                size_bytes=path.stat().st_size,
                expected_md5=expected,
                actual_md5=actual,
                match=ok,
            )
        )
        write_csv("md5_results.csv", list(rows[0]), rows)
        print(f"{name}: {'MATCH' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            raise RuntimeError(f"MD5 mismatch: {name}. Inventory stopped.")
