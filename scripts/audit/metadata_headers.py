"""Read table column names without exporting any participant records."""

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path

from openpyxl import load_workbook


def _headers(path: Path) -> Iterator[tuple[str, tuple]]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=False)
        try:
            for sheet in workbook.worksheets:
                row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), ())
                yield sheet.title, row
        finally:
            workbook.close()
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8-sig", newline="") as source:
            row = next(csv.reader(source, delimiter=delimiter), [])
            yield "", tuple(row)


def write_metadata_headers(raw_dir: Path, paths: Iterable[Path], out_dir: Path) -> None:
    """Write original first-row values in source order, with one-based column numbers."""
    rows = []
    for path in sorted(paths):
        for sheet, headers in _headers(path):
            relative_path = path.relative_to(raw_dir).as_posix()
            for column, header in enumerate(headers, 1):
                rows.append((relative_path, sheet, column, header))
            if not headers:
                rows.append((relative_path, sheet, "", ""))

    with (out_dir / "metadata_headers.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, quoting=csv.QUOTE_ALL)
        writer.writerow(("relative_path", "sheet", "column", "header"))
        writer.writerows(rows)
