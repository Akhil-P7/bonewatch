"""Document the label origin and extract the bundled worksheet's actual decision formula."""

import re
from collections import Counter

from openpyxl import load_workbook
from task04_class_counts import OUT, arguments


def run(raw):
    (book,) = raw.rglob("*.xlsx")
    wb = load_workbook(book, read_only=True, data_only=False)
    try:
        sheet = wb["Sheet2"]
        data = [(r[27].row, r[27].value) for r in list(sheet)[1:] if r[1].value is not None]
    finally:
        wb.close()
    formulas = [(i, f) for i, f in data if isinstance(f, str) and f.startswith("=")]
    patterns = Counter(re.sub(r"W\d+", "W[row]", f) for _, f in formulas)
    counts = "\n".join(f"- {n} cells: `{p}`" for p, n in patterns.items())
    (OUT / "label_provenance.md").write_text(
        "# AU-02 · Label provenance\n\n"
        "`data/raw/README.txt:12` attributes the score to quantitative ultrasound and the diagnosis "
        "to the T-score. The Mendeley V2 Description agrees (see source.md). The bundle includes one README "
        "and a workbook; no acquisition paper or separate protocol appears in manifest.csv.\n\n"
        "QUS operator, manufacturer/model, anatomical measurement site and acquisition protocol: **NOT FOUND** "
        "(README.txt:1–29; Mendeley Description; workbook headers in metadata_headers.csv). "
        "The contributor names do not establish who made the measurements.\n\n"
        f"Worksheet `{book.relative_to(raw).as_posix()}`, Sheet2, W=T-score Value, AB=Diagnosis. "
        f"{len(formulas)} formula cells (first AB{formulas[0][0]}, last AB{formulas[-1][0]}); "
        f"{len(data) - len(formulas)} literal diagnoses. Formula patterns after normalizing row references:\n\n"
        f"{counts}\n\nFor the observed formula, osteoporosis is T ≤ −2.5, osteopenia is −2.5 < T ≤ −1, "
        "and normal is T > −1. The rule used to enter the literal diagnoses is **NOT FOUND**. "
        "The formula describes the workbook implementation.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    run(arguments().raw_dir)
