"""Profile a tabular file (CSV/XLSX): columns, types, missing values, small value counts.

Usage:  python -m bonewatch.data.profile_table path/to/file.xlsx

Use for Dataset_Audit check 8 (are numeric T-scores / clinical fields present?).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({
            "column": c, "dtype": str(s.dtype), "n_missing": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=True)),
            "example_values": ", ".join(map(str, s.dropna().unique()[:6])),
        })
    return pd.DataFrame(rows)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    p = Path(sys.argv[1])
    df = pd.read_excel(p) if p.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(p)
    print(f"{p.name}: {len(df)} rows x {df.shape[1]} columns\n")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(profile(df).to_string(index=False))


if __name__ == "__main__":
    main()
