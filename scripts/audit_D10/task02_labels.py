"""Compare recorded targets against alternative DXA regions without choosing a replacement."""

import numpy as np
import pandas as pd
from common import CONFIG, META, OUT


def clinical():
    df = pd.read_excel(META / "lumos_clinical_data.xlsx", sheet_name="meta")
    df["excel_row"] = df.index + 2
    return df


def label(x):
    return pd.Series(np.select([x <= -2.5, x < -1], [2, 1], default=0), index=x.index).where(x.notna()).astype("Int64")


def run():
    df = clinical()
    stored = df.Osteoporosis
    rows, cuts = [], []
    checks = df[["patient_id", "excel_row", "Osteoporosis", "t_value", "bmd"]].copy()
    checks.insert(0, "dataset", CONFIG["dataset"])
    for field, prefix in [("t_value", "T_"), ("bmd", "bmd_")]:
        regional = df.filter(regex="^" + prefix)
        candidates = {
            **dict(regional.items()),
            "minimum_of_six": regional.min(axis=1, skipna=False),
            "mean_of_six": regional.mean(axis=1, skipna=False),
        }
        if field == "t_value":
            candidates["t_value"] = df.t_value
            # Empirical hypothesis from the linear relation between the two released scalar columns.
            candidates["(bmd-1.114)/0.120"] = (df.bmd - 1.114) / 0.120
        for name, x in candidates.items():
            ok = x.notna() & df[field].notna()
            diff = (df[field] - x).abs()
            row = dict(
                dataset=CONFIG["dataset"],
                field=field,
                hypothesis=name,
                comparable=int(ok.sum()),
                missing=int((~ok).sum()),
                numeric_mismatch_abs_gt_1e_8=int((diff[ok] > 1e-8).sum()),
                numeric_mismatch_abs_gt_0_00005001=int((diff[ok] > 0.00005001).sum()),
                max_abs_difference=diff.max(),
            )
            if field == "t_value":
                recomputed = label(x)
                row["class_mismatches"] = int((recomputed != stored).sum())
                checks["label_from_" + name] = recomputed
                if name in regional or name == "t_value":
                    for threshold in [-1.0, -2.5]:
                        cuts.append(
                            dict(
                                dataset=CONFIG["dataset"],
                                column=name,
                                exact_value=threshold,
                                count=int(x.eq(threshold).sum()),
                                patient_ids=" ".join(map(str, df.loc[x.eq(threshold), "patient_id"])),
                            )
                        )
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "label_region_comparison.csv", index=False)
    pd.DataFrame(cuts).to_csv(OUT / "label_boundaries.csv", index=False)
    checks.to_csv(OUT / "label_check.csv", index=False)
    # Indirect evidence of area, without assigning undocumented names/units.
    area = []
    for bcol in df.filter(regex="^bmd_"):
        region = bcol[4:]
        ratio = df["bmc_" + region] / df["s_" + region].replace(0, np.nan)
        diff = (df[bcol] - ratio).abs()
        area.append(
            dict(
                dataset=CONFIG["dataset"],
                region=region,
                comparable=int(diff.notna().sum()),
                median_abs_bmd_minus_bmc_over_s=diff.median(),
            )
        )
    pd.DataFrame(area).to_csv(OUT / "area_check.csv", index=False)
    text = """# AU-38 · Label provenance

Source: data/raw/LUMOS/lumos_clinical_data.xlsx, sheet meta; threshold definitions in data/raw/LUMOS/README.md.
Osteoporosis is the supplied classification label. Applying the README thresholds to t_value gives its class
on every clinical row. At exactly -1.0 the README assigns normal; at -2.5 it assigns osteoporosis. The D-01
workbook applies a different convention at -1.0. See label_boundaries.csv for observed boundaries.

The six regional measurements, regional minimum and regional mean are distinct hypotheses.
label_region_comparison.csv reports missing values separately, exact numeric disagreements (absolute tolerance
1e-8), four-decimal precision comparisons, and categorical disagreements. label_check.csv retains all
patients. No tested regional rule exactly reproduces the class. The anatomical region defining the scalar
ground truth is NOT FOUND. Decision from project owner: use Osteoporosis for classification and t_value as the
continuous T target. Leave the anatomical region unresolved. No regional substitution.

Inference: the released t_value can be reconstructed to four-decimal precision from the scalar bmd using (bmd
- 1.114) / 0.120. Numerical agreement does not identify the DXA reference population or prove how the source
software computed it. DXA manufacturer and reference population: NOT FOUND in the local release documentation.

Exact definition and units of the s_ prefix: NOT FOUND in the README. The ACM full text could not be
retrieved. The authors' project page lists area among the regional variables without explicitly mapping it to
s_. The ratio comparison in area_check.csv is indirect evidence only. Treat all such measurements as
DXA-derived and unavailable as predictors.
"""
    (OUT / "label_provenance.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run()
