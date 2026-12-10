"""Report local-coded findings with field-specific denominators and sparse-table tests."""

import numpy as np
import pandas as pd
from common import OUT
from scipy.stats import MonteCarloMethod, fisher_exact


def summarize(df):
    sample = df.loc[df.in_class_sample].copy()
    rows = []
    for field in ["burned_in_text", "name", "date", "number", "marker", "other", "implant_or_hardware"]:
        parent = "implant_or_hardware" if field == "implant_or_hardware" else "burned_in_text"
        reviewed = sample[parent].isin(["yes", "no"])
        positive = (
            sample[parent].eq("yes")
            if field == parent
            else sample.text_types.fillna("").str.split("|", regex=False).map(lambda v, finding=field: finding in v)
        )
        table = []
        for cls in range(3):
            mask = reviewed & sample.label.eq(cls)
            n, m = int(mask.sum()), int((mask & positive).sum())
            table.append([n - m, m])
        active = np.array([v for v in table if sum(v)])
        p = None
        if len(active) > 1 and (active.sum(axis=0) > 0).all():
            p = fisher_exact(active, method=MonteCarloMethod(n_resamples=49999, rng=np.random.default_rng(42))).pvalue
        for i, (no, yes) in enumerate(table):
            n = no + yes
            rows.append(
                dict(
                    dataset="D-10",
                    finding=field,
                    label=i,
                    sampled=int(sample.label.eq(i).sum()),
                    reviewed=n,
                    present=yes if n else None,
                    percent=100 * yes / n if n else None,
                    p_value=p,
                    test="Fisher Monte Carlo (49999 draws)" if p is not None else "not estimable",
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "visual_findings_by_class.csv", index=False)
    flagged = (
        df.text_types.fillna("").str.split("|", regex=False).map(lambda v: bool({"name", "number"}.intersection(v)))
    )
    df.loc[flagged, ["image_id"]].to_csv(OUT / "possible_identifying_text.csv", index=False)
    path = OUT / "visual_review_decisions.csv"
    decisions = pd.read_csv(path)
    item = "Task 7 quality review"
    base = decisions.loc[decisions.item.ne(item)]
    review = dict(
        item=item,
        decision="Import coded fields. Unanswered fields remain unreviewed.",
        reviewer="Akhil Pandey",
        date="2026-12-10",
        method="local page task7.html, coded fields only",
    )
    pd.concat([base, pd.DataFrame([review])]).to_csv(path, index=False)
