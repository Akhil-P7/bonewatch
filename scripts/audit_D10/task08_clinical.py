"""Profile all clinical patients and estimate rank correlations by patient bootstrap."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT
from scipy.stats import rankdata, spearmanr
from task02_labels import clinical


def correlation(x, y):
    pair = pd.concat([x, y], axis=1).dropna().to_numpy()
    a, b = pair.T
    n = len(a)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(40):
        idx = rng.integers(0, n, (50, n))
        ra, rb = rankdata(a[idx], axis=1), rankdata(b[idx], axis=1)
        ra -= ra.mean(1, keepdims=True)
        rb -= rb.mean(1, keepdims=True)
        values.extend((ra * rb).sum(1) / np.sqrt((ra**2).sum(1) * (rb**2).sum(1)))
    lo, hi = np.quantile(values, [0.025, 0.975])
    return dict(
        dataset="D-10",
        x=x.name,
        y=y.name,
        patients=n,
        spearman=spearmanr(a, b).statistic,
        ci_low=lo,
        ci_high=hi,
        bootstrap=2000,
    )


def run():
    df = clinical().drop(columns="excel_row")
    profile = []
    for k, col in df.items():
        numeric = pd.api.types.is_numeric_dtype(col)
        rule = "finite if observed" if numeric else "no empty strings"
        bad = ~np.isfinite(col.dropna()) if numeric else col.dropna().str.strip().eq("")
        if k in {"height", "weight", "BMI", "patient_id", "bmd"} or k.startswith(
            ("bmd_", "bmc_", "s_", "avgh_", "avgw_")
        ):
            rule += "; positive"
            bad |= col.dropna().le(0)
        elif k == "age":
            rule += "; age 0 to 120"
            bad |= ~col.dropna().between(0, 120)
        elif k == "Osteoporosis":
            rule += "; class 0, 1 or 2"
            bad |= ~col.dropna().isin([0, 1, 2])
        profile.append(
            dict(
                dataset="D-10",
                field=k,
                dtype=str(col.dtype),
                missing=int(col.isna().sum()),
                minimum=col.min() if numeric else None,
                maximum=col.max() if numeric else None,
                frequencies=json.dumps(col.value_counts().to_dict()) if not numeric or k == "Osteoporosis" else None,
                plausibility_check=rule,
                flagged=int(bad.sum()),
            )
        )
    pd.DataFrame(profile).to_csv(OUT / "clinical_profile.csv", index=False)
    demo = []
    for label, g in df.groupby("Osteoporosis"):
        for k in ["age", "BMI", "gender", "ethnicity"]:
            x = g[k]
            if k in ["age", "BMI"]:
                demo.append(
                    dict(
                        dataset="D-10",
                        label=label,
                        field=k,
                        n=x.count(),
                        median=x.median(),
                        q1=x.quantile(0.25),
                        q3=x.quantile(0.75),
                        minimum=x.min(),
                        maximum=x.max(),
                    )
                )
            else:
                for level, count in x.value_counts(dropna=False).items():
                    demo.append(
                        dict(dataset="D-10", label=label, field=k, category=level, n=count, fraction=count / len(x))
                    )
    pd.DataFrame(demo).to_csv(OUT / "demographics_by_class.csv", index=False)
    local = OUT / "local_only"
    local.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, k in zip(axes.flat, ["age", "BMI", "gender", "ethnicity"]):
        groups = df.groupby("Osteoporosis")
        if k in ["age", "BMI"]:
            ax.boxplot([v[k] for _, v in groups])
            ax.set_xticks([1, 2, 3], ["Normal", "Osteopenia", "Osteoporosis"])
        else:
            counts = pd.crosstab(df.Osteoporosis, df[k])
            counts.index = ["Normal", "Osteopenia", "Osteoporosis"]
            counts.plot.bar(ax=ax, stacked=True, rot=0)
            ax.set_ylabel("Patients")
        ax.set_title(k)
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(local / "demographics.png")
    plt.close(fig)
    corr = [correlation(df.t_value, df.age), correlation(df.t_value, df.BMI)]
    regional = df.filter(regex="^[TZ]_")
    corr += [correlation(df[k], df.age) for k in regional]
    pd.DataFrame(corr).to_csv(OUT / "correlations.csv", index=False)
    consistency = []
    for sex, g in df.groupby("gender"):
        for k in df.filter(regex="^T_"):
            other = k.replace("T_", "bmd_", 1)
            vals = g[[k, other]].dropna().to_numpy()
            t, b = vals.T
            ix = np.triu_indices(len(t), 1)
            products = (t[ix[0]] - t[ix[1]]) * (b[ix[0]] - b[ix[1]])
            consistency.append(
                dict(
                    dataset="D-10",
                    gender=sex,
                    region=k[2:],
                    patients=len(t),
                    spearman=spearmanr(t, b).statistic,
                    discordant_pairs=int((products < 0).sum()),
                    tied_pairs=int((products == 0).sum()),
                    compared_pairs=len(products),
                )
            )
    pd.DataFrame(consistency).to_csv(OUT / "dxa_consistency.csv", index=False)
    agreement = df.filter(regex="^T_").corr(method="spearman").rename_axis("region").reset_index()
    agreement.insert(0, "dataset", "D-10")
    agreement.to_csv(OUT / "regional_agreement.csv", index=False)


if __name__ == "__main__":
    run()
