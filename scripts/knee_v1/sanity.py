import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]


def run(data, out):
    report = ROOT / "reports/sanity_v0.md"
    print("CPU estimate: alignment under 2 minutes, each control under 1 minute (196 rows, five folds).", flush=True)
    reply = subprocess.check_output(
        [sys.executable, str(Path(__file__).with_name("alignment.py"))],
        env={**os.environ, "DATA_ROOT": str(data)},
        text=True,
    )
    diffs = json.loads(reply)
    lines = [
        "# v0 sanity controls",
        "",
        "Maximum absolute feature differences in five seeded rows: " + json.dumps(diffs),
    ]
    if any(diffs.values()):
        report.write_text(
            "\n".join(lines + ["", "Bug found: exact alignment failed. Stopped."]) + "\n", encoding="utf-8"
        )
        raise RuntimeError("Exact cache alignment failed")
    df = pd.read_csv(data / "index/D-01_clean.csv").set_index("image_id")
    ids = pd.read_csv(data / "features/resnet50_224_ids.csv").image_id
    df = df.loc[ids]
    splits = pd.read_csv(data / "splits/folds.csv").query("repeat == 0").set_index("image_id").loc[ids].fold.to_numpy()
    if df.groupby("sha256").apply(lambda g: len(set(splits[df.index.get_indexer(g.index)]))).max() != 1:
        raise RuntimeError("SHA crosses folds")
    x = np.load(data / "features/resnet50_224.npy")
    if set(df.sex) != {"male", "female"}:
        raise ValueError("Unexpected sex encoding")
    for name, y in [
        ("Age from image", df.age),
        ("Sex from image", df.sex.eq("male")),
        ("Shuffled training labels", df.label_bin),
        ("Age-only low BMD", df.label_bin),
    ]:
        y = y.to_numpy()
        pred = np.zeros(len(y))
        for f in range(5):
            tr, te = splits != f, splits == f
            clf = Ridge(alpha=1) if name.startswith("Age from") else LogisticRegression()
            if name.startswith("Age-only"):
                features = df[["age"]].to_numpy()
                pipe = make_pipeline(StandardScaler(), clf)
            else:
                features = x
                pipe = make_pipeline(StandardScaler(), PCA(32, random_state=42), clf)
            target = np.random.default_rng(42 + f).permutation(y[tr]) if name.startswith("Shuffled") else y[tr]
            with threadpool_limits(limits=1):
                pipe.fit(features[tr], target)
                pred[te] = (
                    pipe.predict(features[te]) if isinstance(clf, Ridge) else pipe.decision_function(features[te])
                )
        metric = (lambda a, b: spearmanr(a, b).statistic) if isinstance(clf, Ridge) else roc_auc_score
        draws = np.random.default_rng(42).integers(0, len(y), (2000, len(y)))
        low, high = np.quantile([metric(y[d], pred[d]) for d in draws if np.unique(y[d]).size > 1], [0.025, 0.975])
        value = metric(y, pred)
        label = "Spearman" if isinstance(clf, Ridge) else "AUROC"
        lines.append(f"- {name} ({label}): {value:.3f} [95% CI {low:.3f}, {high:.3f}]")
        if name.startswith("Shuffled"):
            passed = low <= 0.5 <= high
    lines.extend(
        [
            "",
            "First frozen repeat, image-level percentile bootstrap. Age-only AUROC is a disease reference. "
            "Sex and age controls have different targets.",
            "",
            "No bug found in these checks."
            if passed
            else "Bug found: negative control failed the preregistered chance check. Investigate before training.",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report.read_text(encoding="utf-8"))
    if not passed:
        raise RuntimeError("Negative control failed")
