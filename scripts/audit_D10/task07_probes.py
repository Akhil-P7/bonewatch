"""Patient-grouped out-of-fold shortcut probes, with cluster-bootstrap uncertainty."""

import numpy as np
import pandas as pd
from adjudication import images
from common import OUT
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from task02_labels import clinical


def bootstrap(y, pred, patient):
    # Weighted Mann-Whitney AUROC with half credit for ties. Resample whole patients.
    groups, index = np.unique(patient, return_inverse=True)
    rng = np.random.default_rng(42)
    weight = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    weight = np.vstack([np.ones(len(groups), dtype=int), weight])
    estimates = []
    for i, c in enumerate(np.unique(y)):
        if pred.shape[1] == 2 and i == 0:
            continue
        score = pred[:, i]
        order = np.argsort(score, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
        pos = y[order] == c
        parts = []
        for chunk in np.array_split(weight, 25):
            w = chunk[:, index[order]]
            p = np.add.reduceat(w * pos, starts, axis=1)
            n = np.add.reduceat(w * ~pos, starts, axis=1)
            denom = p.sum(1) * n.sum(1)
            auc = (p * (np.cumsum(n, axis=1) - n / 2)).sum(1)
            parts.extend(np.divide(auc, denom, out=np.full(len(w), np.nan), where=denom > 0))
        estimates.append(parts)
    scores = np.mean(estimates, axis=0)
    low, high = np.nanquantile(scores[1:], [0.025, 0.975])
    return scores[0], low, high, np.isfinite(scores[1:]).sum()


def run():
    frame = images()
    sig = pd.read_csv(OUT / "pixel_signatures.csv").set_index("image_id")
    intensity = ["rescaled_mean", "rescaled_sd", "rescaled_p01", "rescaled_p99"]
    frame = frame.join(sig[intensity], validate="one_to_one")
    spacing = frame.PixelSpacing.mask(frame.PixelSpacing.eq("NOT FOUND"), frame.ImagerPixelSpacing)
    for i in range(2):
        frame[f"spacing_{i}"] = pd.to_numeric(spacing.str.split("\\").str[i], errors="coerce")
    frame["spacing_bin_mm"] = pd.cut(frame.spacing_0, [-np.inf, 0.14, 0.16, 0.18, np.inf]).astype(str)
    frame["megapixels_bin"] = pd.cut(frame.Rows * frame.Columns / 1e6, [0, 4, 6, 8, np.inf]).astype(str)
    rows = []
    for field in ["view", "view_variant", "spacing_bin_mm", "megapixels_bin", "PhotometricInterpretation"]:
        t = pd.crosstab(frame[field], frame.label).reindex(columns=[0, 1, 2], fill_value=0)
        chi, p, dof = chi2_contingency(t, correction=False)[:3] if len(t) > 1 else (np.nan, np.nan, 0)
        for k, v in t.iterrows():
            rows.append(
                dict(
                    dataset="D-10",
                    field=field,
                    level=k,
                    normal=v[0],
                    osteopenia=v[1],
                    osteoporosis=v[2],
                    chi_square=chi,
                    p_value=p,
                    df=dof,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "class_by_view_and_size.csv", index=False)
    frame = frame.loc[~frame.drop_for_training].join(
        clinical().set_index("patient_id")[["age", "gender", "BMI"]], on="patient_id", validate="many_to_one"
    )
    frame["low_bmd"] = (frame.label > 0).astype(int)
    numeric = ["Rows", "Columns", "spacing_0", "spacing_1", "BitsStored", "BitsAllocated"] + intensity
    specs = [
        ("age", ["age"], [], "low_bmd"),
        ("sex", [], ["gender"], "low_bmd"),
        ("BMI", ["BMI"], [], "low_bmd"),
        ("age_sex_BMI", ["age", "BMI"], ["gender"], "low_bmd"),
        ("image_statistics", numeric, ["Manufacturer", "view", "image_type"], "low_bmd"),
    ]
    for target in ["Manufacturer", "ManufacturerModelName", "station_code", "site_code", "image_type"]:
        specs.append(("batch_" + target, numeric, [], target))
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    patients = frame.drop_duplicates("patient_id")
    folds = list(splitter.split(patients, patients.label, patients.patient_id))
    fold_ids = {pid: k for k, (_, test) in enumerate(folds) for pid in patients.iloc[test].patient_id}
    fold = frame.patient_id.map(fold_ids).to_numpy()
    rows, predictions = [], []
    for probe, nums, cats, target in specs:
        y = frame[target].to_numpy()
        classes = np.unique(y)
        base = dict(dataset="D-10", probe=probe, target=target, images=len(frame), patients=len(patients))
        if len(classes) < 2:
            rows.append(dict(**base, status="not estimable: single level"))
            continue
        if any(set(y[fold != k]) != set(classes) for k in range(5)):
            rows.append(dict(**base, status="not estimable: a held-out patient contains the entire rare class"))
            continue
        pre = ColumnTransformer(
            [
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                ("category", OneHotEncoder(handle_unknown="ignore"), cats),
            ]
        )
        batch = probe.startswith("batch_")
        estimator = (
            RandomForestClassifier(n_estimators=150, min_samples_leaf=4, random_state=42, n_jobs=2)
            if batch
            else LogisticRegression(max_iter=1500)
        )
        model = make_pipeline(pre, estimator)
        pred = np.empty((len(frame), len(classes)))
        for k in range(5):
            train = fold != k
            model.fit(frame.loc[train, nums + cats], y[train])
            if not np.array_equal(model.classes_, classes):
                raise RuntimeError("A training fold is missing a target class")
            pred[~train] = model.predict_proba(frame.loc[~train, nums + cats])
        auc, low, high, valid = bootstrap(y, pred, frame.patient_id)
        rows.append(dict(**base, auroc=auc, ci_low=low, ci_high=high, valid_bootstraps=valid, status="estimated"))
        for i, c in enumerate(classes):
            if len(classes) == 2 and i == 0:
                continue
            predictions.append(
                pd.DataFrame(
                    dict(
                        dataset="D-10",
                        image_id=frame.index,
                        patient_id=frame.patient_id,
                        fold=fold,
                        probe=probe,
                        target=y,
                        scored_class=c,
                        probability=pred[:, i],
                    )
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "shortcut_probes.csv", index=False)
    pd.concat(predictions).to_csv(
        OUT / "probe_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    (OUT / "shortcut_probes.txt").write_text(
        "Out-of-fold, image-level AUROC, patient-cluster percentile bootstrap (2000, seed 42). "
        "Five patient-grouped folds stratified on three released classes. "
        "Batch probes use numeric image statistics only; "
        "multiclass AUROC is macro one-versus-rest. Clinical and label probes use logistic regression. "
        "Batch probes use random forests. All preprocessing is fitted on training folds.\\n".replace("\\n", "\n")
        + result.to_string(index=False)
        + "\n"
    )
    print(result[["probe", "auroc", "ci_low", "ci_high"]].to_string(index=False))


if __name__ == "__main__":
    run()
