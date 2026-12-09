import numpy as np
import pandas as pd
from eval.knee_metrics import calibrated, measures, threshold
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train.storage import put, save_json, seal, valid

from data.knee import partitions, require_dataset


def logistic(strength):
    return make_pipeline(StandardScaler(), LogisticRegression(C=strength))


def complete(folder):
    return all(valid(folder / name) for name in ["predictions.csv", "metrics.json"])


def read_predictions(folder):
    if not complete(folder):
        raise RuntimeError(f"Incomplete fold: {folder}")
    return pd.read_csv(folder / "predictions.csv", index_col="image_id")


def age_fit(train, test, seed, strength):
    inner, val = next(partitions(train, 5, seed))
    model = logistic(strength).fit(inner[["age"]], inner.label_bin)
    cut = threshold(val.label_bin, model.predict_proba(val[["age"]])[:, 1])
    model.fit(train[["age"]], train.label_bin)
    return model.decision_function(test[["age"]]), 1.0, cut, None


def image_fit(train, test, cfg, device, seed, folder):
    from train.knee import fit, predict

    inner, val = next(partitions(train, 5, seed))
    model, epoch = fit(inner, val, cfg, device, seed, folder)
    t, cut = calibrated(val.label_bin, predict(model, val, cfg, device))
    return predict(model, test, cfg, device), t, cut, epoch


def fusion(train, test, cfg, device, seed, folder, base, strength):
    from train.knee import clear_checkpoint

    meta = train[["age"]].copy()
    meta["logit"] = np.nan
    for i, (inner, val) in enumerate(partitions(train, 2, seed)):
        sub = folder / f"inner{i}"
        path = sub / "logits.csv"
        if not valid(path):
            raw, _, _, _ = image_fit(inner, val, cfg, device, seed + 100 + i, sub)
            put(path, lambda p, raw=raw, ids=val.index: pd.Series(raw, index=ids, name="logit").to_csv(p))
            seal(path)
        clear_checkpoint(sub)
        meta.loc[val.index, "logit"] = pd.read_csv(path, index_col=0).loc[val.index, "logit"]
    oof = pd.Series(index=train.index, dtype=float)
    for a, b in partitions(train, 5, seed):
        model = logistic(strength).fit(meta.loc[a.index], a.label_bin)
        oof.loc[b.index] = model.predict_proba(meta.loc[b.index])[:, 1]
    cut = threshold(train.label_bin, oof.loc[train.index])
    model = logistic(strength).fit(meta, train.label_bin)
    xt = test[["age"]].assign(logit=read_predictions(base).loc[test.index, "logit"])
    return model.decision_function(xt), 1.0, cut, None


def train_all(ctx, device):
    df, folds, out, suite, configs = ctx
    require_dataset(df, suite["dataset"])
    from train.knee import clear_checkpoint, estimate
    for name in suite["experiments"]:
        cfg = configs[name]
        jobs = []
        for (r, f), rows in folds.groupby(["repeat", "fold"]):
            path = out / name / f"r{r}f{f}"
            if not complete(path):
                test = df.loc[rows.image_id]
                jobs.append((df.drop(test.index), test, suite["seed"] + 1000 * int(r) + 10 * int(f), path))
        if not jobs:
            continue
        print(name, flush=True)
        if cfg["kind"] == "age":
            print("A0 CPU estimate under 1 minute for 15 logistic fits.")
        else:
            settings = cfg if cfg["kind"] == "image" else configs[cfg["image"]]
            plans = []
            for train, test, seed, path in jobs:
                if cfg["kind"] == "image":
                    plans.append((len(train) + len(test) / settings["epochs"], settings["epochs"]))
                else:
                    for i, (a, b) in enumerate(partitions(train, 2, seed)):
                        if not valid(path / f"inner{i}" / "logits.csv"):
                            plans.append((len(a) + len(b) / settings["epochs"], settings["epochs"]))
            estimate(jobs[0][0], settings, device, plans, out / "timing.pt")
        for train, test, seed, path in jobs:
            if cfg["kind"] == "age":
                raw, t, cut, epoch = age_fit(train, test, seed, cfg["C"])
            elif cfg["kind"] == "image":
                raw, t, cut, epoch = image_fit(train, test, cfg, device, seed, path)
            else:
                raw, t, cut, epoch = fusion(
                    train, test, settings, device, seed, path, out / cfg["image"] / path.name, cfg["C"]
                )
            prob = expit(raw / t)
            records = test[["image_id", "label_bin"]].assign(
                logit=raw, probability=prob, threshold=cut, decision=(prob >= cut).astype(int)
            )
            put(path / "predictions.csv", lambda p, records=records: records.to_csv(p, index=False))
            seal(path / "predictions.csv")
            metrics = dict(
                zip(
                    ["auroc", "balanced_accuracy", "sensitivity", "specificity"],
                    measures(test.label_bin, prob, prob >= cut),
                )
            )
            save_json(path / "metrics.json", dict(**metrics, epoch=epoch, temperature=t, threshold=cut))
            seal(path / "metrics.json")
            clear_checkpoint(path)
            print(f"Saved {name}/{path.name}", flush=True)
