import json

import numpy as np
import pandas as pd
from eval.knee_metrics import calibrated
from experiment import read_predictions
from flags.schema import flag
from scipy.special import expit
from scipy.stats import rankdata
from train.storage import save_json, seal, valid


def vectors(y, p, d):
    # Measures by bootstrap draw. Average tied ranks for AUROC.
    pos = y.sum(axis=1)
    neg = y.shape[1] - pos
    auc = ((rankdata(p, axis=1) * y).sum(axis=1) - pos * (pos + 1) / 2) / (pos * neg)
    sens = (d * y).sum(axis=1) / pos
    spec = ((1 - d) * (1 - y)).sum(axis=1) / neg
    return np.column_stack([auc, (sens + spec) / 2, sens, spec])


def evaluate(ctx):
    df, folds, out, suite, _ = ctx
    rng = np.random.default_rng(suite["seed"])
    draws = rng.integers(len(df), size=(suite["bootstrap"], len(df)))
    y = df.label_bin.to_numpy()
    draws = draws[(y[draws].max(axis=1) != y[draws].min(axis=1))]
    draws = np.vstack([np.arange(len(df)), draws])
    distributions = {}
    k1_logits = []
    for name in suite["experiments"]:
        repeats = []
        for _, repeat in folds.groupby("repeat"):
            parts = []
            for (r, f), rows in repeat.groupby(["repeat", "fold"]):
                part = read_predictions(out / name / f"r{r}f{f}")
                if not part.index.is_unique or set(part.index) != set(rows.image_id):
                    raise RuntimeError("Incomplete or incorrect held-out IDs")
                parts.append(part)
            preds = pd.concat(parts).loc[df.index]
            if not np.array_equal(y, preds.label_bin) or not np.isfinite(preds.to_numpy()).all():
                raise RuntimeError("Invalid predictions")
            if name == "K1":
                k1_logits.append(preds.logit.to_numpy())
            repeats.append(vectors(y[draws], preds.probability.to_numpy()[draws], preds.decision.to_numpy()[draws]))
        distributions[name] = np.mean(repeats, axis=0)

    def ci(a):
        return [float(a[0]), *map(float, np.quantile(a[1:], [0.025, 0.975]))]

    results = {
        n: {key: ci(arr[:, i]) for i, key in enumerate(["AUROC", "Balanced accuracy", "Sensitivity", "Specificity"])}
        for n, arr in distributions.items()
    }
    for n, arr in distributions.items():
        results[n]["Paired AUROC difference"] = ci(arr[:, 0] - distributions["A0"][:, 0])
    return results, np.mean(k1_logits, axis=0)


def display(ci):
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"


def demo(ctx, device, version):
    import torch
    from train.knee import clear_checkpoint, estimate, fit, predict
    from train.storage import put

    df, folds, out, suite, cfg = ctx
    dest = out / "demo"
    files = ["weights.pt", "model_card.md", "flags.json"]
    if all(valid(dest / f) for f in files):
        return
    results, logits = evaluate(ctx)
    epochs = max(
        1, round(np.median([json.loads(p.read_text())["epoch"] for p in (out / "K1").glob("r*f*/metrics.json")]))
    )
    t, cut = calibrated(df.label_bin, logits)
    estimate(df, cfg["K1"], device, [(len(df), epochs)], out / "timing.pt")
    model, _ = fit(df, None, cfg["K1"], device, 42, dest, epochs)
    put(
        dest / files[0],
        lambda p: torch.save(
            dict(
                model=model.cpu().state_dict(),
                config=cfg["K1"],
                epochs=epochs,
                temperature=t,
                threshold=cut,
                version=version,
            ),
            p,
        ),
    )
    seal(dest / files[0])
    sample = df.sort_index().iloc[:3]
    raw = predict(model.to(device), sample, cfg["K1"], device)
    auc = display(results["K1"]["AUROC"])
    save_json(
        dest / files[2], [flag(row, v, expit(v / t), cut, version, auc) for (_, row), v in zip(sample.iterrows(), raw)]
    )
    seal(dest / files[2])
    text = (
        "# Knee demonstrator\n\nDEMONSTRATOR — no evidence of signal beyond age on D-01\n\n"
        f"{len(df)} D-01 knee radiographs, {(df.label_bin == 0).sum()} normal. Internal repeated cross-validation, "
        f"K1 AUROC {auc}, age only {display(results['A0']['AUROC'])}. Small sample, strong preparation-batch "
        "differences, uncertain QUS site and no external validation.\n\n"
        f"ResNet-50, 224 px, {epochs} epochs. Temperature {t:.5g} and threshold {cut:.5g} from pooled OOF "
        "predictions. Example flags use training records for illustration.\n"
    )
    put(dest / files[1], lambda p: p.write_text(text, encoding="utf-8"))
    seal(dest / files[1])
    clear_checkpoint(dest)


def report(ctx, root, version):
    import shutil

    records, folds, out, suite, _ = ctx
    result, _ = evaluate(ctx)
    dest = out / "demo"
    if not all(valid(dest / f) for f in ["weights.pt", "model_card.md", "flags.json"]):
        raise RuntimeError("Download the complete demo outputs and checksums first")
    card_note = None
    if version == "2afec6505fddcd9a7e9494bd795b19c64a308736":
        from train.storage import digest, put

        flags = json.loads((dest / "flags.json").read_text())
        labels = records.set_index("patient_id").loc[[f["patient_id"] for f in flags], "label_bin"]
        false_alarms = sum(f["calibrated_probability"] >= f["threshold"] for f in flags)
        if len(labels) != 3 or labels.ne(0).any() or false_alarms != 2:
            raise ValueError("Example flags do not match the documented correction")
        card = dest / "model_card.md"
        correction = ("Example flags use training records; 2 of 3 healthy examples exceed the "
                      "threshold (false alarms). Flags illustrate the format only.")
        content = card.read_text(encoding="utf-8")
        if correction not in content:
            put(card, lambda path: path.write_bytes((content.rstrip() + "\n\n" + correction + "\n").encode()))
            seal(card)
        card_note = ("The model card was amended after the Colab run to document two false alarms "
                     "among three normal training examples. Corrected card SHA-256: " + digest(card) + ".")
    folder = root / "models/knee_demo"
    folder.mkdir(parents=True, exist_ok=True)
    for f in ["model_card.md", "flags.json"]:
        shutil.copyfile(dest / f, folder / f)
    reports = root / "reports"
    sanity = (reports / "sanity_v0.md").read_text(encoding="utf-8")
    stop = all(result[n]["Paired AUROC difference"][1] <= 0 for n in ["K3-224", "K3-448"])
    decision = (
        "Stop D-01 image development. Keep the knee model as a demonstrator until OAI."
        if stop
        else "At least one K3 variant met the registered improvement criterion."
    )
    lines = [
        "# Knee v1",
        "",
        sanity.replace("# v0 sanity controls", "## v0 sanity controls"),
        "## Held-out results",
        "",
        "Mean over three pooled repeats, paired image-level percentile bootstrap 95% intervals.",
        "",
        "| Model | AUROC | Balanced accuracy | Sensitivity | Specificity | AUROC difference vs A0 |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in result.items():
        lines.append("| " + " | ".join([name, *map(display, row.values())]) + " |")
    lines.extend(["", "## Early stopping", ""])
    for name in ["K1", "K2"]:
        epochs = [
            json.loads((out / name / f"r{r}f{f}" / "metrics.json").read_text())["epoch"]
            for r, f in folds.groupby(["repeat", "fold"]).groups
        ]
        counts = ", ".join(f"epoch {e}: {epochs.count(e)}" for e in sorted(set(epochs)))
        lines.append(f"- {name}: early stopping selected epochs {min(epochs)}-{max(epochs)} "
                     f"across all {len(epochs)} outer folds ({counts}).")
    lines += [
        "",
        "## Stopping rule",
        "",
        decision,
        "",
        "## Limits and reuse",
        "",
        "27 normal records, batch-identifiable images, uncertain QUS acquisition site and internal evaluation only. "
        "The D-10 loader needs its own field mapping, dataset config, manifest and frozen folds. "
        "The training loop, backbone factory, evaluation and flags accept the shared schema.",
    ]
    if card_note:
        lines.extend(["", "## Model card correction", "", card_note])
    (reports / "E-knee-v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    prev = pd.read_csv(reports / "experiment_log_rows.csv")
    last = max(int(i.split("-")[1]) for i in prev["Exp ID"])
    date = json.loads((out / "environment.json").read_text())["date"]
    rows = []
    for name, row in result.items():
        for metric in ["AUROC"] if name == "A0" else ["AUROC", "Paired AUROC difference"]:
            value, lo, hi = row[metric]
            rows.append(
                [
                    f"E-{last + len(rows) + 1:03}",
                    date,
                    "F2",
                    "Image adds signal beyond age",
                    "Does image information improve discrimination?",
                    suite["dataset"],
                    "1443f98",
                    name,
                    "42 + registered fold offsets",
                    version,
                    metric,
                    f"{value:.3f}",
                    f"[{lo:.3f}, {hi:.3f}]",
                    "No",
                    "reports/E-knee-v1.md",
                    decision,
                ]
            )
    pd.DataFrame(rows, columns=prev.columns).to_csv(reports / "experiment_log_rows_knee_v1.csv", index=False)
