"""Exercise the disconnect/retry and report paths with synthetic data on CPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/knee_v1"))


def test_registered_inner_splits():
    from run_all import context

    from data.knee import partitions

    if not (ROOT / "data/index/D-01_clean.csv").is_file():
        pytest.skip("Requires the local D-01 index")
    df, folds, *_ = context(
        SimpleNamespace(
            config=ROOT / "configs/knee_v1/suite.yaml", data_root=ROOT / "data", output_root=ROOT / "outputs/knee_v1"
        )
    )
    for (r, f), rows in folds.groupby(["repeat", "fold"]):
        train = df.drop(rows.image_id)
        seed = 42 + 1000 * r + 10 * f
        inner = [(train, seed)] + [(a, seed + 100 + i) for i, (a, b) in enumerate(partitions(train, 2, seed))]
        for subset, split_seed in inner:
            fit, val = next(partitions(subset, 5, split_seed))
            assert fit.label_bin.nunique() == val.label_bin.nunique() == 2
            assert set(fit.sha256).isdisjoint(val.sha256)
            assert set(subset.index).isdisjoint(rows.image_id)


def test_restart_and_report(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from experiment import train_all
    from results import demo, report
    from train import knee
    from train.storage import save_json, valid

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 1)

        def forward(self, x):
            return self.fc(x.mean((2, 3)))

    monkeypatch.setattr(knee, "backbone", lambda _: Tiny())
    torch.set_num_threads(1)
    img = tmp_path / "fake.png"
    Image.new("L", (20, 16), 120).save(img)
    n = 96
    ids = [f"id{i}" for i in range(n)]
    records = pd.DataFrame(
        dict(
            image=img,
            image_id=ids,
            sha256=ids,
            age=np.arange(n) % 33 + 30,
            patient_id=ids,
            dataset="mock",
            body_site="knee",
            label_bin=np.arange(n) % 2,
        )
    ).set_index("image_id", drop=False)
    folds = pd.DataFrame(dict(image_id=ids, repeat=0, fold=(np.arange(n) // 2) % 2))
    names = ["A0", "K1", "K2", "K3-224", "K3-448"]
    image_cfg = dict(
        kind="image", backbone="resnet50", size=16, epochs=2, batch_size=8, lr=0.001, weight_decay=0.01, patience=1
    )
    cfg = dict(A0={"kind": "age", "C": 1}, K1=image_cfg, K2=image_cfg)
    cfg.update({name: dict(kind="fusion", image=base, C=1) for name, base in zip(names[3:], names[1:3])})
    out = tmp_path / "outputs"
    ctx = records, folds, out, dict(seed=42, bootstrap=10, experiments=names, dataset="mock"), cfg
    snapshot = tmp_path / "resume"
    knee.fit(records, None, image_cfg, "cpu", 42, snapshot, 1)
    resumed, _ = knee.fit(records, None, image_cfg, "cpu", 42, snapshot, 2)
    fresh, _ = knee.fit(records, None, image_cfg, "cpu", 42, tmp_path / "fresh", 2)
    assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in resumed.state_dict().items())
    train_all(ctx, "cpu")
    prediction = out / "K1/r0f0/predictions.csv"
    stamp = prediction.stat().st_mtime_ns
    train_all(ctx, "cpu")
    assert prediction.stat().st_mtime_ns == stamp
    prediction.write_text("interrupted")
    assert not valid(prediction)
    train_all(ctx, "cpu")
    assert valid(prediction)
    demo(ctx, "cpu", "smoke")
    reports = tmp_path / "reports"
    reports.mkdir()
    for name in ["experiment_log_rows.csv", "sanity_v0.md"]:
        (reports / name).write_bytes((ROOT / "reports" / name).read_bytes())
    save_json(
        out / "environment.json",
        dict(date="2000-01-01", gpu="CPU", python="test", torch="test", torchvision="test", packages={}),
    )
    report(ctx, tmp_path, "smoke")
    assert (reports / "E-knee-v1.md").is_file()
    rows = pd.read_csv(reports / "experiment_log_rows_knee_v1.csv")
    assert list(rows["Model / config"]) == names
    assert list(rows["Exp ID"]) == [f"E-{i:03d}" for i in range(23, 28)]
