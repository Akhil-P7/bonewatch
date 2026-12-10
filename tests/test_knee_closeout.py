import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/knee_v1"))


def test_demo_flag_schema():
    flags = json.loads((ROOT / "models/knee_demo/flags.json").read_text())
    strings = {"patient_id", "source", "body_site", "model_version", "validated_auroc_with_CI"}
    numbers = {"risk_score", "calibrated_probability", "threshold"}
    assert len(flags) == 3
    for record in flags:
        assert record.keys() == strings | numbers
        assert all(type(record[key]) is str and record[key] for key in strings)
        assert all(type(record[key]) is float for key in numbers)
        assert 0 <= record["calibrated_probability"] <= 1 and 0 <= record["threshold"] <= 1


def test_training_refuses_mixed_records(tmp_path):
    from experiment import train_all

    records = pd.DataFrame({"dataset": ["D-01", "D-10"]})
    with pytest.raises(ValueError, match="exactly one dataset ID"):
        train_all((records, None, tmp_path, {"dataset": "D-01"}, {}), "cpu")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("override", ["config", "env", "cli"])
def test_runtime_roots(override, tmp_path, monkeypatch):
    import run_all

    config = tmp_path / "suite.yaml"
    config.write_text(json.dumps({key + "_root": str(tmp_path / ("config-" + key)) for key in ("data", "output")}))
    argv = ["run_all", "--verify-only", "--config", str(config)]
    for key in ["data", "output"]:
        env_name = key.upper() + "_ROOT"
        monkeypatch.delenv(env_name, raising=False)
        if override != "config":
            monkeypatch.setenv(env_name, str(tmp_path / ("env-" + key)))
        if override == "cli":
            argv.extend(["--" + key + "-root", str(tmp_path / ("cli-" + key))])
    seen = []

    def context(args, suite):
        seen.append((args.data_root, args.output_root))
        return None, None, args.output_root, suite, None

    monkeypatch.setattr(run_all, "context", context)
    monkeypatch.setattr(run_all, "verify", lambda *_: None)
    monkeypatch.setattr(sys, "argv", argv)
    run_all.main()
    assert seen == [(tmp_path / (override + "-data"), tmp_path / (override + "-output"))]


def test_source_has_no_windows_drive_paths():
    for path in (ROOT / "src").rglob("*.py"):
        assert not re.search(r"(?i)\b[a-z]:[\\/]", path.read_text(encoding="utf-8")), path


def test_lumos_loader_requires_local_manifest(tmp_path):
    from data.knee import load_records, lumos

    assert callable(lumos)
    with pytest.raises(FileNotFoundError, match="processed_manifest"):
        load_records(tmp_path, {"loader": "lumos", "dataset": "D-10"})
