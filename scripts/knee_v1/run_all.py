# ruff: noqa: E402
"""Run the local sanity/report or the Colab train/demo stage."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import yaml
from train.storage import digest, save_json

from data.knee import load_records, require_dataset


def verify(data, suite):
    manifest = pd.read_csv(ROOT / suite["manifest"])
    for row in manifest.itertuples():
        path = data / suite["raw"] / row.relative_path
        if not path.is_file() or path.stat().st_size != row.size_bytes or digest(path) != row.sha256:
            raise RuntimeError(f"Raw file missing or changed: {row.relative_path}")
    print(f"Verified {len(manifest)} raw files.", flush=True)


def context(args, suite=None):
    config = args.config.resolve()
    if suite is None:
        suite = yaml.safe_load(config.read_text())
    configs = {n: yaml.safe_load(config.with_name(n + ".yaml").read_text()) for n in suite["experiments"]}
    data, out = args.data_root.resolve(), args.output_root.resolve()
    recorded = json.loads((ROOT / suite["fold_manifest"]).read_text())
    for k, v in [("index", "index_csv_sha256"), ("splits", "fold_csv_sha256")]:
        if digest(data / suite[k]) != recorded[v]:
            raise RuntimeError(f"Frozen {k} checksum mismatch")
    df = load_records(data, suite)
    require_dataset(df, suite["dataset"])
    folds = pd.read_csv(data / suite["splits"])
    for _, r in folds.groupby("repeat"):
        if set(r.image_id) != set(df.index) or r.image_id.duplicated().any() or r.fold.nunique() != suite["folds"]:
            raise RuntimeError("Invalid frozen folds")
        if r.assign(sha=r.image_id.map(df.sha256)).groupby("sha").fold.nunique().max() != 1:
            raise RuntimeError("SHA crosses folds")
    if folds.repeat.nunique() != suite["repeats"]:
        raise RuntimeError("Missing repeats")
    return (df, folds, out, suite, configs)


def provenance(ctx, source_commit=None):
    _, _, out, suite, configs = ctx
    packaged = ROOT / "CODE_COMMIT.txt"
    version = (
        packaged.read_text().strip()
        if packaged.exists()
        else subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    )
    h = hashlib.sha256(json.dumps([suite, configs], sort_keys=True).encode())
    sources = [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts/knee_v1").glob("*.py")]
    if source_commit:
        # Reports may evolve after training. Verify the original code with the
        # active config, preregistration and data manifests before using outputs.
        tracked = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", source_commit, "src", "scripts/knee_v1"], cwd=ROOT, text=True
        ).splitlines()
        sources = [ROOT / name for name in tracked if name.endswith(".py")]
    evidence = [ROOT / suite["fold_manifest"], ROOT / suite["manifest"], ROOT / "reports/prereg_knee_v1.md"]
    for p in sorted(sources + evidence):
        name = p.relative_to(ROOT).as_posix()
        if source_commit and p in sources:
            content = subprocess.check_output(["git", "show", f"{source_commit}:{name}"], cwd=ROOT)
            content = content.replace(b"\r\n", b"\n")
        else:
            content = p.read_text(encoding="utf-8").encode()
        h.update(name.encode() + b"\0" + content)
    return version, h.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=["sanity", "train", "demo", "report"], default="sanity")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--config", type=Path, default=ROOT / "configs/knee_v1/suite.yaml")
    cli.add_argument("--data-root", type=Path, default=None)
    cli.add_argument("--output-root", type=Path, default=None)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    suite = yaml.safe_load(args.config.read_text())
    args.data_root = args.data_root or Path(os.environ.get("DATA_ROOT") or suite.get("data_root") or ROOT / "data")
    args.output_root = args.output_root or Path(
        os.environ.get("OUTPUT_ROOT") or suite.get("output_root") or ROOT / "outputs/knee_v1"
    )
    ctx = context(args, suite)
    _, _, out, suite, _ = ctx
    if args.stage != "report" or args.verify_only:
        verify(args.data_root, suite)
    if args.verify_only:
        return
    if args.stage == "sanity":
        from sanity import run

        run(args.data_root, out)
        return
    version, fingerprint = provenance(ctx)
    envfile = out / "environment.json"
    if args.stage == "report":
        from results import report

        env = json.loads(envfile.read_text())
        if env["fingerprint"] != fingerprint and env["commit"] == "2afec6505fddcd9a7e9494bd795b19c64a308736":
            _, fingerprint = provenance(ctx, source_commit=env["commit"])
        if env["fingerprint"] != fingerprint:
            raise RuntimeError("Downloaded outputs belong to a different protocol or code revision")
        report(ctx, ROOT, env["commit"])
        return
    from datetime import datetime, timezone
    from importlib.metadata import version as package_version

    import torch
    import torchvision

    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This knee preregistration schedules train and demo on a Colab GPU. Select the T4 runtime.")
    if "No bug found in these checks." not in (ROOT / "reports/sanity_v0.md").read_text(encoding="utf-8"):
        raise RuntimeError("Local sanity checks must pass before training")
    env = dict(
        commit=version,
        fingerprint=fingerprint,
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        gpu=torch.cuda.get_device_name(),
        python=sys.version.split()[0],
        packages={n: package_version(n) for n in ["numpy", "scipy", "scikit-learn", "pandas", "pillow"]},
    )
    if envfile.exists():
        previous = json.loads(envfile.read_text())
        if any(previous.get(k) != v for k, v in env.items()):
            raise RuntimeError(
                "Incompatible output folder. Restore the original code/runtime or choose a fresh OUTPUT_ROOT."
            )
    else:
        if args.stage == "demo" or (out.exists() and any(out.iterdir())):
            raise RuntimeError("Expected a fresh train directory or an existing environment.json")
        save_json(envfile, dict(**env, date=datetime.now(timezone.utc).date().isoformat()))
    if args.stage == "train":
        from experiment import train_all

        train_all(ctx, args.device)
    else:
        from results import demo

        demo(ctx, args.device, version)


if __name__ == "__main__":
    main()
